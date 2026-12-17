"""Measure real JPEG lambda labels and extract frozen LR-only features."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
from PIL import Image, features
import torch

from common import ROOT, RUN, alpha_map, assets, blend, encode, manifest, now, save_json, sha, tensor
import diagnose_teacher as jpeg
import evaluate_quant_rd as quant


NAME = "区域控制器稳定性-第二步"
OUT = ROOT / "runs" / NAME
PRIOR = ROOT / "runs" / "区域控制器稳定性-第一步"
RATES = (0.4541, 0.65, 0.92, 1.1334)
LAMBDAS = (0.0, 0.125, 0.5, 0.75, 1.0)
FIXED = (0.125, 0.5, 0.75, 1.0)
CKPT = quant.qa.OUT / "rgb_budget_quant/best.pt"
SCALER = quant.qa.OUT / "scaler.json"
DEV_SOURCES = (PRIOR / "per_source.csv",
               PRIOR / "0.4541bpp_正lambda四倍细分/new_per_source.csv")
METRIC = None
CONTROLLER = None
REPLAY_FIELDS = ("interp_lpips", "lpips", "bpp", "quality", "relative_error", "bracket",
                 "bracket_bpp", "exhaustive", "rate_monotonic")


class FrozenController:
    def __init__(self):
        state = torch.load(CKPT, map_location="cpu", weights_only=True)
        if state["epoch"] != 14 or state["scaler_sha256"] != sha(SCALER):
            raise ValueError("Frozen quantization controller or scaler differs from Step 1")
        if state["protocol_sha256"] != sha(quant.qa.PROTOCOL):
            raise ValueError("Frozen quantization controller protocol changed")
        self.model = quant.qa.QuantController().eval().requires_grad_(False)
        self.model.load_state_dict(state["model"])
        self.scaler = quant.qa.load_scaler()

    @torch.inference_mode()
    def features_and_alpha(self, lr, base, rates, base_rates=None):
        if base_rates is None:
            base_rates = {q: 8 * len(encode(base, q)) / (base.width * base.height)
                          for q in range(1, 101)}
        qualities = [min(base_rates, key=lambda q: (abs(base_rates[q] - rate), q)) for rate in rates]
        for q in set(qualities):
            if 8 * len(encode(base, q)) / (base.width * base.height) != base_rates[q]:
                raise ValueError(f"Frozen bicubic JPEG Q={q} byte count differs")
        raw = quant.qa.quant_features(lr, qualities)
        standardized = torch.from_numpy(np.clip((raw - self.scaler[0]) / self.scaler[1], -5, 5))
        lr_tensor = tensor(lr)[None]
        outputs = []
        for rate, quant_map, q in zip(rates, standardized, qualities):
            activations = []
            with self.model.base.encoder.register_forward_hook(
                lambda _module, _inputs, output: activations.append(output)
            ):
                _, grid = self.model(lr_tensor, rate, quant_map[None], True)
            embedding = activations[0][0]
            full = alpha_map(grid[0].numpy(), base.width, base.height)
            pooled = torch.cat((embedding.mean((1, 2)), embedding.std((1, 2), correction=0)))
            vector = [float(rate), *pooled.tolist(), float(full.std(dtype=np.float64))]
            outputs.append((vector, full, q))
        return outputs


class ExactRates(jpeg.Encodes):
    """Keep rates for the exhaustive scan; retain bytes only for decoded endpoints."""

    def scan(self):
        for q in range(1, 101):
            if q not in self.rates:
                self.rates[q] = 8 * len(encode(self.im, q)) / self.npx
        self.exhaustive = True


def measure(image, target):
    curve = ExactRates(image)
    result = curve.result(target)
    if result is not None:
        return result
    q = min(curve.rates, key=lambda q: (abs(curve.rates[q] - target), q))
    return dict(interp_lpips=None, lpips=curve.score(q), bpp=curve.rates[q], quality=q,
                relative_error=abs(curve.rates[q] - target) / target, bracket=None,
                bracket_bpp=None, exhaustive=True, rate_monotonic=all(
                    curve.rates[q] <= curve.rates[q + 1] for q in range(1, 100)))


def init_worker(threads):
    global METRIC, CONTROLLER
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    METRIC = jpeg.METRIC = jpeg.CachedLPIPS()
    CONTROLLER = FrozenController()


def alpha_for_lambda(full, mean, weight):
    if weight == 0:
        return mean
    if weight == 1:
        return full
    return mean + weight * (full - mean)


def read_replay():
    by_source = {}
    for path in DEV_SOURCES:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                rate, weight = float(row["target_bpp"]), float(row["lambda_value"])
                if rate in RATES and weight in LAMBDAS:
                    by_source.setdefault(row["source_id"], {})[rate, weight] = {
                        name: json.loads(row[name]) if row[name] not in ("True", "False", "")
                        else {"True": True, "False": False, "": None}[row[name]]
                        for name in REPLAY_FIELDS
                    }
                    if weight == 0:
                        by_source[row["source_id"]][rate, weight]["alpha_mean"] = float(row["alpha_mean"])
    return by_source


def evaluate(row, replay, hashes, output, audit=False):
    ident = row["id"]
    metadata = json.loads((RUN / f"labels/{ident}.json").read_text())
    asset_hashes = {kind: sha(ROOT / row[kind]) for kind in ("lr", "hr", "sr")}
    for kind, digest in asset_hashes.items():
        if digest != hashes.get(row[kind], digest):
            raise ValueError(f"Frozen {kind} changed for {ident}")
    if asset_hashes["sr"] != metadata["sr_sha256"]:
        raise ValueError(f"Frozen SR does not match the Step 1 cache for {ident}")
    entry = next(e for e in metadata["encodes"] if e["alpha"] == 0 and e["rates"])
    base_rates = {int(q): float(rate) for q, rate in entry["rates"].items()}
    lr, gt, base, sr = assets(row)
    outputs = CONTROLLER.features_and_alpha(lr, base, RATES, base_rates)
    if len(replay) != len(RATES) * len(LAMBDAS) or audit:
        METRIC.set_gt(gt)
    records = []
    for rate, (vector, full, proxy_q) in zip(RATES, outputs):
        mean = float(full.mean())
        precise_mean = float(full.mean(dtype=np.float64))
        ref_mean = replay.get((rate, 0.0), {}).get("alpha_mean", mean)
        if mean != ref_mean:
            raise ValueError(f"Frozen mean alpha differs for {ident} at {rate}")
        candidates = []
        for weight in LAMBDAS:
            scaled = alpha_for_lambda(full, mean, weight)
            drift = float(np.mean(scaled, dtype=np.float64)) - precise_mean
            if not (0 <= np.min(scaled) <= np.max(scaled) <= 1 and abs(drift) <= 5e-7):
                raise ValueError(f"Illegal alpha for {ident} at {rate}, lambda={weight}, drift={drift}")
            ref = replay.get((rate, weight))
            remeasure = audit and ref is not None and (rate, weight) in ((RATES[0], 0.0), (RATES[-1], 1.0))
            result = measure(blend(base, sr, scaled), rate) if ref is None or remeasure else {
                key: ref[key] for key in REPLAY_FIELDS
            }
            if remeasure and (result["bpp"] != ref["bpp"] or result["quality"] != ref["quality"]
                              or abs(result["interp_lpips"] - ref["interp_lpips"]) >= 2e-6):
                raise ValueError(f"Step 1 JPEG replay differs for {ident} at {rate}, lambda={weight}")
            candidates.append(dict(lambda_value=weight, alpha_mean_drift=drift,
                                   step1_reused=ref is not None and not remeasure, **result))
        records.append(dict(target_bpp=rate, proxy_q=proxy_q, alpha_mean=mean,
                            features=vector, candidates=candidates))
    result = dict(source_id=ident, split=row["split"], asset_sha256=asset_hashes, rates=records)
    save_json(output / "sources" / f"{ident}.json", result)
    return ident


def protocol(rows):
    original = json.loads((PRIOR / "protocol.json").read_text())
    previous = json.loads(quant.PROTOCOL.read_text())
    hashes = json.loads(quant.qa.PROTOCOL.read_text())["protected_sha256"]
    paths = [Path(__file__), CKPT, SCALER, quant.PROTOCOL, quant.qa.PROTOCOL,
             ROOT / "configs/manifest.json", ROOT / "scripts/common.py",
             ROOT / "scripts/diagnose_teacher.py", ROOT / "scripts/quant_input_ablation.py",
             PRIOR / "protocol.json", *DEV_SOURCES]
    protected = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    for path, digest in protected.items():
        if digest != previous["protected_sha256"].get(path, digest):
            raise ValueError(f"Frozen Step 1 artifact changed: {path}")
    if protected[str(CKPT.relative_to(ROOT))] != original["checkpoint_sha256"]:
        raise ValueError("Quant checkpoint differs from the original regional sweep")
    if (Image.__version__, features.version("jpg")) != (original["jpeg"]["pillow"], original["jpeg"]["libjpeg"]):
        raise ValueError("JPEG stack differs from the original regional sweep")
    splits = {split: [row["id"] for row in rows if row["split"] == split] for split in ("train", "dev")}
    if len(splits["train"]) != 720 or splits["dev"] != original["source_ids"]:
        raise ValueError("Frozen 720/80 source split changed")
    if len(set(splits["train"] + splits["dev"])) != len(rows) or len(rows) != 800:
        raise ValueError("Frozen source IDs must be unique")
    return dict(name=NAME, splits=splits, budgets=RATES, lambdas=LAMBDAS, fixed_lambdas=FIXED,
                jpeg=original["jpeg"], protected_sha256=protected,
                feature_layout="bpp, 64 encoder channel means, 64 population stds, full-resolution smoothed alpha population std",
                label="Interpolated full-image AlexNet LPIPS v0.1 gain vs the same image and budget at lambda=0; no extrapolation",
                strict_rate_tolerance=0.02), {**hashes, **previous["protected_sha256"]}


def collect(workers, threads, smoke):
    rows = manifest()
    spec, hashes = protocol(rows)
    replay = read_replay()
    dev_ids = spec["splits"]["dev"]
    if set(replay) != set(dev_ids):
        raise ValueError("Step 1 replay sources do not match the development split")
    expected = {(rate, weight) for rate in RATES for weight in LAMBDAS
                if weight != .125 or rate == RATES[0]}
    if any(set(refs) != expected for refs in replay.values()):
        raise ValueError("Step 1 replay candidate coverage differs from the protocol")
    output = OUT / "smoke" if smoke else OUT
    output.mkdir(parents=True, exist_ok=True)
    name = "smoke" if smoke else "labels"
    status = output / "label_status.json"
    if smoke:
        smoke_ids = {dev_ids[0], spec["splits"]["train"][0]}
        rows = [row for row in rows if row["id"] in smoke_ids]
    with (output / "labels.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec_path = output / "label_protocol.json"
        if spec_path.exists():
            if json.loads(spec_path.read_text()) != json.loads(json.dumps(spec)):
                raise ValueError("Label protocol changed since the first run")
        else:
            save_json(spec_path, spec)
        waiting = [row for row in rows if not (output / "sources" / f"{row['id']}.json").is_file()]
        done = len(rows) - len(waiting)

        def status_update(stage, **extra):
            save_json(status, dict(time=now(), stage=stage, complete=done, total=len(rows), **extra))

        status_update("running")
        try:
            if waiting:
                ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=min(workers, len(waiting)), mp_context=ctx,
                                         initializer=init_worker, initargs=(threads,)) as pool:
                    tasks = [pool.submit(evaluate, row, replay.get(row["id"], {}),
                                         {row[kind]: hashes[row[kind]] for kind in ("lr", "hr", "sr")
                                          if row[kind] in hashes}, output, smoke) for row in waiting]
                    for task in as_completed(tasks):
                        ident = task.result()
                        done += 1
                        if done % 10 == 0 or smoke or done == len(rows):
                            status_update("running", latest=ident)
                            print(f"{name}: {done}/{len(rows)} ({ident})", flush=True)
            status_update("complete")
        except BaseException as exc:
            status_update("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' and provide positive worker and thread counts")
    collect(args.workers, args.threads, args.smoke)
