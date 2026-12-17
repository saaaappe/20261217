"""Evaluate mean-preserving regional alpha at four JPEG rate budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from evaluate_quant_rd import write_csv


NAME = "区域控制器稳定性-第一步"
OUT = ROOT / "runs" / NAME
RATES = (0.4541, 0.65, 0.92, 1.1334)
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
TOLERANCE = 0.02


@torch.inference_mode()
def evaluate(row, references):
    ident = row["id"]
    lr, gt, base, sr = assets(row)
    jpeg.METRIC.set_gt(gt)
    equivalence = jpeg.METRIC.check(sr)
    metadata = json.loads((RUN / f"labels/{ident}.json").read_text())
    assert sha(ROOT / row["sr"]) == metadata["sr_sha256"]
    raw_rates = next(e["rates"] for e in metadata["encodes"] if e["alpha"] == 0 and e["rates"])
    base_rates = {int(q): float(rate) for q, rate in raw_rates.items()}
    qualities = [min(base_rates, key=lambda q: (abs(base_rates[q] - rate), q)) for rate in RATES]
    npx = gt.width * gt.height
    for q in set(qualities):
        assert 8 * len(encode(base, q)) / npx == base_rates[q]
    raw = quant.qa.quant_features(lr, qualities)
    standardized = torch.from_numpy(np.clip((raw - quant.SCALER[0]) / quant.SCALER[1], -5, 5))
    lr_tensor = tensor(lr)[None]

    records = []
    for rate, feature, proxy_q in zip(RATES, standardized, qualities):
        _, alpha = quant.MODEL(lr_tensor, rate, feature[None], True)
        full = alpha_map(alpha[0].numpy(), gt.width, gt.height)
        assert 0 <= full.min() <= full.max() <= 1
        mean_alpha = float(full.mean())
        precise_mean = float(full.mean(dtype=np.float64))
        for weight in LAMBDAS:
            scaled = {0.0: mean_alpha, 1.0: full}.get(weight)
            if scaled is None:
                scaled = mean_alpha + weight * (full - mean_alpha)
            drift = float(np.mean(scaled, dtype=np.float64)) - precise_mean
            assert abs(drift) <= 5e-7, (ident, rate, weight, drift)
            curve = jpeg.Encodes(blend(base, sr, scaled))
            result = curve.result(rate)
            if result is None:
                q = min(curve.rates, key=lambda q: (abs(curve.rates[q] - rate), q))
                result = dict(interp_lpips=None, lpips=curve.score(q), bpp=curve.rates[q], quality=q,
                              relative_error=abs(curve.rates[q] - rate) / rate,
                              bracket=None, bracket_bpp=None, exhaustive=True, rate_monotonic=None)
            ref = references.get((rate, weight))
            replay_diff = None
            if ref is not None:
                replay_diff = abs(result["interp_lpips"] - ref["interp_lpips"])
                assert replay_diff < 2e-6, (ident, rate, weight, replay_diff)
            records.append(dict(source_id=ident, target_bpp=rate, lambda_value=weight,
                                proxy_q_b=proxy_q, alpha_mean=mean_alpha, alpha_mean_drift=drift,
                                lpips_standard_difference=equivalence["abs_difference"],
                                endpoint_replay_difference=replay_diff, **result))
    save_json(OUT / "sources" / f"{ident}.json", records)
    return records


def summarize(records):
    index = {(r["source_id"], r["target_bpp"], r["lambda_value"]): r for r in records}
    ids = sorted({r["source_id"] for r in records})
    assert len(records) == len(index) == len(ids) * len(RATES) * len(LAMBDAS)
    complete = [ident for ident in ids if all(
        index[ident, rate, weight]["interp_lpips"] is not None
        for rate in RATES for weight in LAMBDAS
    )]
    assert complete
    draws = np.random.default_rng(20261124).integers(len(complete), size=(5000, len(complete)))
    summary = []
    for rate in RATES:
        for weight in LAMBDAS:
            strict_gains = []
            for ident in ids:
                base, current = index[ident, rate, 0.0], index[ident, rate, weight]
                strict = (max(base["relative_error"], current["relative_error"]) <= TOLERANCE
                          and abs(base["bpp"] - current["bpp"]) <= TOLERANCE * rate)
                delta = (base["interp_lpips"] - current["interp_lpips"]
                         if None not in (base["interp_lpips"], current["interp_lpips"]) else None)
                current.update(uniform_interp_lpips=base["interp_lpips"], gain=delta,
                               measured_gain=base["lpips"] - current["lpips"], strict_pair=strict)
                if strict:
                    strict_gains.append(current["measured_gain"])
            group = [index[ident, rate, weight] for ident in complete]
            gains = np.array([r["gain"] for r in group])
            low, high = np.quantile(gains[draws].mean(axis=1), (0.025, 0.975))
            summary.append(dict(target_bpp=rate, lambda_value=weight, n=len(group),
                                lpips=float(np.mean([r["interp_lpips"] for r in group])),
                                mean_gain=float(gains.mean()), ci95_low=float(low), ci95_high=float(high),
                                median_gain=float(np.median(gains)), wins=int((gains > 1e-5).sum()),
                                losses=int((gains < -1e-5).sum()), strict_n=len(strict_gains),
                                strict_mean_gain=float(np.mean(strict_gains)) if strict_gains else None))
    return summary, complete


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.5), sharex=True, sharey=True,
                             layout="constrained")
    for rate, ax in zip(RATES, axes.flat):
        rows = [r for r in summary if r["target_bpp"] == rate]
        x = [r["lambda_value"] for r in rows]
        ax.axhline(0, color="#777777", linestyle="--", linewidth=0.8)
        ax.fill_between(x, [r["ci95_low"] for r in rows], [r["ci95_high"] for r in rows],
                        color="#4b83b6", alpha=0.2)
        ax.plot(x, [r["mean_gain"] for r in rows], "o-", color="#235784", markersize=4)
        ax.set_title(f"{rate:g} bpp")
        ax.set_xticks(LAMBDAS)
        ax.grid(axis="y", alpha=0.18)
    fig.supxlabel("Regional strength scale λ")
    fig.supylabel("LPIPS gain over uniform α")
    fig.savefig(OUT / "lambda_lpips_gain.png", dpi=240)
    fig.savefig(OUT / "lambda_lpips_gain.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    frozen = json.loads(quant.PROTOCOL.read_text())
    assert Image.__version__ == frozen["jpeg"]["pillow"] and features.version("jpg") == frozen["jpeg"]["libjpeg"]
    protected = ["scripts/common.py", "scripts/diagnose_teacher.py", "scripts/quant_input_ablation.py",
                 "scripts/evaluate_quant_rd.py", "configs/manifest.json", frozen["checkpoint"],
                 "runs/quant_input_ablation_v1/scaler.json",
                 "runs/quant_input_ablation_v1/rgb_budget_quant/dev/epoch_014/metrics.json"]
    for path in protected:
        assert sha(ROOT / path) == frozen["protected_sha256"][path], path
    sources = [r for r in manifest() if r["split"] == "dev"]
    assert len(sources) == 80 and [r["id"] for r in sources] == frozen["source_ids"]
    refs = {r["id"]: {} for r in sources}
    anchors = json.loads((ROOT / protected[-1]).read_text())
    for record in anchors:
        weight = {"predicted_uniform": 0.0, "regional": 1.0}.get(record["method"])
        if weight is not None:
            refs[record["id"]][record["target"], weight] = record
    for record in json.loads((quant.OUT / "metrics.json").read_text()):
        if record["target"] == 0.65 and record["method"] == "ODTSR+CNN+Quant":
            refs[record["id"]][0.65, 1.0] = record
    assert all(len(r) == 5 for r in refs.values())
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(name=NAME, budgets=list(RATES), lambdas=list(LAMBDAS),
                    source_ids=frozen["source_ids"], checkpoint=frozen["checkpoint"],
                    checkpoint_sha256=frozen["protected_sha256"][frozen["checkpoint"]],
                    jpeg=frozen["jpeg"], strict_rate_tolerance=TOLERANCE,
                    script_sha256=sha(Path(__file__)))
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_path = OUT / "protocol.json"
        if protocol_path.exists():
            assert json.loads(protocol_path.read_text()) == protocol
        else:
            save_json(protocol_path, protocol)
        records, pending = [], []
        for row in sources:
            path = OUT / "sources" / f"{row['id']}.json"
            if path.exists():
                records.extend(json.loads(path.read_text()))
            else:
                pending.append(row)
        try:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=quant.init_worker) as pool:
                tasks = {pool.submit(evaluate, row, refs[row["id"]]): row["id"] for row in pending}
                for task in as_completed(tasks):
                    records.extend(task.result())
                    complete = len(records) // (len(RATES) * len(LAMBDAS))
                    save_json(OUT / "status.json", dict(time=now(), stage="running", complete=complete, total=80))
                    print(f"{complete:02d}/80 {tasks[task]}", flush=True)
            assert len(records) == 80 * len(RATES) * len(LAMBDAS)
            records.sort(key=lambda r: (r["target_bpp"], r["lambda_value"], r["source_id"]))
            summary, common_ids = summarize(records)
            write_csv(OUT / "per_source.csv", records)
            write_csv(OUT / "summary.csv", summary)
            plot(summary)
            save_json(OUT / "status.json", dict(time=now(), stage="complete", complete=80, total=80,
                      common_n=len(common_ids), excluded=sorted(set(refs) - set(common_ids)),
                      mean_alpha_drift_max=max(abs(r["alpha_mean_drift"]) for r in records),
                      endpoint_replay_max=max(r["endpoint_replay_difference"] for r in records
                                              if r["endpoint_replay_difference"] is not None)))
        except BaseException as exc:
            save_json(OUT / "status.json", dict(time=now(), stage="failed", error=repr(exc)))
            raise


if __name__ == "__main__":
    main()
