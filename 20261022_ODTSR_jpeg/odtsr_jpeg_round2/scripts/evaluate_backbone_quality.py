"""Evaluate the frozen regional CNN(II) with a different x4 SR backbone."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
import multiprocessing
from pathlib import Path
import time

import numpy as np
from PIL import Image, features
import torch

from collect_regional_stability_step2 import CKPT, SCALER, ExactRates, FrozenController
from collect_regional_transfer_teacher import OUT as CONTROLLER_RUN, pixel_weights, read
from common import ROOT, RUN, alpha_map, blend, manifest, rgb, save_json, sha, tensor
import diagnose_teacher as jpeg
from evaluate_quant_rd import PROTOCOL, TARGETS, write_csv
from generate_quality_backbone import INPUT_MULTIPLE
from train_regional_transfer_cnn import load_model, standardize, strict_pair


RESULTS = ROOT / "runs/backbone_quality"
BACKBONES = ("resshift", "pisa_sr", "tsd_sr")
RESIDUAL = CONTROLLER_RUN / "best.pt"


def init_worker():
    global CONTROLLER, MODEL
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jpeg.METRIC = jpeg.CachedLPIPS()
    CONTROLLER = FrozenController()
    MODEL = load_model(RESIDUAL)


@torch.inference_mode()
def evaluate_source(row, sr_path, multiple=1):
    lr, gt = (rgb(ROOT / row[key]) for key in ("lr", "hr"))
    sr = rgb(sr_path)
    padded_size = (4 * (lr.width + (-lr.width) % multiple),
                   4 * (lr.height + (-lr.height) % multiple))
    if sr.size != padded_size or gt.size != (lr.width * 4, lr.height * 4):
        raise ValueError(f"{row['id']}: LR {lr.size}, SR {sr.size}, HR {gt.size}")
    if sr.size != gt.size:
        sr = sr.crop((0, 0, gt.width, gt.height))
    base = lr.resize(gt.size, Image.Resampling.BICUBIC)
    labels = read(RUN / "labels" / f"{row['id']}.json")
    saved_rates = next(entry["rates"] for entry in labels["encodes"] if entry["alpha"] == 0)
    base_rates = {int(q): rate for q, rate in saved_rates.items()}
    references = CONTROLLER.features_and_alpha(lr, base, TARGETS, base_rates)
    quantized = torch.from_numpy(standardize(lr, [q for _, _, q in references]))
    weights = torch.tensor(pixel_weights(*gt.size), dtype=torch.float32)[None]
    lr_tensor = tensor(lr)[None]
    jpeg.METRIC.set_gt(gt)
    sr_lpips = jpeg.METRIC.check(sr)["standard"]
    baseline = ExactRates(sr)
    records = []
    for index, (rate, (_, reference_alpha, proxy_q)) in enumerate(zip(TARGETS, references)):
        mean = torch.tensor(float(reference_alpha.mean()), dtype=torch.float32).view(1, 1, 1)
        grid = MODEL(lr_tensor, rate, quantized[index:index + 1], weights, mean)
        alpha = alpha_map(grid[0].numpy(), *gt.size)
        if abs(float(alpha.mean(dtype=np.float64)) - mean.item()) > 5e-7:
            raise ValueError(f"{row['id']}: CNN(II) alpha mean drift at {rate} bpp")
        wo = baseline.result(rate)
        w = ExactRates(blend(base, sr, alpha)).result(rate)
        wo_lpips = wo["interp_lpips"] if wo is not None else None
        w_lpips = w["interp_lpips"] if w is not None else None
        record = dict(source_id=row["id"], target_bpp=rate, lpips_sr=sr_lpips,
                      lpips_jpeg_w_cnn=w_lpips, lpips_jpeg_wo_cnn=wo_lpips,
                      delta1_lpips=w_lpips - sr_lpips if w is not None else None,
                      delta2_lpips=wo_lpips - w_lpips if w is not None and wo is not None else None,
                      proxy_q=proxy_q, alpha_mean=mean.item(),
                      strict_pair=w is not None and wo is not None and strict_pair(w, wo, rate))
        for name, result in (("w_cnn", w), ("wo_cnn", wo)):
            for field in ("quality", "bpp", "lpips", "bracket", "bracket_bpp"):
                record[f"{name}_{field}"] = result[field] if result is not None else None
        records.append(record)
    return records


METRICS = ("lpips_sr", "lpips_jpeg_w_cnn", "lpips_jpeg_wo_cnn", "delta1_lpips", "delta2_lpips")


def summarize(records):
    summary = []
    for rate in TARGETS:
        group = [row for row in records if row["target_bpp"] == rate]
        paired = [row for row in group if row["delta2_lpips"] is not None]
        summary.append(dict(target_bpp=rate, n_total=len(group), n_paired=len(paired),
                            n_jpeg_w_cnn=sum(row["lpips_jpeg_w_cnn"] is not None for row in group),
                            n_jpeg_wo_cnn=sum(row["lpips_jpeg_wo_cnn"] is not None for row in group),
                            **{metric: float(np.mean([row[metric] for row in paired])) if paired else None
                               for metric in METRICS},
                            delta1_negative=sum(row["delta1_lpips"] < 0 for row in paired),
                            delta2_positive=sum(row["delta2_lpips"] > 0 for row in paired),
                            n_strict_pair=sum(row["strict_pair"] for row in group)))
    return summary


def run(args, folder):
    spec = read(PROTOCOL)
    validation = read(CONTROLLER_RUN / "validation_status.json")
    inputs = [RESIDUAL, CKPT, SCALER, PROTOCOL, ROOT / "configs/manifest.json"]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in inputs}
    backend = (Image.__version__, features.version("jpg"))
    if (backend != (spec["jpeg"]["pillow"], spec["jpeg"]["libjpeg"]) or validation["best_epoch"] != 12
            or hashes[str(RESIDUAL.relative_to(ROOT))] != validation["best_sha256"]
            or any(hashes[str(path.relative_to(ROOT))] != spec["protected_sha256"][str(path.relative_to(ROOT))]
                   for path in (CKPT, SCALER))):
        raise ValueError("Frozen checkpoints, scaler, or JPEG backend differ from prior evaluation")
    rows = [row for row in manifest() if row["split"] == "dev"]
    if [row["id"] for row in rows] != spec["source_ids"]:
        raise ValueError("Development split differs from prior evaluation")
    rows = rows[:args.limit]
    protocol = dict(backbone=args.backbone, targets_bpp=TARGETS, source_ids=[row["id"] for row in rows],
                    checkpoints_and_manifest=hashes, jpeg_backend=list(backend),
                    jpeg="4:4:4, Q=1–100, actual byte bpp brackets, no extrapolation",
                    controller="Frozen ODTSR CNN(II), epoch 12, x4 bicubic residual blending",
                    lpips="Full-image AlexNet v0.1, RGB against HR, CPU FP32",
                    delta1="LPIPS(JPEG w/ CNN) - LPIPS(SR)",
                    delta2="LPIPS(JPEG wo/ CNN) - LPIPS(JPEG w/ CNN)",
                    means="Equal weight on paired feasible sources per target bpp")
    protocol_path = folder / "protocol.json"
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError(f"Evaluation protocol changed in {folder}")
    save_json(protocol_path, protocol)
    generation = RESULTS / args.backbone / ("generation" if args.limit is None
                                            else f"generation_smoke_{args.limit}")
    generated_after = (generation / "generation.json").stat().st_mtime
    protocol_sr_dir = generation / "raw"
    multiple = INPUT_MULTIPLE[args.backbone]
    records = {}
    pending = {row["id"]: row for row in rows}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker) as pool:
        jobs = {}
        while pending or jobs:
            for ident, row in list(pending.items()):
                if len(jobs) >= 2 * args.workers:
                    break
                sr_path = protocol_sr_dir / Path(row["lr"]).name
                modified = sr_path.stat().st_mtime if sr_path.exists() else 0
                if modified < generated_after or time.time() - modified < 2:
                    if args.follow:
                        continue
                    raise FileNotFoundError(f"Waiting for a complete SR file at {sr_path}")
                with Image.open(sr_path) as sr:
                    sr.verify()
                digest = sha(sr_path)
                output = folder / "sources" / f"{ident}.json"
                saved = read(output) if output.exists() else {}
                if saved.get("sr_sha256") == digest:
                    records[ident] = saved["records"]
                else:
                    job = pool.submit(evaluate_source, row, sr_path, multiple)
                    jobs[job] = (ident, output, digest)
                del pending[ident]
            if not jobs:
                if pending:
                    time.sleep(5)
                continue
            done, _ = wait(jobs, timeout=5, return_when=FIRST_COMPLETED)
            for job in done:
                ident, output, digest = jobs.pop(job)
                records[ident] = job.result()
                save_json(output, dict(sr_sha256=digest, records=records[ident]))
                if len(records) % 5 == 0 or len(records) == len(rows):
                    print(f"{args.backbone}: {len(records)}/{len(rows)} evaluated", flush=True)
    ordered = [record for row in rows for record in records[row["id"]]]
    write_csv(folder / "per_source.csv", ordered)
    write_csv(folder / "summary.csv", summarize(ordered))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=INPUT_MULTIPLE)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--follow", action="store_true", help="Score each image as generation completes")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and not 1 <= args.limit <= 80):
        parser.error("Expected a positive worker count and a source limit from 1 to 80")
    folder = RESULTS / args.backbone / (f"smoke_{args.limit}" if args.limit is not None else "evaluation")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, folder)


if __name__ == "__main__":
    main()
