"""Extend the 0.4541 bpp regional stability sweep to negative lambda."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import json
import multiprocessing
from pathlib import Path

import numpy as np
from PIL import Image, features
import torch

from common import ROOT, RUN, alpha_map, assets, blend, manifest, now, save_json, sha, tensor
import diagnose_teacher as jpeg
import evaluate_quant_rd as quant
from evaluate_quant_rd import write_csv

PRIOR = ROOT / "runs/区域控制器稳定性-第一步"
OUT = PRIOR / "0.4541bpp_负lambda补测"
TARGET = 0.4541
NEGATIVE = (-1.0, -0.75, -0.5, -0.25)


def bounded_alpha(raw, mean):
    """Project into [0,1] while preserving the spatial mean."""
    if raw.min() >= 0 and raw.max() <= 1:
        return raw, False
    low, high = -float(raw.max()), 1.0 - float(raw.min())
    for _ in range(28):
        mid = (low + high) / 2
        if np.clip(raw + mid, 0, 1).mean(dtype=np.float64) < mean:
            low = mid
        else:
            high = mid
    return np.clip(raw + (low + high) / 2, 0, 1), True


@torch.inference_mode()
def evaluate(row, uniform):
    ident = row["id"]
    lr, gt, base, sr = assets(row)
    frozen = json.loads((quant.PROTOCOL).read_text())["protected_sha256"]
    for kind in ("lr", "hr", "sr"):
        assert sha(ROOT / row[kind]) == frozen[row[kind]]
    jpeg.METRIC.set_gt(gt)
    grid = np.load(quant.OUT / f"grids/{ident}/{TARGET}.npy")
    full = alpha_map(grid, gt.width, gt.height)
    assert 0 <= full.min() <= full.max() <= 1
    mean = float(full.mean())
    precise_mean = float(full.mean(dtype=np.float64))
    assert mean == float(uniform["alpha_mean"])
    check = jpeg.Encodes(blend(base, sr, mean))
    q_uniform = int(uniform["quality"])
    assert check.rate(q_uniform) == float(uniform["bpp"])
    assert abs(check.score(q_uniform) - float(uniform["lpips"])) < 2e-6
    records = []
    for weight in NEGATIVE:
        raw = mean + weight * (full - mean)
        scaled, projected = bounded_alpha(raw, precise_mean)
        drift = float(scaled.mean(dtype=np.float64)) - precise_mean
        assert 0 <= scaled.min() <= scaled.max() <= 1 and abs(drift) <= 5e-7
        curve = jpeg.Encodes(blend(base, sr, scaled))
        result = curve.result(TARGET)
        assert result is not None, (ident, weight, "target bpp outside attainable range")
        strict = (max(float(uniform["relative_error"]), result["relative_error"]) <= 0.02
                  and abs(float(uniform["bpp"]) - result["bpp"]) <= TARGET * 0.02)
        records.append(dict(source_id=ident, target_bpp=TARGET, lambda_value=weight,
                            alpha_mean_drift=drift, projected=projected, raw_min=float(raw.min()),
                            raw_max=float(raw.max()), gain=float(uniform["interp_lpips"]) - result["interp_lpips"],
                            measured_gain=float(uniform["lpips"]) - result["lpips"],
                            strict_pair=strict, **result))
    save_json(OUT / "sources" / f"{ident}.json", records)
    return records


def summarize(negative):
    with (PRIOR / "summary.csv").open() as stream:
        previous = [r for r in csv.DictReader(stream) if float(r["target_bpp"]) == TARGET]
    summary = []
    draws = np.random.default_rng(20261124).integers(80, size=(5000, 80))
    negative.sort(key=lambda r: (r["lambda_value"], r["source_id"]))
    for weight in NEGATIVE:
        group = [r for r in negative if r["lambda_value"] == weight]
        assert len(group) == len({r["source_id"] for r in group}) == 80
        gains = np.array([r["gain"] for r in group])
        low, high = np.quantile(gains[draws].mean(axis=1), (0.025, 0.975))
        strict = [r["measured_gain"] for r in group if r["strict_pair"]]
        summary.append(dict(target_bpp=TARGET, lambda_value=weight, n=len(group),
                            lpips=float(np.mean([r["interp_lpips"] for r in group])),
                            mean_gain=float(gains.mean()), ci95_low=float(low), ci95_high=float(high),
                            median_gain=float(np.median(gains)), wins=int((gains > 1e-5).sum()),
                            losses=int((gains < -1e-5).sum()), strict_n=len(strict),
                            strict_mean_gain=float(np.mean(strict)) if strict else None,
                            projected_n=sum(r["projected"] for r in group)))
    assert len(previous) == 5 and all(int(r["n"]) == 80 for r in previous)
    for row in previous:
        row["projected_n"] = 0
    return summary + previous


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [float(r["lambda_value"]) for r in summary]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    ax.axhline(0, color="#777777", linestyle="--", linewidth=0.8)
    ax.fill_between(x, [float(r["ci95_low"]) for r in summary], [float(r["ci95_high"]) for r in summary],
                    color="#4b83b6", alpha=0.2, label="Paired 95% bootstrap interval")
    ax.plot(x, [float(r["mean_gain"]) for r in summary], "o-", color="#235784", markersize=4)
    ax.set(title="0.4541 bpp", xlabel="Regional strength scale λ", ylabel="LPIPS gain over uniform α",
           xticks=x, xticklabels=[f"{value:g}".replace("-", "−") for value in x])
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.savefig(OUT / "lambda_lpips_gain.png", dpi=240)
    fig.savefig(OUT / "lambda_lpips_gain.pdf")
    plt.close(fig)


def main():
    frozen = json.loads(quant.PROTOCOL.read_text())
    assert features.version("jpg") == frozen["jpeg"]["libjpeg"] and Image.__version__ == frozen["jpeg"]["pillow"]
    previous = PRIOR / "per_source.csv"
    with previous.open() as stream:
        uniform = {r["source_id"]: r for r in csv.DictReader(stream)
                   if float(r["target_bpp"]) == TARGET and float(r["lambda_value"]) == 0}
    dev = [row for row in manifest() if row["split"] == "dev"]
    assert len(dev) == 80 and uniform.keys() == {row["id"] for row in dev}
    protocol = dict(target_bpp=TARGET, negative_lambdas=list(NEGATIVE), source_ids=frozen["source_ids"],
                    jpeg=frozen["jpeg"], previous_results_sha256=sha(previous),
                    script_sha256=sha(Path(__file__)),
                    alpha_constraint="Only if out of bounds, solve mean(clip(raw+offset,0,1)) = original mean")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_path = OUT / "protocol.json"
        if protocol_path.exists():
            assert json.loads(protocol_path.read_text()) == protocol
        else:
            save_json(protocol_path, protocol)
        records, pending = [], []
        for row in dev:
            cache = OUT / "sources" / f"{row['id']}.json"
            if cache.exists():
                records.extend(json.loads(cache.read_text()))
            else:
                pending.append(row)
        with ProcessPoolExecutor(max_workers=16, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=jpeg.init_worker) as pool:
            tasks = {pool.submit(evaluate, row, uniform[row["id"]]): row["id"] for row in pending}
            for task in as_completed(tasks):
                records.extend(task.result())
                completed = len(records) // len(NEGATIVE)
                print(f"{completed:02d}/80 {tasks[task]}", flush=True)
        assert len(records) == 320
        summary = summarize(records)
        write_csv(OUT / "negative_per_source.csv", records)
        write_csv(OUT / "summary.csv", summary)
        plot(summary)
        save_json(OUT / "status.json", dict(time=now(), stage="complete", complete=80, total=80,
                  alpha_mean_drift_max=max(abs(r["alpha_mean_drift"]) for r in records)))


if __name__ == "__main__":
    main()
