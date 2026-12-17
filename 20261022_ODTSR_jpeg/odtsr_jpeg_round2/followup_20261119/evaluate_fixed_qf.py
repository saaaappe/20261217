"""Search for a shared JPEG QF matching uncompressed ODTSR on Step1 dev."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
from statistics import mean

from PIL import Image, features

import evaluate_lpips_match as evaluator
import diagnose_teacher as jpeg_lpips
from common import assets, manifest, sha, tensor
from make_results import write_csv


BUDGET = 0.920
COARSE_QFS = (1, 20, 30, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100)


def evaluate_source(row, qualities):
    lr, gt, base, sr = assets(row)
    metric = jpeg_lpips.METRIC
    metric.set_gt(gt)
    reference = metric.score(sr)
    controlled = evaluator.predict_image(evaluator.MODEL, tensor(lr)[None], base, sr, BUDGET)
    curve = jpeg_lpips.Encodes(controlled)
    records = []
    for qf in qualities:
        post = curve.score(qf)
        records.append({
            "source_id": row["id"],
            "qf": qf,
            "cnn_input_bpp": BUDGET,
            "cnn_jpeg_bpp": curve.rate(qf),
            "cnn_jpeg_lpips": post,
            "odtsr_uncompressed_lpips": reference,
            "lpips_gap": post - reference,
        })
    return records


def summarize(records, references):
    groups = {}
    for record in records:
        ident = record["source_id"]
        assert abs(record["odtsr_uncompressed_lpips"] - references[ident]) <= 2e-7
        groups.setdefault(record["qf"], []).append(record)
    summaries = []
    for qf, group in sorted(groups.items()):
        assert len(group) == 80 and {r["source_id"] for r in group} == references.keys()
        rates = [r["cnn_jpeg_bpp"] for r in group]
        summaries.append({
            "qf": qf,
            "cnn_input_bpp": BUDGET,
            "cnn_mean_jpeg_bpp": mean(rates),
            "cnn_min_jpeg_bpp": min(rates),
            "cnn_max_jpeg_bpp": max(rates),
            "cnn_mean_jpeg_lpips": mean(r["cnn_jpeg_lpips"] for r in group),
            "odtsr_mean_uncompressed_lpips": mean(references.values()),
            "mean_lpips_gap": mean(r["lpips_gap"] for r in group),
            "cnn_at_least_as_good_count": sum(r["lpips_gap"] <= 0 for r in group),
            "n": len(group),
        })
    return summaries


def measure(pool, rows, qualities):
    if not qualities:
        return []
    print(f"Measuring QF {qualities}", flush=True)
    results = pool.map(partial(evaluate_source, qualities=qualities), rows)
    records = []
    for i, group in enumerate(results, 1):
        records.extend(group)
        if i % 10 == 0:
            print(f"{i}/80", flush=True)
    return records


def pick_best(summaries):
    return min(summaries, key=lambda row: (abs(row["mean_lpips_gap"]), row["qf"]))


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    assert sha(evaluator.CHECKPOINT) == evaluator.CHECKPOINT_SHA
    assert Image.__version__ == "12.3.0" and features.version("jpg") == "6.2"
    with (directory / "bpp_lpips_per_source.csv").open() as stream:
        references = {
            r["source_id"]: float(r["odtsr_uncompressed_lpips"])
            for r in csv.DictReader(stream) if float(r["cnn_target_bpp"]) == BUDGET
        }
    rows = [row for row in manifest() if row["split"] == "dev"]
    assert len(rows) == 80 and references.keys() == {row["id"] for row in rows}

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=evaluator.init_worker,
    ) as pool:
        records = measure(pool, rows, COARSE_QFS)
        coarse = summarize(records, references)
        best_index = coarse.index(pick_best(coarse))
        lo = coarse[max(0, best_index - 1)]["qf"]
        hi = coarse[min(len(coarse) - 1, best_index + 1)]["qf"]
        refine = set(range(lo + 1, hi))
        for a, b in zip(coarse, coarse[1:]):
            if a["mean_lpips_gap"] * b["mean_lpips_gap"] < 0:
                refine.update(range(a["qf"] + 1, b["qf"]))
        print(f"Closest in coarse scan {coarse[best_index]}", flush=True)
        records.extend(measure(pool, rows, sorted(refine - set(COARSE_QFS))))

    summary = summarize(records, references)
    best = pick_best(summary)
    for row in summary:
        row["closest"] = row is best
    write_csv(directory / "qf_lpips.csv", summary)
    write_csv(directory / "qf_lpips_per_source.csv", sorted(records, key=lambda r: (r["qf"], r["source_id"])))
    print(f"Closest measured row {best}", flush=True)


if __name__ == "__main__":
    main()
