"""Replay ResShift JPEG metrics and isolate scalar blending from CNN spatial allocation."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from functools import lru_cache
from pathlib import Path
import multiprocessing

import numpy as np
from PIL import Image
import torch

import evaluate_backbone_quality as quality
from common import ROOT, RUN, Curve, alpha_map, blend, manifest, rgb, save_json, sha, tensor
import diagnose_teacher as jpeg


OUT = Path(__file__).resolve().parent
RATES = (0.4541, 0.65, 1.1334)
ALPHAS = (0.50, 0.75, 0.90, 0.95, 0.975)
MODELS = ("resshift", "pisa_sr", "tsd_sr")


def cuda_tensor(image):
    return tensor(image).to("cuda")


def init_worker(device):
    quality.init_worker()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        jpeg.tensor = cuda_tensor
        jpeg.METRIC.model.to(device)


def interp(curve, rate, score):
    lo, hi, weight = curve.bracket(rate)
    return (1 - weight) * score(lo) + weight * score(hi)


def score_curve(image, rates, saved_rates=None):
    curve = quality.ExactRates(image, saved_rates)
    return {rate: curve.result(rate)["interp_lpips"] for rate in rates}


def replay(image, rates, originals, branch, direct):
    curve = Curve(image)

    @lru_cache(maxsize=None)
    def score(q):
        image = curve.decoded(q)
        return jpeg.METRIC.check(image)["standard"] if direct else jpeg.METRIC.score(image)

    scores = {}
    max_error = 0.
    for rate in rates:
        original = originals[rate]
        lo, hi, weight = curve.bracket(rate)
        assert [lo, hi, weight] == original[f"{branch}_bracket"]
        assert [curve.rates[lo], curve.rates[hi]] == original[f"{branch}_bracket_bpp"]
        q = curve.nearest(rate)
        assert q == original[f"{branch}_quality"] and curve.rates[q] == original[f"{branch}_bpp"]
        result = interp(curve, rate, score)
        interp_error = abs(result - original[f"lpips_jpeg_{branch}"])
        nearest_error = abs(score(q) - original[f"{branch}_lpips"])
        max_error = max(max_error, interp_error, nearest_error)
        assert max_error <= 2e-7, (rate, branch, max_error)
        scores[rate] = result
    return scores, max_error


@torch.inference_mode()
def evaluate(row, direct):
    ident = row["id"]
    name = Path(row["lr"]).name
    sr_root = quality.RESULTS / "resshift"
    raw_path = sr_root / "generation/raw" / name
    lr, gt, sr = rgb(ROOT / row["lr"]), rgb(ROOT / row["hr"]), rgb(raw_path)
    assert sr.size == gt.size == (lr.width * 4, lr.height * 4)
    assert np.array_equal(np.asarray(sr), np.asarray(rgb(sr_root / "sr" / name)))
    base = lr.resize(gt.size, Image.Resampling.BICUBIC)
    assert np.array_equal(np.asarray(blend(base, sr, 1.)), np.asarray(sr))
    labels = quality.read(RUN / "labels" / f"{ident}.json")
    rates = next(entry["rates"] for entry in labels["encodes"] if entry["alpha"] == 0)
    base_rates = {int(q): v for q, v in rates.items()}

    originals = {}
    for model in MODELS:
        saved = quality.read(quality.RESULTS / model / "evaluation/sources" / f"{ident}.json")
        if model == "resshift":
            assert sha(raw_path) == saved["sr_sha256"]
        originals[model] = {record["target_bpp"]: record for record in saved["records"]}
    for rate, original in originals["resshift"].items():
        for model in MODELS[1:]:
            assert all(originals[model][rate][k] == original[k] for k in ("proxy_q", "alpha_mean"))

    jpeg.METRIC.set_gt(gt)
    sr_lpips = jpeg.METRIC.check(sr)["standard"]
    original = originals["resshift"]
    assert all(abs(record["lpips_sr"] - sr_lpips) <= 2e-7 for record in original.values())
    raw, max_error = replay(sr, RATES, original, "wo_cnn", direct)
    bicubic = score_curve(base, RATES, base_rates)
    fixed = {a: score_curve(blend(base, sr, a), RATES) for a in ALPHAS}
    references = quality.CONTROLLER.features_and_alpha(lr, base, RATES, base_rates)
    quantized = torch.from_numpy(quality.standardize(lr, [q for _, _, q in references]))
    weights = torch.tensor(quality.pixel_weights(*gt.size), dtype=torch.float32)[None]
    lr_tensor = tensor(lr)[None]
    rows = []
    for index, (rate, (_, reference_alpha, q)) in enumerate(zip(RATES, references)):
        mean = float(reference_alpha.mean())
        assert q == original[rate]["proxy_q"] and mean == original[rate]["alpha_mean"]
        grid = quality.MODEL(lr_tensor, rate, quantized[index:index + 1], weights,
                             torch.tensor(mean).view(1, 1, 1))
        alpha = alpha_map(grid[0].numpy(), *gt.size)
        assert abs(float(alpha.mean(dtype=np.float64)) - mean) <= 5e-7
        regional, error = replay(blend(base, sr, alpha), [rate], original, "w_cnn", direct)
        uniform = score_curve(blend(base, sr, mean), [rate])[rate]
        weaker = score_curve(blend(base, sr, 1 - 0.25 * (1 - alpha)), [rate])[rate]
        actual_gain = original[rate]["wo_cnn_lpips"] - original[rate]["w_cnn_lpips"]
        rows.append(dict(source_id=ident, bpp=rate, alpha_mean=mean, sr_lpips=sr_lpips,
                         jpeg_bicubic=bicubic[rate], jpeg_sr=raw[rate], jpeg_uniform=uniform,
                         jpeg_regional=regional[rate], jpeg_quarter_blend=weaker,
                         **{f"jpeg_alpha_{a:g}": fixed[a][rate] for a in ALPHAS},
                         strict_pair=original[rate]["strict_pair"], actual_delta2=actual_gain,
                         replay_error=max(max_error, error), direct_lpips=direct))
    return rows


def write_summary(records, output):
    rng = np.random.default_rng(20261209)
    summary = []
    for rate in RATES:
        group = [r for r in records if r["bpp"] == rate]
        assert len(group) == 80
        means = {key: float(np.mean([r[key] for r in group]))
                 for key in group[0] if key.startswith("jpeg_") or key.endswith("_lpips") or key == "alpha_mean"}
        row = dict(bpp=rate, n=len(group), **means)
        sample = rng.integers(len(group), size=(10000, len(group)))
        for name, control, trial in (("uniform_gain", "jpeg_sr", "jpeg_uniform"),
                                    ("spatial_gain", "jpeg_uniform", "jpeg_regional"),
                                    ("total_gain", "jpeg_sr", "jpeg_regional"),
                                    ("quarter_blend_gain", "jpeg_sr", "jpeg_quarter_blend")):
            gain = np.array([r[control] - r[trial] for r in group])
            lo, hi = np.quantile(gain[sample].mean(axis=1), (.025, .975))
            row.update({name: gain.mean(), f"{name}_lo": lo, f"{name}_hi": hi,
                        f"{name}_wins": int(np.count_nonzero(gain > 0))})
        best_fixed = [min(r["jpeg_sr"], *(r[f"jpeg_alpha_{a:g}"] for a in ALPHAS)) for r in group]
        row.update(fixed_oracle_gain=means["jpeg_sr"] - float(np.mean(best_fixed)),
                   fixed_oracle_wins=sum(v < r["jpeg_sr"] for v, r in zip(best_fixed, group)),
                   strict_pair_n=sum(r["strict_pair"] for r in group),
                   strict_pair_gain=float(np.mean([r["actual_delta2"] for r in group if r["strict_pair"]])),
                   max_replay_error=max(r["replay_error"] for r in group))
        summary.append(row)
    quality.write_csv(output / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [r for r in manifest() if r["split"] == "dev"]
    direct_ids = {r["id"] for r in rows[:5]} | {"0039"}
    save_json(args.output / "protocol.json", dict(rates=RATES, fixed_alphas=[0, *ALPHAS, 1],
                                         source_ids=[r["id"] for r in rows], direct_lpips_sources=sorted(direct_ids),
                                         base="Same bicubic LR upsample as original evaluation",
                                         lpips_device=args.device,
                                         lpips_check="Compare original CPU scores to replay to within 2e-7",
                                         quarter_blend="alpha_new = 1 - 0.25 * (1 - alpha_region)",
                                         jpeg="Actual 4:4:4 JPEG, exhaustive Q=1–100 for each image",
                                         bootstrap="80 paired source rows, 10000 draws, seed 20261209"))
    ordered = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker, initargs=(args.device,)) as pool:
        jobs = {pool.submit(evaluate, row, row["id"] in direct_ids): row["id"] for row in rows}
        for job in as_completed(jobs):
            ident = jobs[job]
            ordered[ident] = job.result()
            save_json(args.output / "sources" / f"{ident}.json", ordered[ident])
            if len(ordered) % 5 == 0:
                print(f"{len(ordered)}/{len(rows)} ResShift sources diagnosed", flush=True)
    records = [r for row in rows for r in ordered[row["id"]]]
    quality.write_csv(args.output / "per_source.csv", records)
    write_summary(records, args.output)


if __name__ == "__main__":
    main()
