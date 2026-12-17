"""Cross-backbone ablation of mean and spatial blending on the frozen dev split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, features
import torch

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
sys.path.insert(0, str(RESULTS.parents[1] / "scripts"))
from common import ROOT, alpha_map, blend, encode, manifest, rgb, sha, tensor
from collect_regional_stability_step2 import ExactRates
import diagnose_teacher as jpeg
import evaluate_backbone_quality as quality
from evaluate_quant_rd import write_csv

MODELS = ("resshift", "vosr2", "pisa_sr", "tsd_sr")
RATES = (0.4541, 0.65, 1.1334)


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jpeg.METRIC = jpeg.CachedLPIPS()


def luminance(image):
    rgb_array = np.asarray(image, dtype=np.float32)
    return 0.299 * rgb_array[:, :, 0] + 0.587 * rgb_array[:, :, 1] + 0.114 * rgb_array[:, :, 2]


def gradient_stats(sr_residual, gt_residual):
    """Compare added luminance gradients at the same location and orientation."""
    sr_energy = gt_energy = cross = 0.0
    for axis in (0, 1):
        pred, ref = np.diff(sr_residual, axis=axis), np.diff(gt_residual, axis=axis)
        sr_energy += np.sum(pred * pred, dtype=np.float64)
        gt_energy += np.sum(ref * ref, dtype=np.float64)
        cross += np.sum(pred * ref, dtype=np.float64)
    return dict(grad_cosine=cross / np.sqrt(sr_energy * gt_energy),
                grad_rms_ratio=np.sqrt(sr_energy / gt_energy))


@torch.inference_mode()
def evaluate(row):
    ident = row["id"]
    lr, gt = rgb(ROOT / row["lr"]), rgb(ROOT / row["hr"])
    base = lr.resize(gt.size, Image.Resampling.BICUBIC)
    base_y = luminance(base)
    gt_residual = luminance(gt) - base_y
    jpeg.METRIC.set_gt(gt)
    model_rows = []
    anchor = {}
    old_path = RESULTS / "resshift_diagnosis/gpu/sources" / f"{ident}.json"
    prior = {r["bpp"]: r for r in json.loads(old_path.read_text())}
    for model in MODELS:
        directory = RESULTS / model
        data = json.loads((directory / "evaluation/sources" / f"{ident}.json").read_text())
        raw = directory / "generation/raw" / Path(row["lr"]).name
        assert sha(raw) == data["sr_sha256"]
        sr = rgb(raw)
        assert sr.width >= gt.width and sr.height >= gt.height
        sr = sr.crop((0, 0, *gt.size))
        props = gradient_stats(luminance(sr) - base_y, gt_residual)
        fixed_q_bpp = 8 * len(encode(sr, 75)) / (sr.width * sr.height)
        records = {r["target_bpp"]: r for r in data["records"]}
        if model == "resshift":
            anchor = records
        else:
            weak_curve = ExactRates(blend(base, sr, 0.90))
        for rate in RATES:
            main = records[rate]
            mean = main["alpha_mean"]
            assert (mean, main["proxy_q"]) == (anchor[rate]["alpha_mean"], anchor[rate]["proxy_q"])
            direct, regional = main["lpips_jpeg_wo_cnn"], main["lpips_jpeg_w_cnn"]
            if model == "resshift":
                old = prior[rate]
                assert max(abs(old["jpeg_sr"] - direct), abs(old["jpeg_regional"] - regional)) < 2e-7
                assert old["alpha_mean"] == mean
                uniform, weak = old["jpeg_uniform"], old["jpeg_alpha_0.9"]
            else:
                uniform = ExactRates(blend(base, sr, mean)).result(rate)["interp_lpips"]
                weak = weak_curve.result(rate)["interp_lpips"]
            model_rows.append(dict(source_id=ident, model=model, bpp=rate, alpha_mean=mean,
                                   sr_lpips=main["lpips_sr"], direct_lpips=direct, regional_lpips=regional,
                                   uniform_lpips=uniform, fixed_090_lpips=weak,
                                   uniform_gain=direct - uniform, spatial_gain=uniform - regional,
                                   total_gain=direct - regional, fixed_090_gain=direct - weak,
                                   direct_q=main["wo_cnn_quality"], regional_q=main["w_cnn_quality"],
                                   direct_q75_bpp=fixed_q_bpp, **props))
    return model_rows


@torch.inference_mode()
def hold_direct_q(row):
    """Change the JPEG input, then restore the bit budget as a separate step."""
    ident = row["id"]
    rate = 0.65
    lr, gt = rgb(ROOT / row["lr"]), rgb(ROOT / row["hr"])
    base = lr.resize(gt.size, Image.Resampling.BICUBIC)
    jpeg.METRIC.set_gt(gt)
    output = []
    for model in MODELS:
        directory = RESULTS / model
        data = json.loads((directory / "evaluation/sources" / f"{ident}.json").read_text())
        main = next(r for r in data["records"] if r["target_bpp"] == rate)
        mean, q = main["alpha_mean"], main["proxy_q"]
        if model == MODELS[0]:
            inputs = torch.from_numpy(quality.standardize(lr, [q]))
            weights = torch.tensor(quality.pixel_weights(*gt.size), dtype=torch.float32)[None]
            grid = quality.MODEL(tensor(lr)[None], rate, inputs, weights, torch.tensor(mean).view(1, 1, 1))
            alpha = alpha_map(grid[0].numpy(), *gt.size)
            shared = mean, q
        assert (mean, q) == shared
        raw = directory / "generation/raw" / Path(row["lr"]).name
        assert sha(raw) == data["sr_sha256"]
        sr = rgb(raw).crop((0, 0, *gt.size))
        regional = ExactRates(blend(base, sr, alpha))
        lo, hi, w = main["wo_cnn_bracket"]
        a, b = main["wo_cnn_bracket_bpp"]
        assert abs((1-w)*a + w*b - rate) < 1e-10
        actual_bpp = (1-w) * regional.rate(lo) + w * regional.rate(hi)
        score = (1-w) * regional.score(lo) + w * regional.score(hi)
        rlo, rhi, rw = main["w_cnn_bracket"]
        assert [regional.rate(rlo), regional.rate(rhi)] == main["w_cnn_bracket_bpp"]
        replay = (1-rw) * regional.score(rlo) + rw * regional.score(rhi)
        assert abs(replay - main["lpips_jpeg_w_cnn"]) < 2e-7
        output.append(dict(source_id=ident, model=model, bpp=rate, held_q_bpp=actual_bpp,
                           held_q_lpips=score, fixed_q_gain=main["lpips_jpeg_wo_cnn"] - score,
                           rate_restore_gain=score - main["lpips_jpeg_w_cnn"],
                           total_gain=main["delta2_lpips"]))
    return output


def summarize(rows, rates):
    rng = np.random.default_rng(20261209)
    draws = rng.integers(80, size=(10000, 80))
    summary = []
    for model in MODELS:
        for rate in rates:
            selected = [r for r in rows if r["model"] == model and r["bpp"] == rate]
            assert len({r["source_id"] for r in selected}) == len(selected) == 80
            result = dict(model=model, bpp=rate, n=80)
            for key in selected[0]:
                if key in ("source_id", "model", "bpp"):
                    continue
                values = np.array([r[key] for r in selected])
                result[key] = np.mean(values)
                if key.endswith("_gain"):
                    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
                    result.update({key + "_ci_lo": lo, key + "_ci_hi": hi, key + "_wins": sum(values > 0)})
            summary.append(result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--hold-q", action="store_true", help="Decompose the 0.65 bpp result at fixed JPEG Q")
    args = parser.parse_args()
    rows = [r for r in manifest() if r["split"] == "dev"]
    for model in MODELS:
        protocol = json.loads((RESULTS / model / "evaluation/protocol.json").read_text())
        assert protocol["source_ids"] == [r["id"] for r in rows]
        assert protocol["jpeg_backend"] == [Image.__version__, features.version("jpg")]
    results = []
    init, measure = (quality.init_worker, hold_direct_q) if args.hold_q else (init_worker, evaluate)
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        for i, records in enumerate(pool.map(measure, rows), 1):
            results.extend(records)
            if i % 8 == 0:
                print(f"{i}/{len(rows)} sources", flush=True)
    prefix = "held_q_" if args.hold_q else ""
    write_csv(OUT / (prefix + "per_source.csv"), results)
    write_csv(OUT / (prefix + "summary.csv"), summarize(results, (0.65,) if args.hold_q else RATES))


if __name__ == "__main__":
    main()
