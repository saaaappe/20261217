"""Measure RGB PSNR from archived JPEG brackets on the 80 DIV2K dev images."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True
import numpy as np
from PIL import Image, features

MODELS = {"odtsr": "ODTSR", "tsd_sr": "TSD-SR", "codsr": "CODSR", "pisa_sr": "PiSA-SR",
          "freqortho_sr": "FreqOrtho-SR", "fidesr": "FiDeSR"}
RATES = (.4541, .55, .65, .75, .85, .95, 1.05, 1.1334)
THIRD = Path("runs/区域控制器稳定性-第三步")


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def archive_odtsr(root):
    direct = {(r["id"], float(r["target"])): r for r in
              records(root / "runs/quant_rd_v1/metrics.csv") if r["method"] == "ODTSR"}
    grouped = {}
    for ours in records(root / THIRD / "bpp_curve/per_source.csv"):
        ident, rate = ours["source_id"], float(ours["target_bpp"])
        base = direct[ident, rate]
        row = dict(target_bpp=rate, lpips_sr=float(ours["odtsr_uncompressed_lpips"]))
        for prefix, archived in (("wo_cnn", base), ("w_cnn", ours)):
            row[f"lpips_jpeg_{prefix}"] = float(archived["interp_lpips"])
            for key in ("bracket", "bracket_bpp"):
                row[f"{prefix}_{key}"] = json.loads(archived[key])
            for key in ("quality", "bpp", "lpips"):
                row[f"{prefix}_{key}"] = float(archived[key])
        grouped.setdefault(ident, []).append(row)
    return grouped


def init(project, names):
    global root, model_names, cnn_i, cnn_ii, odtsr, common, teacher, torch
    root, model_names = project, names
    sys.path.insert(0, str(root / "scripts"))
    import common
    import collect_regional_transfer_teacher as teacher
    from collect_regional_stability_step2 import FrozenController
    from train_regional_transfer_cnn import load_model
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = json.loads((root / "configs/quant_rd_v1.json").read_text())
    assert (Image.__version__, features.version("jpg")) == (spec["jpeg"]["pillow"], spec["jpeg"]["libjpeg"])
    frozen = json.loads((root / THIRD / "validation_status.json").read_text())
    assert frozen["best_epoch"] == 12 and common.sha(root / THIRD / "best.pt") == frozen["best_sha256"]
    cnn_i = FrozenController()
    cnn_ii = load_model(root / THIRD / "best.pt")
    odtsr = archive_odtsr(root) if "odtsr" in names else {}


def maps(lr, base, ident, rates, use_odtsr_anchors=False):
    labels = json.loads((root / "runs/step1/labels" / f"{ident}.json").read_text())
    b_rates = next(entry["rates"] for entry in labels["encodes"] if entry["alpha"] == 0)
    references = cnn_i.features_and_alpha(lr, base, rates, {int(q): r for q, r in b_rates.items()})
    from train_regional_transfer_cnn import standardize
    features = torch.from_numpy(standardize(lr, [ref[2] for ref in references]))
    weights = torch.tensor(teacher.pixel_weights(*base.size), dtype=torch.float32)[None]
    inp = common.tensor(lr)[None]
    with torch.inference_mode():
        if use_odtsr_anchors:
            from train_regional_transfer_cnn import RATES as anchor_rates, read_input
            cached_lr, cached_features, cached_means = read_input(root / THIRD, ident)
        for idx, (rate, (_, full, _)) in enumerate(zip(rates, references)):
            if use_odtsr_anchors and rate in anchor_rates:
                index = anchor_rates.index(rate)
                grid = cnn_ii(cached_lr.float()/255., rate, cached_features[index:index+1],
                              weights, cached_means[index])
                yield common.alpha_map(grid[0].numpy(), *base.size)
                continue
            mean = torch.tensor(float(full.mean()), dtype=torch.float32).view(1, 1, 1)
            grid = cnn_ii(inp, rate, features[idx:idx+1], weights, mean)
            yield common.alpha_map(grid[0].numpy(), *base.size)


def decode(image, qf, expected_bpp=None, with_rate=False):
    payload = common.encode(image, int(qf))
    measured = 8 * len(payload) / (image.width * image.height)
    if expected_bpp is not None:
        assert abs(measured - expected_bpp) < 1e-12, (image.size, qf, expected_bpp, measured)
    with Image.open(io.BytesIO(payload)) as decoded:
        rgb = decoded.convert("RGB")
    return (rgb, measured) if with_rate else rgb


def psnr(hr, image):
    error = np.asarray(image, dtype=np.int16) - hr
    mse = float(np.einsum("ijk,ijk->", error, error, dtype=np.int64)) / error.size
    return 10 * math.log10(255**2 / mse) if mse else math.inf


def source(row):
    ident = row["id"]
    lr, gt = (common.rgb(root / row[key]) for key in ("lr", "hr"))
    base = lr.resize(gt.size, Image.Resampling.BICUBIC)
    hr = np.asarray(gt, dtype=np.int16)
    has_odtsr = "odtsr" in model_names
    if has_odtsr:
        torch.set_num_threads(2)
        odtsr_maps = list(maps(lr, base, ident, RATES, use_odtsr_anchors=True))
        torch.set_num_threads(1)
    if any(name != "odtsr" for name in model_names):
        transfer_maps = list(maps(lr, base, ident, RATES))
    output = []
    for name in model_names:
        if name == "odtsr":
            path = root / row["sr"]
            archived = odtsr[ident]
            assert common.sha(path) == teacher.previous(ident)["asset_sha256"]["sr"]
        else:
            folder = root / "runs/backbone_quality" / name
            path = folder / "generation/raw" / Path(row["lr"]).name
            archived_source = json.loads((folder / "evaluation/sources" / f"{ident}.json").read_text())
            assert common.sha(path) == archived_source["sr_sha256"], (name, path)
            archived = archived_source["records"]
        sr = common.rgb(path)
        assert sr.width >= gt.width and sr.height >= gt.height
        if sr.size != gt.size:
            sr = sr.crop((0, 0, *gt.size))
        raw = psnr(hr, sr)

        @lru_cache(maxsize=None)
        def direct(qf, actual):
            return psnr(hr, decode(sr, qf, actual)), actual

        for rate, alpha, saved in zip(RATES, odtsr_maps if name=="odtsr" else transfer_maps, archived):
            assert rate == saved["target_bpp"]
            blended = common.blend(base, sr, alpha)
            item = dict(model=name, source_id=ident, target_bpp=rate, psnr_sr=raw, lpips_sr=saved["lpips_sr"])
            for prefix in ("wo_cnn", "w_cnn"):
                lo, hi, w = saved[f"{prefix}_bracket"]
                b_lo, b_hi = saved[f"{prefix}_bracket_bpp"]
                assert b_lo <= rate <= b_hi
                assert abs(b_lo + w * (b_hi-b_lo) - rate) < 1e-12
                def ours(q):
                    image, actual_rate = decode(blended, q, with_rate=True)
                    return psnr(hr, image), actual_rate
                if prefix == "wo_cnn":
                    low_psnr, replay_low = direct(lo, b_lo)
                    high_psnr, replay_high = direct(hi, b_hi)
                else:
                    low_psnr, replay_low = ours(lo)
                    high_psnr, replay_high = ((low_psnr, replay_low) if hi == lo else ours(hi))
                byte_match = replay_low == b_lo and replay_high == b_hi
                if not replay_low <= rate <= replay_high:
                    # A rounding difference moved an endpoint across the target.
                    # Find the exact new bracket with the original full QF scan.
                    if prefix != "w_cnn":
                        raise ValueError((name, ident, rate, replay_low, replay_high))
                    curve = {q:8*len(common.encode(blended,q))/(gt.width*gt.height) for q in range(1,101)}
                    lo = min((q for q in curve if curve[q] <= rate), key=lambda q:(rate-curve[q],q))
                    hi = min((q for q in curve if curve[q] >= rate), key=lambda q:(curve[q]-rate,q))
                    low_psnr, replay_low = ours(lo)
                    high_psnr, replay_high = ours(hi)
                w = (rate-replay_low)/(replay_high-replay_low) if replay_high>replay_low else 0.
                item.update({f"psnr_jpeg_{prefix}": (1-w)*low_psnr+w*high_psnr,
                             f"psnr_{prefix}_low": low_psnr, f"psnr_{prefix}_high": high_psnr,
                             f"qf_{prefix}_low": lo, f"qf_{prefix}_high": hi,
                             f"bpp_{prefix}_low": replay_low, f"bpp_{prefix}_high": replay_high,
                             f"archived_bracket_bytes_match_{prefix}": byte_match,
                             f"lpips_jpeg_{prefix}": saved[f"lpips_jpeg_{prefix}"]})
            output.append(item)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    project = args.project.resolve()
    rows = [r for r in json.loads((project / "configs/manifest.json").read_text()) if r["split"] == "dev"]
    assert len(rows) == 80
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(project, args.models)) as pool:
        with args.output.with_suffix(".tmp").open("w", newline="") as f:
            for index, batch in enumerate(pool.map(source, rows), 1):
                if index == 1:
                    writer = csv.DictWriter(f, fieldnames=list(batch[0]))
                    writer.writeheader()
                writer.writerows(batch)
                if index % 5 == 0 or index == 1:
                    print(f"{index}/{len(rows)} images", flush=True)
    args.output.with_suffix(".tmp").replace(args.output)
