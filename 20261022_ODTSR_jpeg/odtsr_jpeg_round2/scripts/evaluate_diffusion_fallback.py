"""Replace the bicubic blending endpoint while freezing the ODTSR controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import fcntl
import io
import json
import multiprocessing
from pathlib import Path
import traceback

import lpips
import numpy as np
from PIL import Image, features
import torch
from torch.nn.functional import interpolate

from collect_regional_stability_step2 import CKPT, SCALER, ExactRates, FrozenController
from collect_regional_transfer_teacher import OUT, pixel_weights, previous, read
from common import ROOT, RUN, alpha_map, assets, blend, manifest, rgb, save_json, sha, tensor
import diagnose_teacher as jpeg
from evaluate_backbone_quality import RESULTS as BACKBONES, RESIDUAL
from evaluate_quant_rd import TARGETS, write_csv
from generate_quality_backbone import INPUT_MULTIPLE
from train_regional_transfer_cnn import load_model, read_input, standardize, strict_pair


RESULTS = ROOT / "runs/diffusion_fallback_20261214"
BASELINE_CSV = OUT / "bpp_curve/per_source.csv"
CANDIDATES = ("resshift", "vosr2")
DIAGNOSTIC_RATES = (0.4541, 0.65, 1.1334)
EXAMPLES = ("0152", "0496", "0517")
CELL = 256


def cell_means(array):
    rows, cols = (np.arange(0, length, CELL) for length in array.shape)
    sums = np.add.reduceat(np.add.reduceat(array, rows, axis=0), cols, axis=1)
    areas = np.outer(np.diff([*rows, array.shape[0]]), np.diff([*cols, array.shape[1]]))
    return sums / areas, areas


class RegionalLPIPS(jpeg.CachedLPIPS):
    @torch.inference_mode()
    def regional_score(self, image):
        inputs = tensor(image)[None] * 2 - 1
        outputs = self.model.net(self.model.scaling_layer(inputs))
        value, spatial = 0, 0
        for index, activation in enumerate(outputs):
            distance = (lpips.normalize_tensor(activation) - self.features[index]).square()
            layer = self.model.lins[index](distance)
            value = value + layer.mean((2, 3), keepdim=True)
            spatial = spatial + interpolate(layer, inputs.shape[-2:], mode="bilinear", align_corners=False)
        return value.item(), cell_means(spatial[0, 0].numpy())[0]


class RegionalRates(ExactRates):
    def __init__(self, image):
        super().__init__(image)
        self.regions = {}

    def score(self, q):
        if q not in self.scores:
            with Image.open(io.BytesIO(self.payload(q))) as decoded:
                self.scores[q], self.regions[q] = jpeg.METRIC.regional_score(decoded.convert("RGB"))
        return self.scores[q]


def init_worker():
    global CONTROLLER, MODEL
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jpeg.METRIC = RegionalLPIPS()
    CONTROLLER = FrozenController()
    MODEL = load_model(RESIDUAL)


def load_candidate(row, name, size):
    folder = BACKBONES / name
    path = folder / "generation/raw" / Path(row["lr"]).name
    cache = read(folder / "evaluation/sources" / f"{row['id']}.json")
    if sha(path) != cache["sr_sha256"]:
        raise ValueError(f"Changed {name} SR for {row['id']}")
    image = rgb(path)
    multiple = INPUT_MULTIPLE[name]
    expected = tuple(length + (-(length // 4) % multiple) * 4 for length in size)
    if image.size != expected:
        raise ValueError(f"{name} output {image.size}, expected {expected} for {row['id']}")
    return image.crop((0, 0, *size)), cache


def measure_baseline(image, cached, diagnose, audit):
    curve = (RegionalRates if diagnose else ExactRates)(image)
    lo, hi, fraction = cached["bracket"]
    q = cached["quality"]
    same_rates = all(curve.rate(quality) == expected for quality, expected in
                     zip((lo, hi, q), (*cached["bracket_bpp"], cached["bpp"])))
    if same_rates and not audit:
        if not diagnose:
            return curve, cached, False
        actual = curve.score(q)
        interpolated = (1 - fraction) * curve.score(lo) + fraction * curve.score(hi)
        if max(abs(actual - cached["lpips"]), abs(interpolated - cached["interp_lpips"])) <= 2e-6:
            return curve, {**cached, "lpips": actual, "interp_lpips": interpolated}, False
    result = curve.result(cached["target_bpp"])
    if result is None:
        raise ValueError("Rebuilt ODTSR+bicubic result does not bracket the target")
    return curve, {**cached, **result}, True


def record_result(ident, rate, method, result, baseline, archived, rescanned, direct=None):
    paired = strict_pair(result, baseline, rate)
    return dict(source_id=ident, target_bpp=rate, method=method,
                interp_lpips=result["interp_lpips"], baseline_lpips=baseline["interp_lpips"],
                cnn_i_lpips=baseline["cnn_i_interp_lpips"],
                gain=baseline["interp_lpips"] - result["interp_lpips"],
                direct_gain=direct["interp_lpips"] - result["interp_lpips"] if direct else None,
                quality=result["quality"], bpp=result["bpp"], lpips=result["lpips"],
                baseline_quality=baseline["quality"], baseline_bpp=baseline["bpp"],
                baseline_actual_lpips=baseline["lpips"], strict_pair=paired,
                archived_baseline_lpips=archived["interp_lpips"], baseline_rescanned=rescanned,
                strict_gain=baseline["lpips"] - result["lpips"] if paired else None,
                bracket=result["bracket"], bracket_bpp=result["bracket_bpp"])


def direct_result(record, rate):
    return dict(interp_lpips=record["lpips_jpeg_wo_cnn"], quality=record["wo_cnn_quality"],
                bpp=record["wo_cnn_bpp"], lpips=record["wo_cnn_lpips"],
                relative_error=abs(record["wo_cnn_bpp"] - rate) / rate,
                bracket=record["wo_cnn_bracket"], bracket_bpp=record["wo_cnn_bracket_bpp"])


def save_example(folder, ident, badness, images):
    iy, ix = map(int, np.unravel_index(np.argmax(badness), badness.shape))
    width, height = next(iter(images.values())).size
    box = (ix * CELL, iy * CELL, min((ix + 1) * CELL, width), min((iy + 1) * CELL, height))
    crops = {name: image.crop(box) for name, image in images.items()}
    canvas = Image.new("RGB", (len(crops) * CELL, CELL))
    for index, crop in enumerate(crops.values()):
        canvas.paste(crop, (index * CELL, 0))
    folder.mkdir(parents=True, exist_ok=True)
    canvas.save(folder / f"{ident}.png")
    save_json(folder / f"{ident}.json", dict(columns=list(crops), crop_box=box, target_bpp=0.65))


@torch.inference_mode()
def evaluate_source(row, baseline_by_rate, folder):
    ident = row["id"]
    reference = previous(ident)
    for key in ("lr", "hr", "sr"):
        if sha(ROOT / row[key]) != reference["asset_sha256"][key]:
            raise ValueError(f"Changed {key} for {ident}")
    lr, gt, base, odtsr = assets(row)
    candidates, cached = {}, {}
    for name in CANDIDATES:
        candidates[name], cache = load_candidate(row, name, gt.size)
        cached[name] = {entry["target_bpp"]: entry for entry in cache["records"]}

    labels = read(RUN / "labels" / f"{ident}.json")
    rates = next(entry["rates"] for entry in labels["encodes"] if entry["alpha"] == 0)
    refs = CONTROLLER.features_and_alpha(lr, base, TARGETS, {int(q): bpp for q, bpp in rates.items()})
    quantized = torch.from_numpy(standardize(lr, [q for _, _, q in refs]))
    weights = torch.tensor(pixel_weights(*gt.size), dtype=torch.float32)[None]
    lr_tensor = tensor(lr)[None]
    cached_lr, anchor_features, anchor_means = read_input(OUT, ident)
    if not torch.equal(lr_tensor, cached_lr.float() / 255.):
        raise ValueError(f"Changed controller LR cache for {ident}")
    anchor_index = {r["target_bpp"]: index for index, r in enumerate(reference["rates"])}
    jpeg.METRIC.set_gt(gt)
    originals = {"bicubic": base, "odtsr": odtsr, **candidates}
    raw_scores, raw_regions, strength = {}, {}, {}
    base_rgb, gt_rgb = np.asarray(base, dtype=np.float32), np.asarray(gt, dtype=np.float32)
    for name, image in originals.items():
        raw_scores[name], raw_regions[name] = jpeg.METRIC.regional_score(image)
        pixels = np.asarray(image, dtype=np.float32)
        strength[name] = dict(mean_abs_residual_from_bicubic=float(np.abs(pixels - base_rgb).mean()),
                              rgb_psnr=float(20 * np.log10(255 / np.sqrt(np.square(pixels - gt_rgb).mean()))))
    _, areas = cell_means(np.zeros((gt.height, gt.width), dtype=np.uint8))
    badness = raw_regions["odtsr"] - raw_regions["bicubic"]
    records, regions = [], []
    for index, (rate, (_, original_alpha, proxy_q)) in enumerate(zip(TARGETS, refs)):
        archived = baseline_by_rate[rate]
        mean = torch.tensor(float(original_alpha.mean()), dtype=torch.float32).view(1, 1, 1)
        features_at_rate = quantized[index:index + 1]
        if rate in anchor_index:
            anchor = anchor_index[rate]
            mean = anchor_means[anchor]
            features_at_rate = anchor_features[anchor:anchor + 1]
        grid = MODEL(lr_tensor, rate, features_at_rate, weights, mean)
        alpha = alpha_map(grid[0].numpy(), *gt.size)
        if proxy_q != archived["proxy_q"] or abs(float(alpha.mean(dtype=np.float64)) - mean.item()) > 5e-7:
            raise ValueError(f"Frozen alpha settings changed for {ident} at {rate}")
        diagnose = rate in DIAGNOSTIC_RATES
        baseline_curve, baseline, rescanned = measure_baseline(
            blend(base, odtsr, alpha), archived, diagnose, diagnose and ident in EXAMPLES)
        if diagnose:
            local_base = baseline_curve.regions[baseline["quality"]]
            local_alpha = cell_means(alpha)[0]

        for name, fallback in candidates.items():
            direct = direct_result(cached[name][rate], rate)
            records.append(record_result(ident, rate, name + "_direct", direct, baseline, archived, rescanned))
            curve_type = RegionalRates if diagnose else ExactRates
            curve = curve_type(blend(fallback, odtsr, alpha))
            result = curve.result(rate)
            if result is None:
                raise ValueError(f"No JPEG rate bracket for {ident}, {name}, {rate}")
            records.append(record_result(ident, rate, "odtsr_" + name, result, baseline, archived, rescanned, direct))
            if diagnose:
                closest = result["quality"]
                local_fused = curve.regions[closest]
                for iy, ix in np.ndindex(areas.shape):
                    regions.append(dict(source_id=ident, target_bpp=rate, fallback=name,
                                        cell_y=iy, cell_x=ix, pixels=int(areas[iy, ix]),
                                        alpha=float(local_alpha[iy, ix]),
                                        odtsr_worse=bool(badness[iy, ix] > 0),
                                        **{key: float(values[iy, ix]) for key, values in raw_regions.items()},
                                        jpeg_baseline=float(local_base[iy, ix]),
                                        jpeg_fused=float(local_fused[iy, ix]),
                                        jpeg_gain=float(local_base[iy, ix] - local_fused[iy, ix]),
                                        strict_pair=strict_pair(result, baseline, rate)))
                if name == "resshift":
                    uniform = ExactRates(blend(fallback, odtsr, mean.item())).result(rate)
                    if uniform is None:
                        raise ValueError(f"No uniform JPEG rate bracket for {ident} at {rate}")
                    records.append(record_result(ident, rate, "odtsr_resshift_uniform", uniform, baseline,
                                                 archived, rescanned, direct))
                    if rate == 0.65 and ident in EXAMPLES:
                        base_jpeg = rgb_from_bytes(baseline_curve.payload(baseline["quality"]))
                        fused_jpeg = rgb_from_bytes(curve.payload(closest))
                        save_example(folder / "examples", ident, badness,
                                     {"HR": gt, "bicubic": base, "ODTSR": odtsr, "ResShift": fallback,
                                      "ODTSR+bicubic JPEG": base_jpeg, "ODTSR+ResShift JPEG": fused_jpeg})
    return dict(records=records, regions=regions, raw=dict(source_id=ident, scores=raw_scores, strength=strength))


def rgb_from_bytes(payload):
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB")


def evaluate_and_save(row, baseline_by_rate, folder, path):
    save_json(path, evaluate_source(row, baseline_by_rate, folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()
    if args.workers < 1 or not 1 <= args.limit <= 80:
        parser.error("Use a positive worker count and a source limit from 1 to 80")
    folder = RESULTS if args.limit == 80 else RESULTS / f"smoke_{args.limit}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(folder, args)


def run(folder, args):
    baseline_protocol = read(OUT / "bpp_curve/protocol.json")
    existing = read(BACKBONES / "resshift/evaluation/protocol.json")
    rows = [row for row in manifest() if row["split"] == "dev"]
    if [row["id"] for row in rows] != baseline_protocol["source_ids"]:
        raise ValueError("ODTSR development sources changed")
    backend = [Image.__version__, features.version("jpg")]
    if backend != existing["jpeg_backend"]:
        raise ValueError(f"Unexpected JPEG backend {backend}")
    for path in (CKPT, SCALER, RESIDUAL, ROOT / "configs/manifest.json"):
        key = str(path.relative_to(ROOT))
        if sha(path) != existing["checkpoints_and_manifest"][key]:
            raise ValueError(f"Changed frozen input: {path}")
    rows = rows[:args.limit]
    spec = dict(source_ids=[row["id"] for row in rows], target_bpp=list(TARGETS),
                diagnostic_bpp=list(DIAGNOSTIC_RATES),
                candidates=list(CANDIDATES), jpeg_backend=backend,
                hashes={str(path.relative_to(ROOT)): sha(path) for path in
                        (Path(__file__).resolve(), BASELINE_CSV, CKPT, SCALER, RESIDUAL)},
                fusion="fallback + frozen CNN(II) alpha * (ODTSR - fallback)",
                quantization_proxy="Original bicubic JPEG Q and original frozen scaler",
                baseline="Same reconstructed alpha; reuse stored rate bracket if endpoint byte counts match, "
                         "otherwise rescan Q=1..100. Report differences from archived baseline.",
                local_lpips="Mean spatial AlexNet v0.1 LPIPS in nonoverlapping HR 256x256 cells",
                worse_region="Raw ODTSR spatial LPIPS > raw bicubic spatial LPIPS in the same cell",
                jpeg="Exhaustive Q=1..100, 4:4:4, interpolate per-image at actual byte bpp",
                strict_pair="Both actual bpp errors and pair difference <= 2% of target")
    spec_path = folder / "protocol.json"
    if spec_path.exists() and read(spec_path) != spec:
        raise ValueError(f"Existing output uses a different protocol: {folder}")
    save_json(spec_path, spec)
    baselines = {row["id"]: {} for row in rows}
    with BASELINE_CSV.open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["source_id"] in baselines:
                fields = ("target_bpp", "proxy_q", "quality", "bpp", "lpips", "interp_lpips",
                          "relative_error", "bracket", "bracket_bpp", "cnn_i_interp_lpips")
                baseline = {key: json.loads(record[key]) for key in fields}
                baselines[record["source_id"]][baseline["target_bpp"]] = baseline
    data, failures = {}, []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(rows)), initializer=init_worker,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {}
        for row in rows:
            ident = row["id"]
            path = folder / "sources" / f"{ident}.json"
            if path.exists():
                data[ident] = read(path)
            else:
                jobs[pool.submit(evaluate_and_save, row, baselines[ident], folder, path)] = (ident, path)
        for job in as_completed(jobs):
            ident, path = jobs[job]
            try:
                job.result()
            except Exception:
                failures.append(ident)
                print(f"Failed to evaluate {ident}", flush=True)
                traceback.print_exc()
                continue
            data[ident] = read(path)
            if len(data) % 5 == 0 or len(data) == len(rows):
                print(f"{len(data)}/{len(rows)} evaluated", flush=True)
    if failures:
        raise RuntimeError(f"Evaluation failed for {', '.join(failures)}; completed sources can be resumed")
    ordered = [data[row["id"]] for row in rows]
    write_csv(folder / "per_source.csv", [row for item in ordered for row in item["records"]])
    write_csv(folder / "per_region.csv", [row for item in ordered for row in item["regions"]])
    write_csv(folder / "raw_sr.csv", [dict(source_id=item["raw"]["source_id"], method=method,
                                          lpips=score, **item["raw"]["strength"][method])
                                    for item in ordered for method, score in item["raw"]["scores"].items()])


if __name__ == "__main__":
    main()
