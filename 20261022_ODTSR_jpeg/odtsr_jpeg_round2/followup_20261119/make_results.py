"""Build the bpp table and a two-row figure from measured JPEG results."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image
import torch

from evaluate_lpips_match import ROOT, RUN, BUDGETS, load_model, predict_image
from common import assets, encode, manifest, tensor
from diagnose_teacher import CachedLPIPS


OUTPUT = Path(__file__).resolve().parent
RD_RUN = ROOT / "runs/step1_rd_v1"


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def paired_records(path):
    fresh = read_json(path)
    old = read_json(RD_RUN / "metrics.json")
    reference = read_json(RUN / "compression_loss_supplement/per_source.json")
    old_reference = {row["id"]: row["pre_lpips"] for row in reference if row["method"] == "S"}
    new_reference = {row["id"]: row["reference_lpips"] for row in fresh}
    assert len(new_reference) == 80 and new_reference.keys() == old_reference.keys()
    assert max(abs(new_reference[key] - old_reference[key]) for key in new_reference) <= 2e-7
    assert {row["target"] for row in fresh} == set(BUDGETS)

    def pack(row, measurement):
        reference_value = new_reference[row["id"]]
        return {
            "source_id": row["id"],
            "cnn_target_bpp": row["target"],
            "cnn_jpeg_bpp": row["bpp"],
            "cnn_jpeg_qf": row["quality"],
            "cnn_jpeg_lpips": row["lpips"],
            "odtsr_uncompressed_lpips": reference_value,
            "lpips_gap": row["lpips"] - reference_value,
            "cnn_interpolated_lpips": row["interp_lpips"],
            "measurement": measurement,
        }

    records = [pack(row, "new") for row in fresh]
    records.extend(pack(row, "existing") for row in old if row["method"] == "ODTSR+CNN")
    return sorted(records, key=lambda row: (row["cnn_target_bpp"], row["source_id"]))


def summarize(records):
    summaries = []
    targets = sorted({row["cnn_target_bpp"] for row in records})
    bootstrap = np.random.default_rng(20261123).integers(0, 80, size=(5000, 80))
    for target in targets:
        group = [row for row in records if row["cnn_target_bpp"] == target]
        assert len(group) == len({row["source_id"] for row in group}) == 80
        assert all(row["measurement"] == group[0]["measurement"] for row in group)
        gaps = np.array([row["lpips_gap"] for row in group])
        low, high = np.quantile(gaps[bootstrap].mean(axis=1), [0.025, 0.975])
        qualities = [row["cnn_jpeg_qf"] for row in group]
        summaries.append({
            "cnn_target_bpp": target,
            "cnn_mean_jpeg_bpp": mean(row["cnn_jpeg_bpp"] for row in group),
            "cnn_mean_jpeg_lpips": mean(row["cnn_jpeg_lpips"] for row in group),
            "odtsr_mean_uncompressed_lpips": mean(row["odtsr_uncompressed_lpips"] for row in group),
            "mean_lpips_gap": mean(gaps),
            "gap_ci95_low": low,
            "gap_ci95_high": high,
            "cnn_at_least_as_good_count": int(np.count_nonzero(gaps <= 0)),
            "cnn_mean_interpolated_lpips": mean(row["cnn_interpolated_lpips"] for row in group),
            "cnn_min_qf": min(qualities),
            "cnn_median_qf": median(qualities),
            "cnn_max_qf": max(qualities),
            "n": len(group),
            "measurement": group[0]["measurement"],
        })
    best = min(summaries, key=lambda row: abs(row["mean_lpips_gap"]))
    for row in summaries:
        row["closest"] = row is best
    return summaries, best


def decode(payload):
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB")


def render_figure(source, crop, target_record, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.set_num_threads(4)
    row = next(row for row in manifest() if row["id"] == source and row["split"] == "dev")
    lr, gt, base, sr = assets(row)
    x, y, size = crop
    assert min(x, y) >= 0 and size > 0 and x + size <= gt.width and y + size <= gt.height
    box = (x, y, x + size, y + size)
    controlled = predict_image(load_model(), tensor(lr)[None], base, sr, target_record["cnn_target_bpp"])

    q_cnn = target_record["cnn_jpeg_qf"]
    jpeg_cnn_bytes = encode(controlled, q_cnn)
    bpp_cnn = 8 * len(jpeg_cnn_bytes) / (gt.width * gt.height)
    assert bpp_cnn == target_record["cnn_jpeg_bpp"]

    labels = read_json(RUN / f"labels/{source}.json")
    sr_rates = next(e["rates"] for e in labels["encodes"] if e["alpha"] == 1.0 and e["rates"])
    q_sr = min(range(1, 101), key=lambda q: (abs(sr_rates[str(q)] - bpp_cnn), q))
    jpeg_sr_bytes = encode(sr, q_sr)
    bpp_sr = 8 * len(jpeg_sr_bytes) / (gt.width * gt.height)
    assert bpp_sr == sr_rates[str(q_sr)]
    jpeg_cnn, jpeg_sr = decode(jpeg_cnn_bytes), decode(jpeg_sr_bytes)

    metric = CachedLPIPS()
    metric.set_gt(gt)
    pre_cnn, post_cnn, pre_sr, post_sr = [metric.score(im) for im in (controlled, jpeg_cnn, sr, jpeg_sr)]
    assert abs(post_cnn - target_record["cnn_jpeg_lpips"]) <= 2e-7
    assert abs(pre_sr - target_record["odtsr_uncompressed_lpips"]) <= 2e-7

    panels = [(gt, base, controlled, jpeg_cnn), (gt, base, sr, jpeg_sr)]
    labels = ("ODTSR+CNN", "ODTSR")
    captions = (
        (None, None, f"LPIPS {pre_cnn:.4f}", f"QF {q_cnn}  ·  {bpp_cnn:.3f} bpp\nLPIPS {post_cnn:.4f}"),
        (None, None, f"LPIPS {pre_sr:.4f}", f"QF {q_sr}  ·  {bpp_sr:.3f} bpp\nLPIPS {post_sr:.4f}"),
    )
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    width, height = 9.10, 4.85
    fig = plt.figure(figsize=(width, height), facecolor="white")
    left, panel, gap = 1.30, 1.87, 0.064
    bottoms = (2.70, 0.52)
    for i, title in enumerate(("GT", "LR", "SR", "JPEG")):
        fig.text((left + i * (panel + gap) + panel / 2) / width, 4.71 / height, title,
                 ha="center", va="center", fontsize=11, weight="bold", color="#171717")
    for images, method, footer, bottom in zip(panels, labels, captions, bottoms):
        fig.text(0.09 / width, (bottom + panel / 2) / height, method, va="center",
                 fontsize=10.3, weight="bold", color="#171717")
        for j, (image, caption) in enumerate(zip(images, footer)):
            col = left + j * (panel + gap)
            axis = fig.add_axes((col / width, bottom / height, panel / width, panel / height))
            axis.imshow(image.crop(box), interpolation="nearest")
            axis.set_axis_off()
            if caption:
                fig.text((col + panel / 2) / width, (bottom - 0.035) / height, caption,
                         ha="center", va="top", fontsize=7.7, color="#303030", linespacing=1.1)
    fig.text(left / width, 0.09 / height, f"DIV2K {source}   ·   LR shown at ×4 (bicubic)",
             va="center", fontsize=7.5, color="#595959")
    fig.savefig(output.with_suffix(".png"), dpi=240)
    fig.savefig(output.with_suffix(".pdf"), dpi=300)
    plt.close(fig)
    print(f"figure {source}, crop={box}: CNN {pre_cnn:.6f} -> {post_cnn:.6f}, "
          f"QF {q_cnn}, {bpp_cnn:.6f} bpp; ODTSR {pre_sr:.6f} -> {post_sr:.6f}, "
          f"QF {q_sr}, {bpp_sr:.6f} bpp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--crop", nargs=3, type=int, metavar=("X", "Y", "SIZE"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if bool(args.source) != bool(args.crop):
        parser.error("--source and --crop must be provided together")
    args.output.mkdir(parents=True, exist_ok=True)
    records = paired_records(args.metrics)
    summaries, best = summarize(records)
    write_csv(args.output / "bpp_lpips.csv", summaries)
    write_csv(args.output / "bpp_lpips_per_source.csv", records)
    print(json.dumps(best, indent=2))
    if args.source:
        figure_row = next(
            row for row in records
            if row["source_id"] == args.source and row["cnn_target_bpp"] == best["cnn_target_bpp"]
        )
        render_figure(args.source, args.crop, figure_row, args.output / "qualitative_jpeg")


if __name__ == "__main__":
    main()
