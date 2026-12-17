"""Verify and plot backbone quality experiments at common bpp."""

import argparse
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_backbone_quality import BACKBONES, METRICS, RESULTS, TARGETS, summarize, write_csv
from generate_quality_backbone import NEW_BACKBONES


def read_records(backbone):
    with (RESULTS / backbone / "evaluation" / "per_source.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    records = {}
    for row in rows:
        key = (row["source_id"], float(row["target_bpp"]))
        record = {name: float(row[name]) if row[name] else None for name in METRICS}
        sr, jpeg, baseline, delta1, delta2 = (record[name] for name in METRICS)
        if jpeg is not None and not math.isclose(delta1, jpeg - sr, abs_tol=1e-12):
            raise ValueError(f"{backbone} {key}: inconsistent delta1")
        if jpeg is not None and baseline is not None and not math.isclose(delta2, baseline - jpeg, abs_tol=1e-12):
            raise ValueError(f"{backbone} {key}: inconsistent delta2")
        if key in records:
            raise ValueError(f"{backbone}: duplicate source/rate {key}")
        records[key] = dict(**record, source_id=key[0], target_bpp=key[1], strict_pair=row["strict_pair"] == "True")
    if len(records) != 80 * len(TARGETS) or set(rate for _, rate in records) != set(TARGETS):
        raise ValueError(f"{backbone}: incomplete full-development results")
    return records


def compare(backbones=BACKBONES, filename="summary.csv"):
    by_backbone = {backbone: read_records(backbone) for backbone in backbones}
    first = by_backbone[backbones[0]]
    if any(records.keys() != first.keys() for records in by_backbone.values()):
        raise ValueError("Compared backbones have different source/rate pairs")
    common = {
        rate: {ident for ident, target in first
               if target == rate and all(records[ident, rate]["delta2_lpips"] is not None
                                         for records in by_backbone.values())}
        for rate in TARGETS
    }
    rows = []
    for backbone, records in by_backbone.items():
        own = summarize(list(records.values()))
        shared = summarize([row for (ident, rate), row in records.items() if ident in common[rate]])
        for metrics, same_sources in zip(own, shared):
            rows.append(dict(backbone=backbone, **metrics, n_common=same_sources["n_paired"],
                             **{f"common_{key}": same_sources[key] for key in METRICS}))
    write_csv(RESULTS / filename, rows)
    return rows


def plot(rows, stem="bpp_lpips"):
    labels = {"resshift": "ResShift", "pisa_sr": "PiSA-SR", "tsd_sr": "TSD-SR", "vosr2": "VOSR 2.0"}
    colors = {"resshift": "#2a6599", "pisa_sr": "#ad512a", "tsd_sr": "#388353", "vosr2": "#7a448e"}
    labels.update(freqortho_sr="FreqOrtho-SR", codsr="CODSR", fidesr="FiDeSR")
    colors.update(freqortho_sr="#bf8300", codsr="#007e83", fidesr="#c64075")
    backbones = dict.fromkeys(row["backbone"] for row in rows)
    panels = [
        ("common_lpips_jpeg_w_cnn", "LPIPS · JPEG with CNN and raw SR"),
        ("common_delta1_lpips", "Δ₁ LPIPS · JPEG with CNN minus SR"),
        ("common_delta2_lpips", "Δ₂ LPIPS · JPEG without CNN minus with CNN"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4), layout="constrained")
    for index, (ax, (metric, title)) in enumerate(zip(axes, panels)):
        for backbone in backbones:
            group = [row for row in rows if row["backbone"] == backbone]
            values = np.array([row[metric] for row in group], dtype=float)
            rates = [row["target_bpp"] for row in group]
            ax.plot(rates, values, "o-", ms=3.8, color=colors[backbone], label=labels[backbone])
            if index == 0:
                ax.plot(rates, [row["common_lpips_sr"] for row in group], "--", lw=1.25, color=colors[backbone])
        if index > 0:
            ax.axhline(0, color="#555555", linewidth=.75)
        ax.set(title=title, xlabel="Target bpp", xticks=[.4541, .65, .85, 1.05, 1.1334])
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(title="Raw SR is dashed", frameon=False, fontsize=8, title_fontsize=8,
                   ncols=2 if len(backbones) > 4 else 1)
    for suffix in ("png", "pdf"):
        fig.savefig(RESULTS / f"{stem}.{suffix}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--include-vosr2", action="store_true")
    selection.add_argument("--all-options", action="store_true")
    args = parser.parse_args()
    if args.all_options:
        plot(compare((*BACKBONES, "vosr2", *NEW_BACKBONES), "summary_all_options.csv"), "bpp_lpips_all_options")
    elif args.include_vosr2:
        plot(compare((*BACKBONES, "vosr2"), "summary_with_vosr2.csv"), "bpp_lpips_with_vosr2")
    else:
        plot(compare())
