"""Report regional preferences from regions.csv, or rebuild it from odtsr_jpeg_round2 with NumPy.

A positive difference means a lower spatial LPIPS for ODTSR than bicubic.
Each endpoint is encoded as a whole image. JPEG scores are interpolated
at the target rate. All regions are complete, nonoverlapping 256 x 256 cells.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

FILE = Path(__file__).with_suffix(".csv")
SCORES = ("gain_raw", "gain_0.4541", "gain_1.1334")
AMPLITUDES = ("Y_log_amplitude_0.4541", "Y_log_amplitude_1.1334")
FIELDS = ("id", "cell_y", "cell_x", *SCORES, *AMPLITUDES)


def export(root):
    import numpy as np

    runs = root / "runs"
    cfg = json.loads((root / "configs/protocol.json").read_text())
    assert cfg["targets_bpp"] == [0.4541, 1.1334] and cfg["alphas"] == [0, .25, .5, .75, 1]
    assert json.loads((root / "configs/quant_input_ablation_v1.json").read_text())["channels"][0] == "Y_log_amplitude"
    ids = sorted(r["id"] for r in json.loads((root / "configs/manifest.json").read_text()) if r["split"] == "dev")
    raw = {}
    with (runs / "diffusion_fallback_20261214/per_region.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if int(r["pixels"]) != 256**2:
                continue
            key = r["source_id"], int(r["cell_y"]), int(r["cell_x"])
            pair = float(r["bicubic"]), float(r["odtsr"])
            assert raw.setdefault(key, pair) == pair  # Repeated before JPEG across rates and endpoints.
    rows = []
    for ident in ids:
        with np.load(runs / f"step1/labels/{ident}.npz") as labels:
            assert labels["valid"].all()
            costs, areas = labels["costs"].astype(float), labels["areas"]
        with np.load(runs / f"quant_input_ablation_v1/features/{ident}.npz") as features:
            amp = features["features"][:, 0].astype(float)  # Unstandardized channel.
        assert costs.shape == (2, 5, *areas.shape) and amp.shape == (2, *areas.shape)
        for y, x in zip(*np.where(areas == 256**2)):
            b, s = raw.pop((ident, y, x))
            rows.append((ident, y, x, b - s, *(costs[:, 0, y, x] - costs[:, 4, y, x]), *amp[:, y, x]))
    assert len(ids) == 80 and len(rows) == 2751 and not raw
    with FILE.open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([FIELDS, *rows])


def report():
    with FILE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(r["id"], r["cell_y"], r["cell_x"]) for r in rows}) == 2751
    assert len({r["id"] for r in rows}) == 80
    for r in rows:
        for field in SCORES + AMPLITUDES:
            r[field] = float(r[field])
            assert math.isfinite(r[field])
    print(f"{len(rows)} complete cells in 80 images. Positive means ODTSR wins.")
    for field in SCORES:
        wins = [r["id"] for r in rows if r[field] > 0]
        losses = [r["id"] for r in rows if r[field] < 0]
        print(field, "positive", len(wins), "negative", len(losses), "ties", len(rows) - len(wins) - len(losses),
              "images with both signs", len(set(wins) & set(losses)))
    for first, second in ((0, 1), (0, 2), (1, 2)):
        a, b = SCORES[first], SCORES[second]
        to_neg = sum(r[a] > 0 > r[b] for r in rows)
        to_pos = sum(r[a] < 0 < r[b] for r in rows)
        print(f"{a} -> {b}: + to - {to_neg}, - to + {to_pos}, flips {to_neg + to_pos}")
    rows.sort(key=lambda r: (r[AMPLITUDES[0]], r["id"], int(r["cell_y"]), int(r["cell_x"])))
    n = len(rows) // 3
    print("Tertiles of Y_log_amplitude at 0.4541 bpp, cells weighted equally")
    for i, name in enumerate(("low", "middle", "high")):
        group = rows[i*n:(i+1)*n]
        for field in SCORES:
            wins = sum(r[field] > 0 for r in group)
            print(f"{name:6} {field} {wins}/{n} ({wins/n:.2%}) mean {mean(r[field] for r in group):+.7f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, help="rebuild CSV from this odtsr_jpeg_round2 directory")
    args = parser.parse_args()
    if args.project:
        export(args.project)
    report()
