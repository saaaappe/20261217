#!/usr/bin/env python3
"""Export four lossless figures from the frozen 0805 experiment, then ZIP."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from step1_jpeg import ROOT, bicubic, sr

OUT = ROOT / "reports/0805_position_bitrate_figures"
ARCHIVE = OUT.with_suffix(".zip")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
COLORS = {"fur": "#d52b42", "edge": "#007caa"}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = next(r for r in read_csv(ROOT / "configs/manifest.csv") if r["image_id"] == "0805")
    roi_data = json.loads((ROOT / "configs/rois.json").read_text())["showcase"]
    boxes = {r["roi_id"].removeprefix("0805_"): tuple(r["box"])
             for r in roi_data if r["image_id"] == "0805"}
    metrics = read_csv(ROOT / "runs/main/roi_metrics.csv")
    base = {"GT": load(ROOT / source["hr_path"]), "B": bicubic(source), "S": sr(source)}
    paths = []

    # Keep the entire GT image at native resolution, with the two frozen ROIs.
    header = 142
    overview = Image.new("RGB", (base["GT"].width, base["GT"].height + header), "white")
    overview.paste(base["GT"], (0, header))
    draw = ImageDraw.Draw(overview)
    draw.text((24, 15), "DIV2K 0805 | Frozen ROI locations on GT", font=font(34, True), fill="#17202a")
    for i, (key, name) in enumerate((("fur", "A: Fur"), ("edge", "B: Edge"))):
        box = boxes[key]
        color = COLORS[key]
        draw.text((24 + i * 1000, 77), f"{name} | HR box {box} | 512 x 512", font=font(25, True), fill=color)
        x0, y0, x1, y1 = box
        draw.rectangle((x0 - 3, y0 + header - 3, x1 + 2, y1 + header + 2), outline="white", width=12)
        draw.rectangle((x0, y0 + header, x1 - 1, y1 + header - 1), outline=color, width=7)
        tw = draw.textbbox((0, 0), name, font=font(28, True))[2] + 26
        draw.rectangle((x0, y0 + header - 48, x0 + tw, y0 + header), fill=color)
        draw.text((x0 + 12, y0 + header - 42), name, font=font(28, True), fill="white")
    path = OUT / "01_0805_two_ROIs.png"
    overview.save(path)
    paths.append(path)

    jobs = [("fur", "0.4541", "02"), ("edge", "0.4541", "03"), ("edge", "1.1334", "04")]
    for key, rate, number in jobs:
        row = next(r for r in metrics if r["image_id"] == "0805" and r["roi_id"] == f"0805_{key}" and r["target_bpp"] == rate)
        box = boxes[key]
        assert tuple(int(row[k]) for k in ("x0", "y0", "x1", "y1")) == box
        images = dict(base)
        images["JS"] = load(ROOT / "runs/main/jpeg/target" / rate / "S/0805.jpg")
        images["JB"] = load(ROOT / "runs/main/jpeg/target" / rate / "B/0805.jpg")
        # Audit full-image bitrate directly from the existing JPEG files.
        for method, suffix in (("B", "b"), ("S", "s")):
            jpeg = ROOT / "runs/main/jpeg/target" / rate / method / "0805.jpg"
            actual = jpeg.stat().st_size * 8 / (base["GT"].width * base["GT"].height)
            assert abs(actual - float(row[f"bpp_{suffix}"])) < 1e-12
        margin, gap, crop_y, bottom = 24, 20, 180, 112
        w = h = 512
        panel = Image.new("RGB", (2 * margin + 5 * w + 4 * gap, crop_y + h + bottom), "white")
        draw = ImageDraw.Draw(panel)
        name = "A: Fur" if key == "fur" else "B: Edge"
        draw.text((margin, 16), f"0805 | {name} | Target {rate} bpp | HR box {box}", font=font(29, True), fill=COLORS[key])
        draw.text((margin, 64), f"Actual full-image rate: ODTSR + JPEG {float(row['bpp_s']):.6f} bpp (Q={row['q_s']});  Bicubic + JPEG {float(row['bpp_b']):.6f} bpp (Q={row['q_b']})", font=font(23), fill="#333333")
        labels = [("GT", "GT", None), ("B", "Bicubic x4", "lpips_b_pre"), ("S", "ODTSR", "lpips_s_pre"), ("JS", "ODTSR + JPEG", "lpips_s_post"), ("JB", "Bicubic + JPEG", "lpips_b_post")]
        for i, (image_key, label, metric_key) in enumerate(labels):
            x = margin + i * (w + gap)
            draw.text((x, 115), label, font=font(25, True), fill="#17202a")
            if metric_key:
                draw.text((x, 151), f"LPIPS = {float(row[metric_key]):.6f}", font=font(21), fill="#444444")
            crop = images[image_key].crop(box)
            panel.paste(crop, (x, crop_y))
            # No resizing or annotation is applied to any crop pixel.
            assert np.array_equal(np.asarray(panel.crop((x, crop_y, x + w, crop_y + h))), np.asarray(crop))
        benefit = float(row["u_post"])
        assert abs(benefit - (float(row["lpips_b_post"]) - float(row["lpips_s_post"]))) < 1e-12
        direction = "decrease" if benefit > 0 else "increase"
        draw.text((margin, crop_y + h + 20), f"Compressed comparison: LPIPS {direction} = {abs(benefit):.6f} with ODTSR + JPEG vs Bicubic + JPEG", font=font(27, True), fill=COLORS[key])
        draw.text((margin, crop_y + h + 66), f"U_post = LPIPS(Bicubic + JPEG, GT) - LPIPS(ODTSR + JPEG, GT) = {benefit:+.6f} | Lower LPIPS is better | Native 512 x 512 crops", font=font(22), fill="#333333")
        path = OUT / f"{number}_0805_{key}_{rate}bpp.png"
        panel.save(path)
        with Image.open(path) as saved:
            assert np.array_equal(np.asarray(saved), np.asarray(panel))
        paths.append(path)

    assert len(paths) == 4
    with ZipFile(ARCHIVE, "w", compression=ZIP_STORED) as archive:
        for path in paths:
            archive.write(path, arcname=path.name)
    with ZipFile(ARCHIVE) as archive:
        assert len(archive.namelist()) == 4 and archive.testzip() is None
    for path in paths:
        with Image.open(path) as im:
            print(f"{path.name}: {im.size}, {path.stat().st_size:,} bytes")
    print(f"ZIP: {ARCHIVE} ({ARCHIVE.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
