#!/usr/bin/env python3
"""Combine and package the frozen Step1 subjective figures without recompression."""
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "runs/main/figures/subjective_tiff"
MONTAGE = FIG / "Step1_all_subjective_uncompressed.tiff"
ARCHIVE = ROOT / "reports/Step1_subjective_all_uncompressed.zip"
SELECTION = ROOT / "configs/subjective_selection.json"


def selected_path(relative):
    path = (ROOT / "configs" / relative).resolve()
    if path.parent != FIG.resolve() or path.suffix.lower() != ".tiff":
        raise ValueError(f"Unexpected figure path: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def main():
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if len(selection) != 10:
        raise ValueError(f"Expected 10 frozen subjective panels, found {len(selection)}")
    panels = [selected_path(item["panel"]) for item in selection]
    overviews = [selected_path(item["overview"]) for item in selection]
    if len(set(panels + overviews)) != 20:
        raise ValueError("Duplicate subjective figure path")

    # Two columns and five rows; every source panel is pasted at native pixel size.
    margin, gap = 24, 24
    sizes = []
    for path in panels:
        with Image.open(path) as im:
            if im.mode != "RGB" or im.tag_v2[259] != 1:
                raise ValueError(f"Source is not uncompressed RGB TIFF: {path}")
            sizes.append(im.size)
    col_widths = [max(sizes[i][0] for i in range(col, 10, 2)) for col in range(2)]
    row_heights = [max(sizes[2*row][1], sizes[2*row+1][1]) for row in range(5)]
    width = 2*margin + sum(col_widths) + gap
    height = 2*margin + sum(row_heights) + 4*gap
    montage = Image.new("RGB", (width, height), "white")
    y = margin
    for row in range(5):
        x = margin
        for col in range(2):
            with Image.open(panels[2*row + col]) as im:
                montage.paste(im, (x, y))
            x += col_widths[col] + gap
        y += row_heights[row] + gap
    montage.save(MONTAGE, format="TIFF", compression="raw")
    with Image.open(MONTAGE) as im:
        assert im.mode == "RGB" and im.tag_v2[259] == 1 and im.size == (width, height)

    files = [MONTAGE] + panels + overviews
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE, "w", compression=ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, arcname=path.name)
    with ZipFile(ARCHIVE) as archive:
        assert len(archive.namelist()) == 21
        assert all(item.compress_type == ZIP_STORED for item in archive.infolist())
        assert archive.testzip() is None
    print(f"Montage: {MONTAGE} ({width}x{height}, uncompressed RGB TIFF)")
    print(f"Archive: {ARCHIVE} (21 TIFF files, ZIP stored without compression)")


if __name__ == "__main__":
    main()
