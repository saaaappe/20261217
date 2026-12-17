#!/usr/bin/env python3
"""Measure Step1 LPIPS on full images, matched complete 256px tiles, and fixed ROIs."""
import csv
import io
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image

from step1_jpeg import ROOT, bicubic, jpeg_bytes, rows, sr, write_csv

torch.set_num_threads(4)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
MODEL = None


def metric():
    global MODEL
    if MODEL is None:
        MODEL = lpips.LPIPS(net="alex", version="0.1").eval().to(DEVICE)
        for param in MODEL.parameters():
            param.requires_grad_(False)
    return MODEL


def as_tensor(image):
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(127.5).sub_(1)


@torch.inference_mode()
def full_lpips(image, gt):
    a = as_tensor(image).unsqueeze(0).to(DEVICE)
    b = as_tensor(gt).unsqueeze(0).to(DEVICE)
    value = float(metric()(a, b).item())
    del a, b
    return value


@torch.inference_mode()
def patch_lpips(image, gt, boxes, batch_size=16):
    out = []
    start = 0
    while start < len(boxes):
        width = boxes[start][2] - boxes[start][0]
        height = boxes[start][3] - boxes[start][1]
        end = start
        while end < len(boxes) and end - start < batch_size and (
            boxes[end][2] - boxes[end][0], boxes[end][3] - boxes[end][1]
        ) == (width, height):
            end += 1
        batch = boxes[start:end]
        a = torch.stack([as_tensor(image.crop(box)) for box in batch]).to(DEVICE)
        b = torch.stack([as_tensor(gt.crop(box)) for box in batch]).to(DEVICE)
        out.extend(float(x) for x in metric()(a, b).flatten().cpu().tolist())
        del a, b
        start = end
    return out


def grid_boxes(width, height):
    return [(x, y, x + 256, y + 256)
            for y in range(0, height - 255, 256)
            for x in range(0, width - 255, 256)]


def load_jpeg(image, quality, dest):
    payload = jpeg_bytes(image, int(quality))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size != len(payload):
        dest.write_bytes(payload)
    with Image.open(io.BytesIO(payload)) as decoded:
        return decoded.convert("RGB"), len(payload)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def process_one(source, obs_by_id, match_by_id, showcase):
    image_id = source["image_id"]
    with Image.open(ROOT / source["hr_path"]) as im:
        gt = im.convert("RGB")
    b, s = bicubic(source), sr(source)
    assert b.size == s.size == gt.size
    pre_b = full_lpips(b, gt)
    pre_s = full_lpips(s, gt)
    pre = dict(image_id=image_id, split=source["split"], category=source["category"],
               hr_path=source["hr_path"], lr_path=source["lr_path"],
               sr_path=f"runs/main/sr/png/{image_id}x4.png", width=gt.width,
               height=gt.height, lpips_b=pre_b, lpips_s=pre_s, u_pre=pre_b-pre_s)

    jpeg_rows = []
    for obs in obs_by_id[image_id]:
        method, q = obs["method"], int(obs["quality"])
        image = b if method == "B" else s
        decoded, size = load_jpeg(image, q, ROOT / "runs/main/jpeg/observation" / method / f"{image_id}_q{q}.jpg")
        assert size == int(obs["bytes"]), (image_id, method, q)
        score = full_lpips(decoded, gt)
        jpeg_rows.append(dict(image_id=image_id, split=source["split"],
                              category=source["category"], layer="observation",
                              target_bpp="", method=method, quality=q, bytes=size,
                              bpp=float(obs["bpp"]), lpips=score, status="fixed_quality"))

    grid = grid_boxes(gt.width, gt.height)
    roi = [r for r in showcase if r["image_id"] == image_id]
    boxes = grid + [tuple(r["box"]) for r in roi]
    # Preserve the distinction between full-image LPIPS and patch LPIPS.
    patch_b = patch_lpips(b, gt, boxes) if boxes else []
    patch_s = patch_lpips(s, gt, boxes) if boxes else []
    patches = []
    rois = []
    enriched = []
    for matched in match_by_id[image_id]:
        target = float(matched["target_bpp"])
        rate_id = f"{target:.4f}"
        q_b, q_s = int(matched["q_b"]), int(matched["q_s"])
        jb, bytes_b = load_jpeg(b, q_b, ROOT / "runs/main/jpeg/target" / rate_id / "B" / f"{image_id}.jpg")
        js, bytes_s = load_jpeg(s, q_s, ROOT / "runs/main/jpeg/target" / rate_id / "S" / f"{image_id}.jpg")
        assert bytes_b == int(matched["bytes_b"])
        assert bytes_s == int(matched["bytes_s"])
        post_b = full_lpips(jb, gt)
        post_s = full_lpips(js, gt)
        base = dict(image_id=image_id, split=source["split"], category=source["category"],
                    target_bpp=target, status=matched["status"],
                    q_b=q_b, q_s=q_s, bpp_b=float(matched["bpp_b"]),
                    bpp_s=float(matched["bpp_s"]), lpips_b=post_b, lpips_s=post_s,
                    u_pre=pre_b-pre_s, d_comp=post_s-pre_s,
                    u_post=post_b-post_s if matched["status"] == "matched" else "")
        enriched.append({**matched, **base})
        for method, q, size, bpp, score in (("B", q_b, bytes_b, matched["bpp_b"], post_b),
                                             ("S", q_s, bytes_s, matched["bpp_s"], post_s)):
            jpeg_rows.append(dict(image_id=image_id, split=source["split"],
                                  category=source["category"], layer="target",
                                  target_bpp=target, method=method, quality=q,
                                  bytes=size, bpp=bpp, lpips=score,
                                  status=matched["status"]))
        if matched["status"] != "matched":
            continue
        post_patch_b = patch_lpips(jb, gt, boxes) if boxes else []
        post_patch_s = patch_lpips(js, gt, boxes) if boxes else []
        for j, box in enumerate(boxes):
            entry = dict(image_id=image_id, split=source["split"],
                         category=source["category"] if j < len(grid) else roi[j-len(grid)]["category"],
                         roi_id=f"grid_{j:03d}" if j < len(grid) else roi[j-len(grid)]["roi_id"],
                         roi_type="grid" if j < len(grid) else "showcase",
                         x0=box[0], y0=box[1], x1=box[2], y1=box[3],
                         target_bpp=target, q_b=q_b, q_s=q_s,
                         bpp_b=matched["bpp_b"], bpp_s=matched["bpp_s"],
                         lpips_b_pre=patch_b[j], lpips_s_pre=patch_s[j],
                         lpips_b_post=post_patch_b[j], lpips_s_post=post_patch_s[j],
                         u_pre=patch_b[j]-patch_s[j],
                         d_comp=post_patch_s[j]-patch_s[j],
                         u_post=post_patch_b[j]-post_patch_s[j])
            (patches if j < len(grid) else rois).append(entry)
    return pre, jpeg_rows, enriched, patches, rois


def collect(parts, stem, dest):
    data = []
    for source in rows():
        path = parts / f"{source['image_id']}_{stem}.csv"
        if not path.exists():
            raise RuntimeError(f"missing per-image result {path}")
        data.extend(read_csv(path))
    if data:
        write_csv(dest, data, list(data[0]))
    return len(data)


def main():
    obs = read_csv(ROOT / "runs/main/jpeg_observation.csv")
    matched = read_csv(ROOT / "runs/main/matched_pairs.csv")
    obs_by_id = {}
    match_by_id = {}
    for row in obs:
        obs_by_id.setdefault(row["image_id"], []).append(row)
    for row in matched:
        match_by_id.setdefault(row["image_id"], []).append(row)
    showcase = json.loads((ROOT / "configs/rois.json").read_text())["showcase"]
    parts = ROOT / "runs/main/metric_parts"
    parts.mkdir(parents=True, exist_ok=True)
    metric()
    for index, source in enumerate(rows(), 1):
        image_id = source["image_id"]
        if (parts / f"{image_id}_pre.csv").exists() and all(
            (parts / f"{image_id}_{stem}.csv").exists()
            for stem in ("jpeg", "matched", "patch", "roi")):
            print(f"{index}/40 {image_id}: cached", flush=True)
            continue
        pre, jpeg, enriched, patches, rois = process_one(source, obs_by_id, match_by_id, showcase)
        for stem, data in (("pre", [pre]), ("jpeg", jpeg), ("matched", enriched),
                           ("patch", patches), ("roi", rois)):
            # An empty ROI result is possible when all target rates are unmatched.
            path = parts / f"{image_id}_{stem}.csv"
            if data:
                write_csv(path, data, list(data[0]))
            else:
                path.write_text("\n")
        print(f"{index}/40 {image_id}: full and {len(patches)} grid patch rows", flush=True)
    for stem, output in (("pre", "pre_metrics.csv"),
                         ("jpeg", "jpeg_metrics.csv"),
                         ("matched", "matched_pairs_metrics.csv"),
                         ("patch", "patch_metrics.csv"),
                         ("roi", "roi_metrics.csv")):
        print(stem, collect(parts, stem, ROOT / "runs/main" / output), flush=True)


if __name__ == "__main__":
    main()
