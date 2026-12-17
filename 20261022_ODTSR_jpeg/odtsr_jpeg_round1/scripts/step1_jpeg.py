#!/usr/bin/env python3
"""Step1: measure JPEG rates, then freeze and match three pilot-derived targets."""
import argparse
import csv
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, features

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/manifest.csv"
SCAN = ROOT / "runs/main/jpeg_scan.csv"
MATCH = ROOT / "runs/main/matched_pairs.csv"
OBS = ROOT / "runs/main/jpeg_observation.csv"
TARGETS = ROOT / "configs/jpeg_targets.json"
OBS_Q = (10, 20, 30, 50, 70)


def rows():
    with MANIFEST.open(newline="") as f:
        return list(csv.DictReader(f))


def image_paths(row):
    return {
        "S": ROOT / "runs/main/sr/png" / f"{row['image_id']}x4.png",
        "B": ROOT / row["lr_path"],
    }


def bicubic(row):
    with Image.open(ROOT / row["lr_path"]) as im:
        return im.convert("RGB").resize(
            (int(row["width"]), int(row["height"])), Image.Resampling.BICUBIC
        )


def sr(row):
    with Image.open(image_paths(row)["S"]) as im:
        return im.convert("RGB")


def jpeg_bytes(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality, subsampling=0,
               optimize=False, progressive=False)
    return buffer.getvalue()


def scan_one(row):
    pixels = int(row["width"]) * int(row["height"])
    result = []
    for method, image in (("B", bicubic(row)), ("S", sr(row))):
        assert image.size == (int(row["width"]), int(row["height"]))
        for q in range(1, 101):
            size = len(jpeg_bytes(image, q))
            result.append(dict(image_id=row["image_id"], split=row["split"],
                               category=row["category"], method=method,
                               quality=q, bytes=size, bpp=8 * size / pixels))
    return result


def write_csv(path, data, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def scan():
    parts = ROOT / "runs/main/jpeg_scan_parts"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in rows():
        path = parts / f"{row['image_id']}.csv"
        if not path.exists():
            jobs.append(row)
    print(f"JPEG scan: {len(jobs)} images to process", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        future_map = {pool.submit(scan_one, r): r for r in jobs}
        for fut in as_completed(future_map):
            row = future_map[fut]
            data = fut.result()
            write_csv(parts / f"{row['image_id']}.csv", data,
                      list(data[0]))
            print(f"scanned {row['image_id']} ({len(data)} encodes)", flush=True)
    all_data = []
    for row in rows():
        with (parts / f"{row['image_id']}.csv").open(newline="") as f:
            all_data.extend(csv.DictReader(f))
    write_csv(SCAN, all_data, list(all_data[0]))
    print(f"scan complete: {len(all_data)} records", flush=True)


def matching_rows(all_data, target):
    by_key = {}
    for row in all_data:
        by_key.setdefault((row["image_id"], row["method"]), []).append(row)
    output = []
    for source in rows():
        best = {}
        for method in ("B", "S"):
            rr = min(by_key[(source["image_id"], method)],
                     key=lambda r: (abs(float(r["bpp"]) - target), int(r["quality"])))
            best[method] = rr
        b, s = best["B"], best["S"]
        bpp_b, bpp_s = float(b["bpp"]), float(s["bpp"])
        err_b, err_s = abs(bpp_b - target) / target, abs(bpp_s - target) / target
        gap = abs(bpp_b - bpp_s) / target
        matched = err_b <= .02 and err_s <= .02 and gap <= .02
        output.append(dict(image_id=source["image_id"], split=source["split"],
                           category=source["category"], target_bpp=target,
                           q_b=b["quality"], q_s=s["quality"],
                           bytes_b=b["bytes"], bytes_s=s["bytes"],
                           bpp_b=bpp_b, bpp_s=bpp_s, error_b=err_b,
                           error_s=err_s, pair_gap=gap,
                           status="matched" if matched else "unmatched",
                           reason="" if matched else "+".join(
                               x for x, fail in (("B_target_error", err_b > .02),
                                                 ("S_target_error", err_s > .02),
                                                 ("pair_gap", gap > .02)) if fail)))
    return output


def freeze_targets(all_data):
    pilot = [r for r in rows() if r["pilot"] == "yes"]
    assert len(pilot) == 5
    vals = {}
    for row in all_data:
        vals.setdefault((row["image_id"], row["method"]), []).append(float(row["bpp"]))
    low = max(min(vals[(p["image_id"], m)]) for p in pilot for m in ("B", "S"))
    high = min(max(vals[(p["image_id"], m)]) for p in pilot for m in ("B", "S"))
    if low >= high:
        raise RuntimeError(f"No common pilot bitrate interval: {low} >= {high}")
    # Pilot-only feasibility criterion. Spread points across the shared log-rate interval.
    candidates = [low * (high / low) ** (i / 400) for i in range(401)]
    ranked = []
    for target in candidates:
        matches = matching_rows(all_data, target)
        n = sum(r["status"] == "matched" and r["image_id"] in
                {p["image_id"] for p in pilot} for r in matches)
        ranked.append((target, n))
    targets = []
    for fraction in (.16, .48, .80):
        desired = low * (high / low) ** fraction
        subset = [(target, n) for target, n in ranked
                  if abs(math.log(target / desired)) <= math.log(high / low) * .11]
        best = min(subset, key=lambda pair: (-pair[1], abs(math.log(pair[0] / desired))))
        targets.append(round(best[0], 4))
    if len(set(targets)) != 3:
        raise RuntimeError(f"Target selection collapsed: {targets}")
    data = dict(targets_bpp=targets, pilot_ids=[p["image_id"] for p in pilot],
                common_pilot_interval=[low, high],
                pilot_match_counts=[sum(r["status"] == "matched" and
                                        r["image_id"] in {p["image_id"] for p in pilot}
                                        for r in matching_rows(all_data, t)) for t in targets],
                criterion="Pilot common reachable interval; maximize 2%-matched pilot coverage near log-rate fractions 0.16/0.48/0.80. LPIPS not used.",
                pillow=Image.__version__, libjpeg=features.version("jpg"))
    TARGETS.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print("frozen targets", data, flush=True)
    return targets


def match():
    with SCAN.open(newline="") as f:
        all_data = list(csv.DictReader(f))
    assert len(all_data) == 40 * 2 * 100
    targets = json.loads(TARGETS.read_text())["targets_bpp"] if TARGETS.exists() else freeze_targets(all_data)
    matched = []
    for target in targets:
        matched.extend(matching_rows(all_data, target))
    write_csv(MATCH, matched, list(matched[0]))
    observation = [r for r in all_data if int(r["quality"]) in OBS_Q]
    write_csv(OBS, observation, list(observation[0]))
    for target in targets:
        rr = [r for r in matched if r["target_bpp"] == target]
        print(f"target {target:.4f} bpp: {sum(r['status']=='matched' for r in rr)}/40 matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("scan", "match", "all"))
    args = parser.parse_args()
    if args.stage in ("scan", "all"):
        scan()
    if args.stage in ("match", "all"):
        match()
