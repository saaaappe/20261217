"""Screen rate-matched ODTSR cases and find sharp, well-reconstructed crops."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import replay_psnr as replay
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, uniform_filter

OLD = {"0152", "0496", "0517", "0465", "0655", "0693"}
WIDTH, HEIGHT = 240, 176


def proposals(project, dest):
    global metric, folder
    replay.init(project, ["odtsr"])
    from diagnose_teacher import CachedLPIPS
    metric = CachedLPIPS()
    folder = dest


def roi_candidates(images):
    arrays = [np.asarray(im, dtype=np.float32) for im in images]
    luma = [ar @ np.array([.299, .587, .114], np.float32) for ar in arrays]
    details = [im - gaussian_filter(im, 1.25) for im in luma]
    soft_details = [im - gaussian_filter(im, 3) for im in luma]
    edge = details[0] ** 2
    err = [np.square(d-details[0]) for d in details[1:]]
    mse = [np.mean(np.square(a-arrays[0]), axis=-1) for a in arrays[1:]]
    # Compare genuine edge structure and penalise invented fine texture.
    edge_gain = np.minimum(err[0]-err[2], err[1]-err[2])
    true_energy = uniform_filter(edge, (HEIGHT, WIDTH))
    broad_energy = uniform_filter(soft_details[0]**2, (HEIGHT, WIDTH))
    merit = (uniform_filter(edge_gain, (HEIGHT, WIDTH)) * .4 +
             (np.minimum(uniform_filter(mse[0], (HEIGHT, WIDTH)),
                         uniform_filter(mse[1], (HEIGHT, WIDTH))) -
              uniform_filter(mse[2], (HEIGHT, WIDTH))) * .08)
    # Favour high-contrast HR edges with retained fine detail in our output.
    detail_ratio = uniform_filter(details[3]**2, (HEIGHT, WIDTH)) / (true_energy+1e-6)
    # Rank on reference detail and reproduced detail in the correct locations.
    # A lower amplitude in nearby flat areas helps reject spurious texture and halos.
    agreement = uniform_filter(details[0]*details[3], (HEIGHT, WIDTH))
    corr = agreement / (true_energy*np.sqrt(np.maximum(detail_ratio,1e-6))+1e-6)
    undershoot = uniform_filter(np.square(details[3]-details[0]), (HEIGHT, WIDTH))
    accuracy = 1-np.minimum(undershoot/(true_energy+1e-6),1)
    score = (true_energy**.65 * np.maximum(corr,0)**2 * np.maximum(accuracy,.02)
             * np.log1p(np.maximum(merit,0)))
    grid = []
    for y in range(HEIGHT//2, score.shape[0]-HEIGHT//2+1, 32):
        for x in range(WIDTH//2, score.shape[1]-WIDTH//2+1, 32):
            if broad_energy[y,x] > 25 and .25 < detail_ratio[y,x] < 2 and true_energy[y,x] > 6:
                grid.append((float(score[y,x]), x, y, float(detail_ratio[y,x])))
    selected = []
    for score, x, y, detail in sorted(grid, reverse=True):
        if all(abs(x-cx) > WIDTH*.53 or abs(y-cy) > HEIGHT*.53 for _,cx,cy,_ in selected):
            selected.append((score, x, y, detail))
        if len(selected)==18:
            break
    return selected


def inspect(task):
    row, entries = task
    ident = row["id"]
    lr, gt, base, sr = replay.common.assets(row)
    results = []
    rates = [e["target_bpp"] for e in entries]
    for data, alpha in zip(entries, replay.maps(lr, base, ident, rates)):
        rate = data["target_bpp"]
        direct = replay.decode(sr, data["wo_cnn_quality"], data["wo_cnn_bpp"])
        candidate = replay.decode(replay.common.blend(base, sr, alpha), data["w_cnn_quality"], data["w_cnn_bpp"])
        panels = [gt, sr, direct, candidate]
        choices = []
        for merit, x, y, sharpness in roi_candidates(panels):
            box = (x-WIDTH//2, y-HEIGHT//2, x+WIDTH//2, y+HEIGHT//2)
            crops = [im.crop(box) for im in panels]
            metric.set_gt(crops[0])
            lp = [metric.score(im) for im in crops[1:]]
            ref = np.asarray(crops[0], dtype=np.int16)
            ps = [replay.psnr(ref, im) for im in crops[1:]]
            local_gain = min(lp[:2])-lp[2]
            if local_gain > .005 and ps[2] > max(ps[:2]):
                choices.append((float(local_gain), merit, box, lp, ps, crops, sharpness))
        for gain, merit, box, lp, ps, crops, sharpness in sorted(
                choices, key=lambda c: c[0]**.35*c[1], reverse=True)[:6]:
            name = f"{ident}_{rate}_{box[0]}_{box[1]}"
            strip = Image.new("RGB", (4*WIDTH, HEIGHT+22), "white")
            draw = ImageDraw.Draw(strip)
            draw.text((4, 3), name, fill="black")
            draw.text((245,3), "Crop LPIPS  " + " / ".join(f"{v:.3f}" for v in lp), fill="black")
            draw.text((630,3), "PSNR  " + " / ".join(f"{v:.2f}" for v in ps), fill="black")
            for column, crop in enumerate(crops):
                strip.paste(crop, (column*WIDTH,22))
            strip.save(folder / f"{name}.png")
            results.append(dict(name=name, box=box, rate=rate, ident=ident, crop_lpips=lp, crop_psnr=ps,
                                merit=merit, sharpness=sharpness, indexed=data))
    return results


if __name__ == "__main__":
    project, dest = (Path(p).resolve() for p in sys.argv[1:3])
    dest.mkdir(exist_ok=True)
    archive = replay.archive_odtsr(project)
    rows = json.loads((project/"configs/manifest.json").read_text())
    tasks = []
    for row in rows:
        ident = row["id"]
        if row["split"] != "dev" or ident in OLD:
            continue
        options = []
        for d in archive[ident]:
            r = d["target_bpp"]
            raw, direct, ours = [d[k] for k in ("lpips_sr","wo_cnn_lpips","w_cnn_lpips")]
            if not (.4541 <= r <= 1.1334 and raw-ours > .0015 and direct-ours > .007):
                continue
            if max(abs(d["w_cnn_bpp"]-r),abs(d["wo_cnn_bpp"]-r),
                   abs(d["w_cnn_bpp"]-d["wo_cnn_bpp"])) > .02*r:
                continue
            options.append(d)
        if options:
            options.sort(key=lambda d: min(d["lpips_sr"],d["wo_cnn_lpips"])-d["w_cnn_lpips"],reverse=True)
            tasks.append((row, options[:3]))
    print(len(tasks), "candidate sources", flush=True)
    output = []
    with ProcessPoolExecutor(max_workers=14, initializer=proposals, initargs=(project,dest)) as pool:
        for index, result in enumerate(pool.map(inspect,tasks), 1):
            output.extend(result)
            (dest/"candidates.json").write_text(json.dumps(output,indent=2))
            if index % 5 == 0:
                print(index, len(output), flush=True)
    (dest/"candidates.json").write_text(json.dumps(output,indent=2))
    print(len(output), "candidate crops", flush=True)
