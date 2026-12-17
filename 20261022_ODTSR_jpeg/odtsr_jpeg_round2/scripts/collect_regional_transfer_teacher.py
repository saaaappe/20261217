"""Search mean-preserving regional teacher targets using whole-image real JPEG."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
from pathlib import Path

import numpy as np
from PIL import Image, features
from scipy.ndimage import gaussian_filter1d
import torch

from common import ROOT, alpha_map, assets, blend, manifest, now, save_json, sha
from collect_regional_stability_step2 import ExactRates, FIXED, LAMBDAS, OUT as PRIOR, RATES
import diagnose_teacher as jpeg
from train_regional_stability_step2 import paired_ci, write_csv

OUT = ROOT / "runs/区域控制器稳定性-第三步"
SEED = 20261130
PILOT_COUNT = 64
STEPS = (0.15, 0.075)
PAIRS_PER_PASS = 8
MIN_GAIN = 1e-5
AUDIT_MARGIN = 5e-5
METRIC = None


def read(path):
    return json.loads(path.read_text())


def previous(ident):
    return read(PRIOR / "sources" / f"{ident}.json")


def freeze(folder):
    old = read(PRIOR / "label_protocol.json")
    splits = {split: [r["id"] for r in manifest() if r["split"] == split] for split in ("train", "dev")}
    if splits != old["splits"] or tuple(old["budgets"]) != RATES:
        raise ValueError("Source split or JPEG budgets changed")
    if (Image.__version__, features.version("jpg")) != (old["jpeg"]["pillow"], old["jpeg"]["libjpeg"]):
        raise ValueError("Pillow/libjpeg differs from the original regional sweep")
    rng = np.random.default_rng(SEED)
    pilot = rng.choice(sorted(splits["train"]), size=PILOT_COUNT, replace=False).tolist()
    spec = dict(seed=SEED, splits=splits, pilot_ids=pilot, rates=list(RATES),
                pairs_per_pass=PAIRS_PER_PASS, step_sizes=list(STEPS), min_gain=MIN_GAIN,
                audit_margin=AUDIT_MARGIN, jpeg=old["jpeg"],
                search="Seeded pairs, both directions from incumbent. Real JPEG shortlist on each proposal, "
                       "all promising proposals audited at integer Q=1..100 before acceptance.",
                protected_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                    (Path(__file__).resolve(), PRIOR / "label_protocol.json", PRIOR / "training_protocol.json",
                     ROOT / "configs/manifest.json", ROOT / "scripts/common.py",
                     ROOT / "scripts/collect_regional_stability_step2.py",
                     ROOT / "scripts/diagnose_teacher.py")})
    dest = folder / "teacher_protocol.json"
    if dest.exists() and read(dest) != spec:
        raise ValueError("Teacher protocol differs from the existing experiment")
    if not dest.exists():
        save_json(dest, spec)
    return spec


def pixel_weights(width, height):
    """Integrate each, potentially partial, cell after the separable smoothing."""
    def axis(length):
        grid = np.arange(length) // 256
        one_hot = grid == np.arange(grid[-1] + 1)[:, None]
        return gaussian_filter1d(one_hot.astype(np.float64), 16, axis=-1,
                                 mode="nearest", truncate=3).mean(axis=1)
    return np.outer(axis(height), axis(width))


def controlled_pairs(size, rng):
    """Cover different cells first, using a new pairing in each sweep."""
    for _ in STEPS:
        if size < 2:
            yield []
            continue
        order = rng.permutation(size)
        if size % 2:
            order = np.append(order, order[0])
        yield [tuple(pair) for pair in order.reshape(-1, 2)[:PAIRS_PER_PASS]]


def transfer(grid, weights, a, b, step):
    flat = grid.ravel()
    area = weights.ravel()
    area_min = min(area[a], area[b])
    da, db = step * area_min / area[[a, b]]
    # Use a common feasible step for both directions.
    fraction = min(1., flat[a] / da, (1 - flat[a]) / da,
                   flat[b] / db, (1 - flat[b]) / db)
    if fraction < 1e-6:
        return ()
    first = flat.copy()
    second = flat.copy()
    first[[a, b]] -= fraction * np.array([da, -db])
    second[[a, b]] += fraction * np.array([da, -db])
    return first.reshape(grid.shape), second.reshape(grid.shape)


def init_worker(threads):
    global METRIC
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    METRIC = jpeg.METRIC = jpeg.CachedLPIPS()


def search(base, sr, mean, rate, uniform, weights, rng, audit_uniform):
    width, height = base.size
    grid = np.full(weights.shape, mean, np.float64)
    best = uniform
    if audit_uniform:
        replay = ExactRates(blend(base, sr, mean)).result(rate)
        if replay is None or replay["bpp"] != uniform["bpp"] or abs(
                replay["interp_lpips"] - uniform["interp_lpips"]) > 2e-6:
            raise ValueError("Uniform alpha JPEG replay failed")
    trace = []
    for step, pairs in zip(STEPS, controlled_pairs(grid.size, rng)):
        for a, b in pairs:
            moves = []
            for direction, candidate in zip(("a_to_b", "b_to_a"), transfer(grid, weights, a, b, step)):
                full = alpha_map(candidate.astype(np.float32), width, height)
                drift = float(full.mean(dtype=np.float64)) - mean
                if not (-2e-7 <= float(full.min()) <= float(full.max()) <= 1.0000002 and abs(drift) <= 5e-7):
                    raise ValueError(f"Invalid regional transfer: alpha drift {drift}")
                curve = ExactRates(blend(base, sr, full))
                curve.shortlist(rate, best["bracket"])
                quick = curve.result(rate, exhaustive=False)
                exact = None
                if quick and quick["interp_lpips"] <= best["interp_lpips"] + AUDIT_MARGIN:
                    exact = curve.result(rate)
                moves.append((direction, candidate, quick, exact, drift))
            good = [m for m in moves if m[3] and m[3]["interp_lpips"] < best["interp_lpips"] - MIN_GAIN]
            winner = min(good, key=lambda m: m[3]["interp_lpips"]) if good else None
            trace.append(dict(cells=[int(a), int(b)], step=step,
                              incumbent_lpips=best["interp_lpips"],
                              accepted=winner[0] if winner else None,
                              proposals=[dict(direction=d, shortlist=q, exact=e, mean_drift=drift)
                                         for d, _, q, e, drift in moves]))
            if winner:
                grid, best = winner[1], winner[3]
    if np.any(grid != mean):
        endpoint = ExactRates(blend(base, sr, alpha_map(grid.astype(np.float32), width, height))).result(rate)
        if endpoint is None or endpoint["bpp"] != best["bpp"] or endpoint["interp_lpips"] != best["interp_lpips"]:
            raise ValueError("Final teacher differs from accepted JPEG endpoint")
    else:
        endpoint = uniform
    return grid, endpoint, trace


def label_path(folder, ident, rate):
    return folder / "teacher" / ident / f"{rate:g}.json"


def label_source(row, indices, folder, old_sha, audit_uniform):
    ident = row["id"]
    old_path = PRIOR / "sources" / f"{ident}.json"
    if sha(old_path) != old_sha:
        raise ValueError(f"Prior comparison changed for {ident}")
    old = previous(ident)
    if old["split"] != "train" or row["split"] != "train":
        raise ValueError("Teacher accepts training IDs only")
    for kind in ("lr", "hr", "sr"):
        if sha(ROOT / row[kind]) != old["asset_sha256"][kind]:
            raise ValueError(f"Frozen {kind} changed for {ident}")
    _, gt, base, sr = assets(row)
    METRIC.set_gt(gt)
    weights = pixel_weights(*gt.size)
    for ri in indices:
        rate = RATES[ri]
        old_rate = old["rates"][ri]
        prior_candidates = old_rate["candidates"]
        uniform = prior_candidates[0]
        fixed = prior_candidates[LAMBDAS.index(FIXED[ri])]
        if uniform["interp_lpips"] is None or not uniform["exhaustive"]:
            raise ValueError(f"{ident} has no exact uniform reference at {rate}")
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(ident), ri]))
        mean = old_rate["alpha_mean"]
        grid, teacher, trace = search(base, sr, mean, rate, uniform, weights, rng, audit_uniform)
        save_json(label_path(folder, ident, rate), dict(source_id=ident, target_bpp=rate,
                  alpha_mean=mean, teacher_grid=grid.tolist(), pixel_weights=weights.tolist(),
                  uniform=uniform, fixed=fixed, teacher=teacher, trace=trace,
                  accepted=sum(t["accepted"] is not None for t in trace)))
    return ident, len(indices)


def report(folder, ids, indices, stage):
    rows = []
    for ri in indices:
        for ident in ids:
            r = read(label_path(folder, ident, RATES[ri]))
            lpips = r["teacher"]["interp_lpips"]
            rows.append(dict(source_id=ident, target_bpp=r["target_bpp"],
                             uniform_lpips=r["uniform"]["interp_lpips"], teacher_lpips=lpips,
                             fixed_lpips=r["fixed"]["interp_lpips"],
                             gain=r["uniform"]["interp_lpips"] - lpips,
                             gain_vs_fixed=r["fixed"]["interp_lpips"] - lpips,
                             teacher_actual_bpp=r["teacher"]["bpp"], accepted=r["accepted"]))
    write_csv(folder / f"{stage}_per_source.csv", rows)
    summary = []
    for ri in indices:
        group = [row for row in rows if row["target_bpp"] == RATES[ri]]
        gains = np.array([row["gain"] for row in group])
        fixed = np.array([row["gain_vs_fixed"] for row in group])
        top = np.sort(gains)[-3:].sum()
        draws = np.random.default_rng(SEED + ri).integers(len(group), size=(10000, len(group)))
        lo, hi = paired_ci(gains, draws)
        flo, fhi = paired_ci(fixed, draws)
        summary.append(dict(target_bpp=RATES[ri], n=len(group), teacher_lpips=float(np.mean(
                             [r["teacher_lpips"] for r in group])), mean_gain=float(gains.mean()),
                             median_gain=float(np.median(gains)), ci95_low=lo, ci95_high=hi,
                             wins=int((gains > MIN_GAIN).sum()), top_three_share=float(top / gains.sum()) if gains.sum() else 0.,
                             mean_gain_vs_fixed=float(fixed.mean()), ci95_vs_fixed_low=flo,
                             ci95_vs_fixed_high=fhi, mean_accepted=float(np.mean([r["accepted"] for r in group]))))
    write_csv(folder / f"{stage}_summary.csv", summary)
    print(f"{stage} summary {json.dumps(summary)}", flush=True)


def collect(folder, stage, workers, threads):
    if workers < 1 or threads < 1:
        raise ValueError("Workers and torch threads must be positive")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "teacher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = freeze(folder)
        fingerprint = read(PRIOR / "training_protocol.json")["labels_sha256"]
        rows = {row["id"]: row for row in manifest() if row["split"] == "train"}
        ids = spec["pilot_ids"][:1] if stage == "smoke" else spec["pilot_ids"] if stage == "pilot" else sorted(rows)
        indices = (0,) if stage == "pilot" else tuple(range(len(RATES)))
        waiting = [(rows[i], [ri for ri in indices if not label_path(folder, i, RATES[ri]).is_file()])
                   for i in ids]
        waiting = [(row, missing) for row, missing in waiting if missing]
        total = len(ids) * len(indices)
        done = total - sum(len(missing) for _, missing in waiting)
        status = folder / f"{stage}_status.json"

        def update(phase, **extra):
            save_json(status, dict(time=now(), stage=phase, complete=done, total=total, **extra))

        try:
            update("running")
            if waiting:
                with ProcessPoolExecutor(max_workers=min(workers, len(waiting)),
                                         mp_context=multiprocessing.get_context("spawn"),
                                         initializer=init_worker, initargs=(threads,)) as pool:
                    tasks = [pool.submit(label_source, row, missing, folder, fingerprint[row["id"]],
                                         stage == "smoke") for row, missing in waiting]
                    for task in as_completed(tasks):
                        ident, count = task.result()
                        done += count
                        update("running", latest=ident)
                        print(f"{stage} {done}/{total} {ident}", flush=True)
            report(folder, ids, indices, stage)
            update("complete")
        except BaseException as exc:
            update("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "full", "smoke"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    collect(OUT / "smoke" if args.stage == "smoke" else OUT, args.stage, args.workers, args.threads)
