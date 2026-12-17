#!/usr/bin/env python3
"""Step3a: frozen, GT-assisted output-control feasibility experiment.

Uses only the existing 40 sources. This is neither a learned controller nor an
independent test. Every accepted regional proposal is checked with a full Q scan.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, features
from scipy.ndimage import gaussian_filter

from step1_jpeg import ROOT, bicubic, jpeg_bytes, rows, sr, write_csv

OUT = ROOT / 'runs/step3_space'
CONFIG = ROOT / 'configs/step3_space_protocol.json'
ALPHAS = [0., .25, .5, .75, 1.]
RATES = [.4541, 1.1334]


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def freeze():
    if CONFIG.exists():
        return check_frozen()
    sources = rows()
    oracle_ids = []
    for category in sorted({r['category'] for r in sources}):
        group = [r for r in sources if r['category'] == category and r['split'] == 'explore']
        oracle_ids += [next(r['image_id'] for r in group if r['pilot'] == 'yes'),
                       min(r['image_id'] for r in group if r['pilot'] != 'yes')]
    reserved = json.loads((ROOT / 'configs/step2_round2_protocol.json').read_text())['independent_images_reserved_not_used']
    assert len(oracle_ids) == len(set(oracle_ids)) == 10
    assert set(reserved).isdisjoint(r['image_id'] for r in sources)
    paths = [Path(__file__), ROOT / 'configs/manifest.csv', ROOT / 'configs/protocol.yaml',
             ROOT / 'configs/jpeg_targets.json', ROOT / 'runs/main/jpeg_scan.csv',
             ROOT / 'runs/main/jpeg_metrics.csv', ROOT / 'runs/main/pre_metrics.csv']
    paths += sorted((ROOT / 'scripts').glob('step[12]*.py'))
    paths += sorted((ROOT / 'reports').glob('Step[12]*.md'))
    for r in sources:
        paths += [ROOT / r['lr_path'], ROOT / r['hr_path'],
                  ROOT / 'runs/main/sr/png' / (r['image_id'] + 'x4.png')]
    protocol = {
        'created_cst': now(), 'scope': 'Step3a output-control opportunity only; GT-assisted exploratory diagnostics',
        'source_ids': [r['image_id'] for r in sources], 'reserved_not_accessed': reserved,
        'oracle_ids': oracle_ids,
        'oracle_selection': 'Five original content pilots plus lexicographically smallest non-pilot exploration ID per category; never filter by present scores or match success',
        'alphas': ALPHAS, 'targets_bpp': RATES, 'primary_target_bpp': RATES[0],
        'blend': 'uint8(round_to_even(B + alpha * (S-B))); full-image RGB, existing wavelet-corrected S',
        'grid_hr': 256, 'include_partial_border_cells': True, 'alpha_gaussian_sigma_hr': 16.,
        'alpha_gaussian_mode': 'nearest', 'alpha_gaussian_truncate': 3.,
        'oracle_actions': [0., .5, 1.], 'oracle_sweeps': 1, 'oracle_order_seed': 20261027,
        'oracle_init': 'Per-image best strict-feasible scalar among all five, GT LPIPS minimum; tie smaller alpha',
        'oracle_search': 'One seeded cell-order coordinate sweep. For each cell compare all action levels with current image. Whole-image JPEG + whole-image GT LPIPS. Strict improvement >1e-5; include incumbent. Local result is a feasible search reference, not a global optimum.',
        'oracle_rate_search': 'Proposal Q shortlist: current/initial Q +/-2 plus bisection queries and adjacent Q. Provisional improvements require exhaustive Q=1..100 scan and rescoring before acceptance. Unaccepted proposals can be missed by this heuristic; accepted/final images always use exact nearest Q.',
        'rate_match': 'Nearest integer Q to target by actual total JPEG bytes, tie smaller Q. Both candidate and B anchor error <=2%; candidate-B gap <=2%. Local search additionally requires gap to its fixed initial scalar <=2%. No LPIPS-based Q selection.',
        'jpeg': {'subsampling': 0, 'optimize': False, 'progressive': False,
                 'pillow': Image.__version__, 'libjpeg': features.version('jpg')},
        'metric': 'Full-image LPIPS Alex v0.1, RGB [-1,1], eval float32, no patch averaging',
        'supplement': 'Linear LPIPS interpolation in actual bpp between closest bracketing integer Q encodes; no extrapolation. Report separately; not a measured JPEG at target. Full endpoint scans provide brackets.',
        'uniform_summary': 'Compare all five on common strict-feasible sources with max-min bpp <=2% target. Choose one fixed alpha per budget on original 25 exploration sources in this common subset; report reused 15 separately. Per-image GT scalar selection is diagnostic, not deployable.',
        'statistics': 'Equal source weights; 3000 paired source bootstrap draws, seed 20261027. Descriptive conditional intervals on reused data and GT-optimized outputs, not generalization claims.',
        'visual_selection': 'Every available oracle source at both budgets; low-rate native-pixel center 512x512 ROI fixed geometrically, plus full-image overview and control map; no result-based selection.',
        'gpu_physical': 1, 'no_new_sr_or_training': True,
        'protected_sha256': {str(p.relative_to(ROOT)): sha(p) for p in dict.fromkeys(paths)},
    }
    save_json(CONFIG, protocol)
    save_json(OUT / 'launch_gpu.json', {'time_cst': now(), 'query': subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu', '--format=csv'], text=True)})
    print('FROZEN', CONFIG, 'oracle IDs', oracle_ids, flush=True)
    return protocol


def check_frozen(full=False):
    p = json.loads(CONFIG.read_text())
    assert sha(Path(__file__)) == p['protected_sha256'][str(Path(__file__).relative_to(ROOT))]
    if full:
        for relative, expected in p['protected_sha256'].items():
            assert sha(ROOT / relative) == expected, relative
    return p


def blend(b, s, alpha):
    if np.ndim(alpha):
        alpha = np.asarray(alpha, np.float32)[..., None]
    return Image.fromarray(np.rint(np.clip(b + alpha * (s - b), 0, 255)).astype(np.uint8))


def alpha_map(grid, width, height):
    raw = np.repeat(np.repeat(grid.astype(np.float32), 256, axis=0), 256, axis=1)[:height, :width]
    return gaussian_filter(raw, sigma=16., mode='nearest', truncate=3.)


class Evaluator:
    def __init__(self, gt):
        from step1_metrics import metric, as_tensor
        import torch
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '1', 'Run on authorized physical GPU 1 only'
        assert torch.cuda.is_available(), 'No CPU fallback for this run'
        self.torch = torch
        self.as_tensor = as_tensor
        self.model = metric()
        self.gt = as_tensor(gt).unsqueeze(0).to('cuda:0')

    def score(self, image):
        with self.torch.inference_mode():
            a = self.as_tensor(image).unsqueeze(0).to('cuda:0')
            v = float(self.model(a, self.gt).item())
        assert math.isfinite(v)
        return v


class Encodes:
    def __init__(self, image, evaluator):
        self.image = image
        self.ev = evaluator
        self.payloads = {}
        self.scores = {}
        self.pixels = image.width * image.height

    def payload(self, q):
        q = int(q)
        if q not in self.payloads:
            self.payloads[q] = jpeg_bytes(self.image, q)
        return self.payloads[q]

    def rate(self, q):
        return 8 * len(self.payload(q)) / self.pixels

    def score(self, q):
        q = int(q)
        if q not in self.scores:
            with Image.open(io.BytesIO(self.payload(q))) as im:
                self.scores[q] = self.ev.score(im.convert('RGB'))
        return self.scores[q]

    def scan(self):
        return [dict(quality=q, bytes=len(self.payload(q)), bpp=self.rate(q)) for q in range(1, 101)]

    def nearest(self, target, qualities):
        return min(qualities, key=lambda q: (abs(self.rate(q) - target), q))

    def quick_nearest(self, target, current_q, initial_q):
        qs = {min(100, max(1, q + delta)) for q in (current_q, initial_q) for delta in range(-2, 3)}
        lo, hi = 1, 100
        while lo <= hi:
            mid = (lo + hi) // 2
            qs.add(mid)
            if self.rate(mid) < target:
                lo = mid + 1
            else:
                hi = mid - 1
        qs.update(min(100, max(1, q)) for q in (lo-1, lo, lo+1, hi-1, hi, hi+1))
        return self.nearest(target, qs)

    def interpolation(self, target):
        # Exhaustive rates first; choose nearest rate brackets, without a quality monotonicity assumption.
        scan = self.scan()
        below = [r for r in scan if r['bpp'] <= target]
        above = [r for r in scan if r['bpp'] >= target]
        if not below or not above:
            return dict(interp_lpips=None, interp_q_lo=None, interp_q_hi=None)
        a = min(below, key=lambda r: (target-r['bpp'], r['quality']))
        b = min(above, key=lambda r: (r['bpp']-target, r['quality']))
        da, db = self.score(a['quality']), self.score(b['quality'])
        w = (target-a['bpp'])/(b['bpp']-a['bpp']) if b['bpp'] != a['bpp'] else 0.
        return dict(interp_lpips=(1-w)*da+w*db, interp_q_lo=a['quality'], interp_q_hi=b['quality'],
                    interp_bpp_lo=a['bpp'], interp_bpp_hi=b['bpp'])


def status(bpp, target, anchor_bpp, initial_bpp=None):
    reasons = []
    if abs(bpp-target)/target > .02:
        reasons.append('candidate_target_error')
    if abs(anchor_bpp-target)/target > .02:
        reasons.append('B_target_error')
    if abs(bpp-anchor_bpp)/target > .02:
        reasons.append('B_pair_gap')
    if initial_bpp is not None and abs(bpp-initial_bpp)/target > .02:
        reasons.append('initial_pair_gap')
    return '+'.join(reasons)


def source_arrays(source):
    b, s = bicubic(source), sr(source)
    with Image.open(ROOT / source['hr_path']) as im:
        gt = im.convert('RGB')
    assert b.size == s.size == gt.size
    return np.asarray(b, np.float32), np.asarray(s, np.float32), gt


def tests():
    check_frozen(full=True)
    rng = np.random.default_rng(20261027)
    b = rng.integers(0, 256, (517, 779, 3), dtype=np.uint8).astype(np.float32)
    s = rng.integers(0, 256, b.shape, dtype=np.uint8).astype(np.float32)
    assert np.array_equal(np.asarray(blend(b, s, 0)), b)
    assert np.array_equal(np.asarray(blend(b, s, 1)), s)
    for a in ALPHAS:
        grid = np.full((3, 4), a, np.float32)
        m = alpha_map(grid, 779, 517)
        assert m.shape == (517, 779) and np.max(np.abs(m-a)) < 1e-6
        assert np.array_equal(np.asarray(blend(b, s, a)), np.asarray(blend(b, s, m)))
    grid = np.zeros((3, 4), np.float32); grid[-1, -1] = 1.
    m = alpha_map(grid, 779, 517)
    assert 0 <= m.min() <= m.max() <= 1 and m[-1, -1] > .1
    source = rows()[0]
    b, s, gt = source_arrays(source)
    ev = Evaluator(gt)
    old_pre = next(r for r in read_csv(ROOT/'runs/main/pre_metrics.csv') if r['image_id'] == source['image_id'])
    errors = {}
    t0 = time.perf_counter()
    for a, method in [(0, 'b'), (1, 's')]:
        im = blend(b, s, a)
        expected = bicubic(source) if a == 0 else sr(source)
        assert jpeg_bytes(im, 30) == jpeg_bytes(expected, 30)
        measured = ev.score(im)
        errors[method] = abs(measured-float(old_pre['lpips_'+method]))
        assert errors[method] < 2e-6, errors
    save_json(OUT/'validation_initial.json', {'time_cst': now(), 'blend_endpoints_exact': True,
              'constant_map_equals_scalar': True, 'partial_borders_covered': True,
              'endpoint_JPEG_bytes_exact': True, 'LPIPS_replay_errors': errors,
              'two_full_LPIPS_seconds': time.perf_counter()-t0, 'protected_hashes': 'passed'})
    print('TESTS PASSED', errors, flush=True)


def uniform():
    check_frozen()
    all_rows = []
    for index, source in enumerate(rows(), 1):
        image_id = source['image_id']
        dest = OUT/'uniform'/image_id
        done = dest/'result.json'
        if done.exists():
            all_rows += json.loads(done.read_text())
            print(f'UNIFORM {index}/40 {image_id} cached', flush=True)
            continue
        t0 = time.perf_counter()
        dest.mkdir(parents=True, exist_ok=True)
        b, s, gt = source_arrays(source)
        ev = Evaluator(gt)
        result, scans = [], []
        anchors = {}
        for alpha in ALPHAS:
            im = blend(b, s, alpha)
            enc = Encodes(im, ev)
            scan = enc.scan()
            scans += [dict(image_id=image_id, alpha=alpha, **r) for r in scan]
            pre = ev.score(im)
            for target in RATES:
                q = enc.nearest(target, range(1, 101))
                if alpha == 0:
                    anchors[target] = enc.rate(q)
                reason = status(enc.rate(q), target, anchors[target])
                item = dict(image_id=image_id, split=source['split'], category=source['category'],
                            alpha=alpha, target_bpp=target, quality=q, bytes=len(enc.payload(q)),
                            bpp=enc.rate(q), target_error=abs(enc.rate(q)-target)/target,
                            anchor_bpp=anchors[target], B_pair_gap=abs(enc.rate(q)-anchors[target])/target,
                            lpips=enc.score(q), lpips_pre=pre, status='matched' if not reason else 'unmatched',
                            reason=reason, **enc.interpolation(target))
                result.append(item)
                (dest/f'a{alpha:.2f}_{target:.4f}.jpg').write_bytes(enc.payload(q))
        write_csv(dest/'scan.csv', scans, list(scans[0]))
        save_json(done, result)
        all_rows += result
        print(f'UNIFORM {index}/40 {image_id} {time.perf_counter()-t0:.1f}s', flush=True)
    write_csv(OUT/'uniform_metrics.csv', all_rows, list(all_rows[0]))
    print('UNIFORM COMPLETE', len(all_rows), flush=True)


def oracle_one(source, target, uniform_rows):
    image_id = source['image_id']
    dest = OUT/'oracle'/image_id/f'{target:.4f}'
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'result.json').exists():
        return json.loads((dest/'result.json').read_text())
    options = [r for r in uniform_rows if r['image_id'] == image_id and float(r['target_bpp']) == target and r['status'] == 'matched']
    meta = dict(image_id=image_id, category=source['category'], split=source['split'], target_bpp=target)
    if not options:
        result = dict(**meta, status='unmatched', reason='no_strict_feasible_uniform_start')
        save_json(dest/'result.json', result)
        print('ORACLE SKIPPED', image_id, target, result['reason'], flush=True)
        return result
    initial = min(options, key=lambda r: (float(r['lpips']), float(r['alpha'])))
    alpha = float(initial['alpha'])
    initial_bpp, anchor = float(initial['bpp']), float(initial['anchor_bpp'])
    b, s, gt = source_arrays(source)
    ev = Evaluator(gt)
    grid = np.full((math.ceil(gt.height/256), math.ceil(gt.width/256)), alpha, np.float32)
    q, score = int(initial['quality']), float(initial['lpips'])
    assert abs(ev.score(Image.open(OUT/'uniform'/image_id/f'a{alpha:.2f}_{target:.4f}.jpg').convert('RGB'))-score) < 2e-6
    order = np.random.default_rng(20261027+int(image_id)).permutation(grid.size)
    trace, accepted = [], 0
    t0 = time.perf_counter()
    for visit, flat in enumerate(order, 1):
        gy, gx = np.unravel_index(flat, grid.shape)
        old = float(grid[gy, gx])
        best_grid, best_q, best_score, best_row = None, q, score, None
        for value in (0., .5, 1.):
            if value == old:
                continue
            candidate = grid.copy(); candidate[gy, gx] = value
            im = blend(b, s, alpha_map(candidate, gt.width, gt.height))
            enc = Encodes(im, ev)
            cq = enc.quick_nearest(target, q, int(initial['quality']))
            reason = status(enc.rate(cq), target, anchor, initial_bpp)
            trial = dict(**meta, visit=visit, grid_y=int(gy), grid_x=int(gx), old_alpha=old,
                         new_alpha=value, before_lpips=score, quick_quality=cq,
                         quick_bpp=enc.rate(cq), quick_lpips=None, full_scan=False,
                         quality=cq, bpp=enc.rate(cq), lpips=None, rejection=reason, accepted=False)
            if not reason:
                trial['quick_lpips'] = enc.score(cq)
                trial['lpips'] = trial['quick_lpips']
                if trial['quick_lpips'] < best_score-1e-5:
                    enc.scan()
                    cq = enc.nearest(target, range(1, 101))
                    reason = status(enc.rate(cq), target, anchor, initial_bpp)
                    trial.update(full_scan=True, quality=cq, bpp=enc.rate(cq), lpips=enc.score(cq), rejection=reason)
                    if not reason and trial['lpips'] < best_score-1e-5:
                        best_grid, best_q, best_score, best_row = candidate, cq, trial['lpips'], trial
            trace.append(trial)
        if best_grid is not None:
            grid, q, score = best_grid, best_q, best_score
            best_row['accepted'] = True
            accepted += 1
        if visit % 8 == 0 or visit == grid.size:
            print(f'ORACLE {image_id} {target:.4f} cell {visit}/{grid.size} accepted={accepted} LPIPS={score:.6f} gain={float(initial["lpips"])-score:+.6f} elapsed={time.perf_counter()-t0:.0f}s', flush=True)
    m = alpha_map(grid, gt.width, gt.height)
    im = blend(b, s, m)
    enc = Encodes(im, ev)
    scan = enc.scan()
    fq = enc.nearest(target, range(1, 101))
    final_score = enc.score(fq)
    assert fq == q and abs(final_score-score) < 2e-6, (fq, q, final_score, score)
    assert not status(enc.rate(fq), target, anchor, initial_bpp)
    assert final_score <= float(initial['lpips'])+2e-6
    im.save(dest/'controlled.png')
    (dest/'controlled.jpg').write_bytes(enc.payload(fq))
    np.savez_compressed(dest/'alpha.npz', grid=grid, alpha=m)
    write_csv(dest/'scan.csv', scan, list(scan[0]))
    write_csv(dest/'search_trace.csv', trace, list(trace[0]))
    result = dict(**meta, status='matched', reason='', initial_alpha=alpha, initial_quality=int(initial['quality']),
                  initial_bpp=initial_bpp, initial_lpips=float(initial['lpips']),
                  initial_interp_lpips=float(initial['interp_lpips']) if initial['interp_lpips'] not in ('', None) else None,
                  quality=fq, bytes=len(enc.payload(fq)), bpp=enc.rate(fq), lpips=final_score,
                  lpips_pre=ev.score(im), anchor_bpp=anchor, target_error=abs(enc.rate(fq)-target)/target,
                  initial_pair_gap=abs(enc.rate(fq)-initial_bpp)/target,
                  improvement=float(initial['lpips'])-final_score,
                  cells=int(grid.size), proposals=len(trace), accepted_cells=accepted,
                  exhaustive_proposals=sum(r['full_scan'] for r in trace),
                  alpha_mean=float(m.mean()), alpha_std=float(m.std()),
                  grid_distribution={str(float(v)): int((grid==v).sum()) for v in np.unique(grid)},
                  seconds=time.perf_counter()-t0, **enc.interpolation(target))
    save_json(dest/'result.json', result)
    return result


def oracle():
    p = check_frozen()
    data = read_csv(OUT/'uniform_metrics.csv')
    sources = {r['image_id']: r for r in rows()}
    results = []
    for image_id in p['oracle_ids']:
        for target in RATES:
            results.append(oracle_one(sources[image_id], target, data))
    fields = list(dict.fromkeys(k for r in results for k in r))
    write_csv(OUT/'oracle_metrics.csv', results, fields)
    check_frozen(full=True)
    save_json(OUT/'completed.json', {'time_cst': now(), 'uniform_rows': len(data), 'oracle_conditions': len(results),
                                   'oracle_matched': sum(r['status']=='matched' for r in results),
                                   'protected_hashes': 'passed', 'reserved_sources_untouched': 60})
    print('ORACLE COMPLETE', len(results), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['freeze', 'tests', 'uniform', 'oracle', 'all'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'all':
        freeze(); tests(); uniform(); oracle()
    else:
        globals()[args.stage]()
