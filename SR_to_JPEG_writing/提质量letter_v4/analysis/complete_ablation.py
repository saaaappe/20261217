"""Measure missing ODTSR ablations on the original 80 DIV2K development images.

Run with python -B complete_ablation.py /path/to/odtsr_jpeg_round2.
Requires the archived CPU evaluation environment, LPIPS-Alex v0.1 and its
cached AlexNet weights. No training or changes to the experiment directory.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True

RGB_BEST = 'runs/quant_input_ablation_v1/rgb_budget/best.pt'
RGB_SHA = 'db5417a4903bf46cc21f7b3ee9c2f780bf4bf22cd59616d586cd3084b8ec5c95'
EXTRA = [('base', .92), ('rgb', .65), ('rgb', .92)]


def init_worker(root):
    global qa, jpeg, torch, protocol
    sys.path.insert(0, str(root / 'scripts'))
    import torch
    import diagnose_teacher as jpeg
    import quant_input_ablation as qa
    from PIL import Image, features

    assert qa.ROOT == root
    protocol = json.loads((root / 'configs/quant_rd_v1.json').read_text())
    assert Image.__version__ == protocol['jpeg']['pillow']
    assert features.version('jpg') == protocol['jpeg']['libjpeg']
    qa.val_init(root / RGB_BEST, 'rgb_budget')


def evaluate(task):
    row, replay = task
    ident = row['id']
    assert row['split'] == 'dev' and ident in protocol['source_ids']
    labels = f'runs/step1/labels/{ident}.json'
    for path in [row['lr'], row['hr'], row['sr'], labels]:
        assert qa.sha(qa.ROOT / path) == protocol['protected_sha256'][path]
    lr, gt, b, sr = qa.assets(row)
    jpeg.METRIC.set_gt(gt)
    if replay:
        jpeg.METRIC.check(sr)
    meta = json.loads((qa.ROOT / labels).read_text())
    # As in evaluate_quant_rd.py, reuse the fixed SR image's exhaustive rate
    # scan. Encodes checks actual file lengths again for every QF it scores.
    saved = next(e['rates'] for e in meta['encodes'] if e['alpha'] == 1 and e['rates'])
    assert len(saved) == 100 and meta['sr_sha256'] == qa.sha(qa.ROOT / row['sr'])
    direct = jpeg.Encodes(sr, saved)
    rgb = qa.tensor(lr)[None]
    zeros = torch.zeros(1, 8, (lr.height + 63) // 64, (lr.width + 63) // 64)

    output, errors = [], []
    for method, rate in EXTRA + list(replay):
        curve = direct
        if method == 'rgb':
            # Disable the eight quantisation channels and keep the regional map.
            with torch.inference_mode():
                _, pred = qa.VAL_MODEL(rgb, rate, zeros, False)
                alpha = qa.alpha_map(pred[0].numpy(), gt.width, gt.height)
                curve = jpeg.Encodes(qa.blend(b, sr, alpha))
        result = curve.result(rate)
        assert result and result['exhaustive'] and len(curve.rates) == 100
        lo, hi, w = result['bracket']
        low, high = result['bracket_bpp']
        score = result['interp_lpips']
        assert low <= rate <= high and 0 <= w <= 1
        if (method, rate) in replay:
            ref = replay[method, rate]
            error = abs(score - ref['interp_lpips'])
            assert error < 2e-6 and result['bracket'] == ref['bracket'], (ident, result, ref)
            errors.append(error)
        else:
            output.append(dict(id=ident, bpp=rate, method=method, interp_lpips=score,
                               q_low=lo, q_high=hi, bpp_low=low, bpp_high=high,
                               lpips_low=curve.score(lo), lpips_high=curve.score(hi)))
    return output, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    root = args.project.resolve()

    def read(name):
        return json.loads((root / name).read_text())

    from hashlib import sha256
    protocol = read('configs/quant_rd_v1.json')
    for path in ['scripts/common.py', 'scripts/quant_input_ablation.py',
                 'scripts/diagnose_teacher.py', 'configs/manifest.json', RGB_BEST]:
        expected = RGB_SHA if path == RGB_BEST else protocol['protected_sha256'][path]
        assert sha256((root / path).read_bytes()).hexdigest() == expected
    dev = [r for r in read('configs/manifest.json') if r['split'] == 'dev']
    assert len(dev) == 80 and [r['id'] for r in dev] == protocol['source_ids']
    assert read('runs/quant_input_ablation_v1/rgb_budget/complete.json')['best_epoch'] == 4
    # Replay the two trained anchors on the first four development images.
    refs = {r['id']: {} for r in dev[:4]}
    for name, path, method in [
        ('base', 'runs/quant_rd_v1/metrics.json', 'ODTSR'),
        ('rgb', 'runs/quant_input_ablation_v1/rgb_budget/dev/epoch_004/metrics.json', 'regional')
    ]:
        for r in read(path):
            if r['id'] in refs and r['method'] == method and r['target'] in (.4541, 1.1334):
                refs[r['id']][name, r['target']] = r
    assert all(len(v) == 4 for v in refs.values())
    tasks = [(r, refs.get(r['id'], {})) for r in dev]
    scores, checks = [], []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                             initializer=init_worker, initargs=(root,)) as pool:
        for i, (group, errors) in enumerate(pool.map(evaluate, tasks), 1):
            scores.extend(group)
            checks.extend(errors)
            if i == 1 or i % 10 == 0:
                print(f'{i}/80, replayed {len(checks)}, max error {max(checks):.3g}', flush=True)
    assert len(checks) == 16 and len(scores) == 240
    for method, rate in EXTRA:
        group = [r for r in scores if r['method'] == method and r['bpp'] == rate]
        assert {r['id'] for r in group} == set(protocol['source_ids'])
        print(method, rate, mean(r['interp_lpips'] for r in group))
    with Path(__file__).with_name('additional_scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(scores, key=lambda r: (r['id'], r['method'], r['bpp'])))


if __name__ == '__main__':
    main()
