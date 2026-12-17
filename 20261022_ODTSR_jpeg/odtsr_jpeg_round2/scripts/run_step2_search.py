"""Eight-source HR-assisted tile search and paired deployment timing."""

import argparse
import csv
import json
import os
import random
import resource
import subprocess
from time import perf_counter

import lpips
from scipy.ndimage import distance_transform_edt

from common import ROOT, RUN, Controller, Curve, Image, alpha_map, blend, encode, manifest, np, now, rgb, save_json, tensor, torch
from run_step2_smoke import OUT
from step2_sparse import TILE, SparseInference, load_generator, timing


def scores_for_tiles(request, values):
    size = TILE * 8
    return [float(values[y:y + size, x:x + size].mean()) for y, x in request.tiles]


def alpha_fields(controller, lr, rate):
    _, prediction = controller(tensor(lr)[None].cuda(), rate)
    grid = prediction[0].cpu().numpy()
    width, height = lr.width * 4, lr.height * 4
    raw = grid.repeat(256, 0).repeat(256, 1)[:height, :width]
    return float(alpha_map(grid, width, height).mean()), raw


def tile_order(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def gradient_order(request):
    gray = np.asarray(request.bicubic.convert('L'), dtype=np.float32)
    dy, dx = np.gradient(gray)
    return tile_order(scores_for_tiles(request, np.hypot(dy, dx)))


def evaluate(image, rate, metric, gt):
    curve = Curve(image)
    bracket = curve.bracket(rate)
    quality = {}
    q = curve.nearest(rate)
    needed = {q}
    if bracket:
        needed.update(bracket[:2])
    for candidate in sorted(needed):
        decoded = curve.decoded(candidate)
        quality[candidate] = float(metric(tensor(decoded)[None].cuda() * 2 - 1, gt).item())
    interpolated = None
    if bracket:
        lo, hi, fraction = bracket
        interpolated = (1 - fraction) * quality[lo] + fraction * quality[hi]
    return dict(lpips=interpolated, actual_lpips=quality[q], q=q, bpp=curve.rates[q],
                bracket=bracket, bracket_bpp=[curve.rates[x] for x in bracket[:2]] if bracket else None)


def selection(request, raw_alpha, seed_list):
    orders = {'gradient': gradient_order(request), 'alpha': tile_order(scores_for_tiles(request, raw_alpha))}
    for seed in seed_list:
        indices = list(range(len(request.tiles)))
        random.Random(seed).shuffle(indices)
        orders[f'random_{seed}'] = indices
    return orders


def gpu_peers():
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES')
    output = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
        text=True, timeout=8,
    )
    peers = []
    for line in output.splitlines():
        gpu, pid = (field.strip() for field in line.split(',', 1))
        if gpu == uuid and pid != str(os.getpid()):
            peers.append(int(pid))
    return peers


def measure(model, controller, row, rate, method, indices):
    before = gpu_peers()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    lr = rgb(ROOT / row['lr'])
    bicubic = lr.resize((lr.width * 4, lr.height * 4), Image.Resampling.BICUBIC)
    request = SparseInference(model, bicubic)
    stages = {}
    if method not in ('original', 'bicubic'):
        with timing(stages, 'controller_and_selection'):
            alpha, raw = alpha_fields(controller, lr, rate)
            order = None
            if method == 'gradient':
                order = gradient_order(request)
            elif method == 'alpha':
                order = tile_order(scores_for_tiles(request, raw))
            elif method.startswith('random_'):
                seed = int(method.rsplit('_', 1)[1])
                order = list(range(len(request.tiles)))
                random.Random(seed).shuffle(order)
            if order is not None and tuple(sorted(order[:len(indices)])) != indices:
                raise RuntimeError('Timed selector chose a different mask')
    if method == 'original':
        with timing(stages, 'original_sr'):
            image = request.original()
        calls = len(indices)
    else:
        image, calls = request.run(indices, stages)
    if method not in ('original', 'bicubic') and indices:
        with timing(stages, 'alpha_blend'):
            image = blend(bicubic, image, alpha)
    sr_end = perf_counter()
    curve = Curve(image)
    q = curve.nearest(rate)
    payload = encode(image, q)
    end = perf_counter()
    return dict(e2e_seconds=end-start, sr_seconds=sr_end-start, jpeg_seconds=end-sr_end,
                stages_seconds=stages, dit_calls=calls, q=q, bpp=8*len(payload)/(image.width*image.height),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                concurrent_gpu_pids=sorted(set(before + gpu_peers())))


def run_rate(model, controller, request, row, rate, protocol, metric, gt):
    lr = rgb(ROOT / row['lr'])
    alpha, raw = alpha_fields(controller, lr, rate)
    orders = selection(request, raw, protocol['random_seeds'])
    state = request.prepare({})
    count = len(request.tiles)
    full = tuple(range(count))
    predictions = request.predict(state, full, {})
    bicubic = request.bicubic
    original = request.render(state, predictions, full, {})
    evaluated = {}

    def render(mask):
        sparse = request.render(state, predictions, mask, {})
        return blend(bicubic, sparse, alpha)

    def score(mask):
        if mask not in evaluated:
            evaluated[mask] = evaluate(render(mask), rate, metric, gt)
        return evaluated[mask]

    records = []

    def add(method, ratio, mask, quality):
        records.append(dict(method=method, ratio=ratio, mask=list(mask), tiles_total=count,
                            tiles_run=len(mask), alpha=alpha if method not in ('original', 'bicubic') else None,
                            **quality))

    add('original', 1., full, evaluate(original, rate, metric, gt))
    add('bicubic', 0., (), score(()))
    add('predicted_uniform', 1., full, score(full))
    ratios = [(ratio, round(ratio * count)) for ratio in protocol['ratios'] if 0 < ratio < 1]
    by_count = {count: full, 0: ()}
    active = full
    positive_sizes = [k for _, k in ratios if k > 0]
    while positive_sizes and len(active) > min(positive_sizes):
        candidates = [tuple(i for i in active if i != removed) for removed in active]
        ranked = []
        for candidate in candidates:
            result = score(candidate)
            quality = result['lpips']
            ranked.append((quality if quality is not None else float('inf'), candidate))
        best_quality, active = min(ranked)
        if np.isinf(best_quality):
            print(f'{row["id"]} {rate}: no bpp bracket at K={len(active)}; ending HR search', flush=True)
            break
        by_count[len(active)] = active
        print(f'{row["id"]} {rate}: selected {len(active)}/{count} tiles, LPIPS {best_quality:.6f}', flush=True)
    for ratio, k in ratios:
        for method, order in orders.items():
            mask = tuple(sorted(order[:k]))
            add(method, ratio, mask, score(mask))
        if k in by_count:
            mask = by_count[k]
            add('hr_search', ratio, mask, score(mask))
    del state, predictions
    out = OUT / 'sources' / row['id'] / f'{rate:.4f}'
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / 'quality.json', dict(tile_positions=request.tiles, results=records,
                                       unique_masks=len(evaluated)))
    # Retain the largest-loss 50%-budget output and its selected tile mask.
    reference = records[2]['lpips']
    half = [r for r in records if r['ratio'] == .5 and r['lpips'] is not None and reference is not None]
    if half:
        worst = max(half, key=lambda r: r['lpips'] - reference)
        state = request.prepare({})
        mask = tuple(worst['mask'])
        predictions = request.predict(state, mask, {}) if mask else {}
        render(mask).save(out / 'worst_half.png')
        covered = np.zeros((bicubic.height, bicubic.width), dtype=bool)
        for i in mask:
            y, x = request.tiles[i]
            covered[y:y + TILE*8, x:x + TILE*8] = True
        distance = distance_transform_edt(covered)
        Image.fromarray(np.uint8(covered) * 255).save(out / 'coverage.png')
        diff = np.abs(np.asarray(rgb(out / 'worst_half.png'), dtype=np.float32)
                      - np.asarray(bicubic, dtype=np.float32))
        edge = (distance > 0) & (distance <= 16)
        save_json(out / 'worst_half.json', dict(record=worst, reference_lpips=reference,
                                               edge_pixels=int(edge.sum()),
                                               edge_mean_abs_rgb=float(diff[edge].mean()) if edge.any() else None))
        del state, predictions

    records_with_times = []
    for repeat in range(3):
        order = list(records)
        random.Random(20261124 + repeat).shuffle(order)
        for record in order:
            timings = measure(model, controller, row, rate, record['method'], tuple(record['mask']))
            if timings['dit_calls'] != record['tiles_run']:
                raise RuntimeError('Timed call count differs from the selected mask')
            records_with_times.append(dict(record, repeat=repeat + 1, timing=timings))
        save_json(out / 'timings.json', records_with_times)
        print(f'{row["id"]} {rate}: completed timing repeat {repeat + 1}', flush=True)
    save_json(out / 'complete.json', dict(time=now(), source=row['id'], rate=rate))


def summarize(protocol):
    from collections import defaultdict
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = defaultdict(list)
    baseline = {}
    mask_pairs = []
    for source in protocol['dev_ids']:
        masks_by_rate = []
        for rate in protocol['bpp']:
            path = OUT / 'sources' / source / f'{rate:.4f}' / 'timings.json'
            results = json.loads(path.read_text())
            masks_by_rate.append({record['ratio']: set(record['mask']) for record in results
                                  if record['method'] == 'hr_search'})
            for record in results:
                method = 'random' if record['method'].startswith('random_') else record['method']
                if record['timing']['concurrent_gpu_pids'] or record['lpips'] is None:
                    continue
                rows[rate, record['ratio'], method, source].append(record)
                if method == 'predicted_uniform':
                    baseline[rate, source] = record
        low, high = masks_by_rate
        for ratio in sorted(low.keys() & high.keys()):
            union = low[ratio] | high[ratio]
            mask_pairs.append(dict(source=source, ratio=ratio, low=sorted(low[ratio]), high=sorted(high[ratio]),
                                   jaccard=len(low[ratio] & high[ratio])/len(union) if union else 1.))
    save_json(OUT / 'cross_rate_masks.json', mask_pairs)
    cells = defaultdict(list)
    matched = defaultdict(list)
    for (rate, ratio, method, source), values in rows.items():
        if (rate, source) in baseline:
            reference = baseline[rate, source]
            cells[rate, ratio, method].append(
                (np.mean([v['timing']['e2e_seconds'] for v in values]),
                 np.mean([v['lpips'] for v in values]),
                 np.mean([v['lpips'] for v in values]) - reference['lpips'],
                 np.mean([v['tiles_run']/v['tiles_total'] for v in values])))
            strict = [v['actual_lpips'] - reference['actual_lpips'] for v in values
                      if max(abs(v['bpp'] - rate), abs(reference['bpp'] - rate),
                             abs(v['bpp'] - reference['bpp'])) <= .02 * rate]
            if strict:
                matched[rate, ratio, method].append(float(np.mean(strict)))
    summary = []
    fig, axes = plt.subplots(1, len(protocol['bpp']), figsize=(12, 5), squeeze=False)
    for rate, ax in zip(protocol['bpp'], axes[0]):
        series = defaultdict(list)
        for (r, ratio, method), values in sorted(cells.items()):
            if r != rate:
                continue
            secs, quality, delta, actual_ratio = np.mean(values, axis=0)
            strict = matched[r, ratio, method]
            summary.append(dict(target_bpp=rate, ratio=ratio, method=method, n=len(values),
                                end_to_end_seconds=secs, lpips=quality,
                                delta_vs_predicted_uniform=delta, actual_tile_fraction=actual_ratio,
                                actual_jpeg_n=len(strict),
                                actual_jpeg_delta_vs_predicted_uniform=np.mean(strict) if strict else None))
            series[method].append((secs, quality))
        for method, values in sorted(series.items()):
            x, y = zip(*values)
            ax.plot(x, y, marker='o', label=method)
        ax.set(title=f'{rate:.4f} bpp', xlabel='End-to-end time (s)', ylabel='LPIPS ↓')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    if not summary:
        raise RuntimeError('No valid paired quality and timing results')
    fig.tight_layout()
    fig.savefig(OUT / 'quality_latency.pdf')
    with (OUT / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if not (OUT / 'smoke_passed.json').is_file():
        raise RuntimeError('Sparse smoke validation must pass before HR search')
    protocol = json.loads((OUT / 'protocol.json').read_text())
    if not args.summarize_only:
        torch.set_num_threads(4)
        torch.empty(1, device='cuda')
        if gpu_peers():
            raise RuntimeError('Other GPU compute processes detected before the search')
        model = load_generator()
        controller = Controller().cuda().eval()
        checkpoint = torch.load(RUN / 'checkpoints/best.pt', map_location='cpu', weights_only=False)
        controller.load_state_dict(checkpoint['model'])
        metric = lpips.LPIPS(net='alex', version='0.1', spatial=False).cuda().eval()
        sources = {row['id']: row for row in manifest() if row['split'] == 'dev'}
        for source in protocol['dev_ids']:
            row = sources[source]
            lr = rgb(ROOT / row['lr'])
            hr = rgb(ROOT / row['hr'])
            assert hr.size == (lr.width * 4, lr.height * 4)
            request = SparseInference(model, lr.resize(hr.size, Image.Resampling.BICUBIC))
            gt = tensor(hr)[None].cuda() * 2 - 1
            for rate in protocol['bpp']:
                if (OUT / 'sources' / source / f'{rate:.4f}' / 'complete.json').exists():
                    continue
                print(f'{source} at {rate} bpp: starting tile search', flush=True)
                run_rate(model, controller, request, row, rate, protocol, metric, gt)
    summarize(protocol)
    save_json(OUT / 'complete.json', dict(time=now(), sources=protocol['dev_ids'], rates=protocol['bpp']))


if __name__ == '__main__':
    main()
