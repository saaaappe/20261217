"""Run fixed additional-dev replication, teacher generation and held-out router evaluation."""
import csv
import os
import random
from collections import defaultdict
from time import perf_counter

import lpips

from common import ROOT, Curve, Image, blend, encode, np, now, rgb, save_json, sha, tensor, torch
from run_step2_router import OUT, SEED, read
from run_step2_search import alpha_fields, evaluate, gpu_peers, scores_for_tiles, selection, tile_order
from step2_lr_router import top_tiles, train_routers
from step2_sparse import SparseInference, timing


def count_for(request, ratio):
    return round(ratio * len(request.tiles))


class SourceEvaluation:
    """Share full DiT predictions across many masks, while rendering real sparse outputs."""
    def __init__(self, model, controller, row, rates, metric):
        self.lr = rgb(ROOT / row['lr'])
        hr = rgb(ROOT / row['hr'])
        assert hr.size == (self.lr.width * 4, self.lr.height * 4)
        self.bicubic = self.lr.resize(hr.size, Image.Resampling.BICUBIC)
        self.request = SparseInference(model, self.bicubic)
        self.gt = tensor(hr)[None].cuda() * 2 - 1
        self.metric = metric
        self.alpha = {rate: alpha_fields(controller, self.lr, rate) for rate in rates}
        self.full = tuple(range(len(self.request.tiles)))
        self.state = self.request.prepare({})
        self.predictions = self.request.predict(self.state, self.full, {})
        self.scores = {rate: {} for rate in rates}

    def score(self, mask, rates):
        needed = [rate for rate in rates if mask not in self.scores[rate]]
        if needed:
            image = self.request.render(self.state, self.predictions, mask, {})
            for rate in needed:
                output = blend(self.bicubic, image, self.alpha[rate][0])
                self.scores[rate][mask] = evaluate(output, rate, self.metric, self.gt)

    def record(self, method, rate, ratio, mask):
        return dict(method=method, rate=rate, ratio=ratio, mask=list(mask),
                    tiles_run=len(mask), tiles_total=len(self.full),
                    alpha=self.alpha[rate][0], **self.scores[rate][mask])

    def search(self, rates, ratios):
        # Synchronize deletion steps across rates so a common candidate is decoded once.
        targets = {count_for(self.request, ratio) for ratio in ratios}
        active = {rate: self.full for rate in rates}
        chosen = {rate: {} for rate in rates}
        for keep in range(len(self.full) - 1, min(targets) - 1, -1):
            candidates = {}
            shared = defaultdict(list)
            for rate, mask in active.items():
                candidates[rate] = [tuple(i for i in mask if i != skip) for skip in mask]
                for candidate in candidates[rate]:
                    shared[candidate].append(rate)
            if not shared:
                break
            for candidate, candidate_rates in shared.items():
                self.score(candidate, candidate_rates)
            active = {}
            for rate, masks in candidates.items():
                feasible = [(self.scores[rate][mask]['lpips'], mask) for mask in masks
                            if self.scores[rate][mask]['lpips'] is not None]
                if feasible:
                    value, winner = min(feasible)
                    active[rate] = winner
                    if keep in targets:
                        chosen[rate][keep] = winner
                        print(f'{rate:.4f} bpp: kept {keep}/{len(self.full)}, LPIPS {value:.6f}', flush=True)
        return chosen


def quality_stage(model, controller, rows, protocol, metric, ids, output, include_controls, status):
    for order, source in enumerate(ids, 1):
        target = output / f'{source}.json'
        if target.exists():
            continue
        status(output.name, source=source, index=order, total=len(ids))
        row = rows[source]
        evaluation = SourceEvaluation(model, controller, row, protocol['rates'], metric)
        rates, ratios = protocol['rates'], protocol['ratios']
        hr = evaluation.search(rates, ratios)
        records = []
        for rate in rates:
            if include_controls:
                evaluation.score(evaluation.full, [rate])
                records.append(evaluation.record('predicted_uniform', rate, 1., evaluation.full))
                orders = selection(evaluation.request, evaluation.alpha[rate][1], protocol['random_seeds'])
            for ratio in ratios:
                k = count_for(evaluation.request, ratio)
                if include_controls:
                    for method, ordering in orders.items():
                        mask = tuple(sorted(ordering[:k]))
                        evaluation.score(mask, [rate])
                        records.append(evaluation.record(method, rate, ratio, mask))
                if k in hr[rate]:
                    records.append(evaluation.record('hr_search', rate, ratio, hr[rate][k]))
                else:
                    print(f'{source} {rate} bpp {ratio:g}: no feasible HR label', flush=True)
        save_json(target, dict(source=source, tile_positions=evaluation.request.tiles, records=records,
                               candidates={str(rate): len(ranked) for rate, ranked in evaluation.scores.items()}))
        print(f'Saved {target}', flush=True)


def evaluate_routers(model, controller, rows, protocol, metric, routers, status):
    for index, source in enumerate(protocol['additional_dev_ids'], 1):
        path = OUT / 'router_quality' / f'{source}.json'
        if path.exists():
            continue
        status('router_quality', source=source, index=index, total=len(protocol['additional_dev_ids']))
        evaluation = SourceEvaluation(model, controller, rows[source], protocol['rates'], metric)
        expected = read(OUT / 'expanded_dev' / f'{source}.json')
        if expected['tile_positions'] != [list(tile) for tile in evaluation.request.tiles]:
            raise RuntimeError(f'Tile geometry changed for {source}.')
        records = list(expected['records'])
        for name, router in routers.items():
            for ratio in protocol['ratios']:
                for rate in protocol['rates']:
                    mask = top_tiles(router, evaluation.lr, evaluation.request.tiles, ratio, rate)
                    evaluation.score(mask, [rate])
                    records.append(evaluation.record(name, rate, ratio, mask))
        save_json(path, dict(source=source, tile_positions=evaluation.request.tiles, records=records))


def benchmark(model, controller, row, router, record):
    rate, ratio, method = (record[key] for key in ('rate', 'ratio', 'method'))
    expected = tuple(record['mask'])
    before = gpu_peers()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    lr = rgb(ROOT / row['lr'])
    bicubic = lr.resize((lr.width * 4, lr.height * 4), Image.Resampling.BICUBIC)
    request = SparseInference(model, bicubic)
    stages = {}
    with timing(stages, 'controller'):
        alpha, raw = alpha_fields(controller, lr, rate)
    mask = expected  # HR reference times use a supplied mask.
    with timing(stages, 'selection'):
        if router is not None:
            mask = top_tiles(router, lr, request.tiles, ratio, rate)
        elif method == 'alpha':
            k = count_for(request, ratio)
            mask = tuple(sorted(tile_order(scores_for_tiles(request, raw))[:k]))
    if mask != expected:
        raise RuntimeError(f'Routing changed for {row["id"]} {method} {rate} {ratio}.')
    image, calls = request.run(mask, stages)
    with timing(stages, 'alpha_blend'):
        image = blend(bicubic, image, alpha)
    sr_end = perf_counter()
    curve = Curve(image)
    q = curve.nearest(rate)
    payload = encode(image, q)
    end = perf_counter()
    bpp = 8*len(payload)/(image.width*image.height)
    if calls != record['tiles_run'] or q != record['q'] or bpp != record['bpp']:
        raise RuntimeError(f'Cache/deploy JPEG mismatch: {row["id"]} {method} {rate} {ratio}.')
    return dict(e2e_seconds=end-start, sr_seconds=sr_end-start, jpeg_seconds=end-sr_end,
                stages_seconds=stages, dit_calls=calls, q=q, bpp=bpp,
                gpu_index=os.environ.get('STEP2_GPU_INDEX'), gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                concurrent_gpu_pids=sorted(set(before + gpu_peers())))


def evaluate_speed(model, controller, rows, protocol, routers, timing_ids, status, clean_measure):
    methods = {'predicted_uniform', 'alpha', 'hr_search', *routers}
    for source in timing_ids:
        records = read(OUT / 'router_quality' / f'{source}.json')['records']
        for rate in protocol['rates']:
            path = OUT / 'router_timing' / source / f'{rate:.4f}.json'
            chosen = [r for r in records if r['rate'] == rate and r['method'] in methods]
            saved = read(path) if path.exists() else []
            done = {(r['repeat'], r['method'], r['ratio']) for r in saved}
            if len(done) == len(chosen) * 3:
                continue
            status('router_timing', source=source, rate=rate, complete=len(done), total=len(chosen)*3)
            for repeat in range(1, 4):
                order = list(chosen)
                random.Random(SEED + repeat).shuffle(order)
                for r in order:
                    if (repeat, r['method'], r['ratio']) in done:
                        continue
                    sample = clean_measure(lambda: benchmark(model, controller, rows[source],
                                                            routers.get(r['method']), r))
                    saved.append(dict(r, source=source, repeat=repeat, timing=sample))
                    save_json(path, saved)


def average(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def write_table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_quality(ids, directory, rates, ratios, output, timing_root=None):
    per_source = []
    for source in ids:
        records = read(directory / f'{source}.json')['records']
        methods = sorted({row['method'] for row in records if not row['method'].startswith('random_')}
                         | {'random'})
        for rate in rates:
            ref = next(row for row in records if row['method'] == 'predicted_uniform' and row['rate'] == rate)
            samples = []
            if timing_root:
                path = timing_root / source / f'{rate:.4f}.json'
                if path.exists():
                    samples = read(path)
            for method in methods:
                for ratio in [1.] if method == 'predicted_uniform' else ratios:
                    rows = [r for r in records if r['rate'] == rate and r['ratio'] == ratio
                            and (r['method'] == method or method == 'random' and r['method'].startswith('random_'))]
                    if not rows:
                        continue
                    values = [r['lpips'] for r in rows]
                    lpips_value = average(values) if all(v is not None for v in values) else None
                    delta = (lpips_value - ref['lpips']) if lpips_value is not None and ref['lpips'] is not None else None
                    strict = [r['actual_lpips']-ref['actual_lpips'] for r in rows if
                              max(abs(r['bpp']-rate), abs(ref['bpp']-rate), abs(r['bpp']-ref['bpp'])) <= .02*rate]
                    times = [r['timing']['e2e_seconds'] for r in samples
                             if r['method'] == method and r['ratio'] == ratio]
                    ref_times = [r['timing']['e2e_seconds'] for r in samples if r['method'] == 'predicted_uniform']
                    savings = 1-average(times)/average(ref_times) if len(times) == len(ref_times) == 3 else None
                    per_source.append(dict(source=source, target_bpp=rate, ratio=ratio, method=method,
                                           tiles_run=rows[0]['tiles_run'], tiles_total=rows[0]['tiles_total'],
                                           lpips=lpips_value, delta=delta, nearest_jpeg_delta=average(strict),
                                           latency=average(times) if len(times) == 3 else None, latency_saving=savings))

    ref_idx = {(r['source'], r['target_bpp'], r['ratio'], r['method']): r for r in per_source}
    groups = defaultdict(list)
    for row in per_source:
        groups[row['target_bpp'], row['ratio'], row['method']].append(row)
    summary = []
    for (rate, ratio, method), rows in sorted(groups.items()):
        valid = [r for r in rows if r['delta'] is not None]
        timed = [r for r in rows if r['latency_saving'] is not None]
        gaps = []
        if method in ('lr_router', 'lr_bpp_router'):
            for r in valid:
                a = ref_idx.get((r['source'], rate, ratio, 'alpha'))
                h = ref_idx.get((r['source'], rate, ratio, 'hr_search'))
                if a and h and a['lpips'] is not None and h['lpips'] is not None:
                    gaps.append((a['lpips'] - r['lpips'], a['lpips'] - h['lpips']))
        recoverable = average(g[1] for g in gaps)
        recovered = average(g[0] for g in gaps)
        summary.append(dict(target_bpp=rate, ratio=ratio, method=method, quality_n=len(valid),
                            mean_lpips=average(r['lpips'] for r in valid),
                            mean_delta=average(r['delta'] for r in valid),
                            worst_delta=max((r['delta'] for r in valid), default=None),
                            improved_n=sum(r['delta'] < 0 for r in valid),
                            over_point_005_n=sum(r['delta'] > .005 for r in valid),
                            strict_n=sum(r['nearest_jpeg_delta'] is not None for r in rows),
                            strict_delta=average(r['nearest_jpeg_delta'] for r in rows if r['nearest_jpeg_delta'] is not None),
                            timing_n=len(timed), latency_seconds=average(r['latency'] for r in timed),
                            mean_paired_latency_saving=average(r['latency_saving'] for r in timed),
                            fraction_hr_gap_n=len(gaps),
                            fraction_hr_gap_recovered=recovered/recoverable if recoverable and recoverable > 0 else None))
    write_table(output / 'per_source.csv', per_source)
    write_table(output / 'summary.csv', summary)
    return summary


def summarize_retime(protocol):
    records = []
    for source in protocol['original_dev_ids']:
        for rate in protocol['rates']:
            trials = read(OUT / 'retime' / source / f'{rate:.4f}' / 'timings.json')
            ref_time = average(r['timing']['e2e_seconds'] for r in trials if r['method'] == 'predicted_uniform')
            methods = {(r['method'], r['ratio']) for r in trials}
            for method, ratio in sorted(methods):
                selected = [r for r in trials if (r['method'], r['ratio']) == (method, ratio)]
                assert len(selected) == 3 and len({r['provenance'] for r in selected}) == 1
                elapsed = average(r['timing']['e2e_seconds'] for r in selected)
                records.append(dict(source=source, bpp=rate, method=method, ratio=ratio,
                                    end_to_end_s=elapsed, paired_latency_saving=1-elapsed/ref_time,
                                    provenance=selected[0]['provenance']))
    write_table(OUT / 'retime' / 'per_source.csv', records)
    groups = defaultdict(list)
    for row in records:
        groups[row['bpp'], row['method'], row['ratio']].append(row)
    summary = [dict(bpp=rate, method=method, ratio=ratio, n=len(rows),
                    remeasured_n=sum(row['provenance'] == 'new_clean_remeasurement' for row in rows),
                    end_to_end_s=average(r['end_to_end_s'] for r in rows),
                    mean_paired_latency_saving=average(r['paired_latency_saving'] for r in rows))
               for (rate, method, ratio), rows in sorted(groups.items())]
    write_table(OUT / 'retime' / 'summary.csv', summary)


def compare_rate_conditioning(output, ids, rates, ratios):
    per_source = []
    for source in ids:
        records = read(output / f'{source}.json')['records']
        lookup = {(r['rate'], r['ratio'], r['method']): r for r in records}
        for rate in rates:
            for ratio in ratios:
                a = lookup[rate, ratio, 'lr_router']
                b = lookup[rate, ratio, 'lr_bpp_router']
                delta = b['lpips']-a['lpips'] if a['lpips'] is not None and b['lpips'] is not None else None
                other_rate = next(value for value in rates if value != rate)
                other = lookup[other_rate, ratio, 'lr_bpp_router']
                no_rate_other = lookup[other_rate, ratio, 'lr_router']
                assert a['mask'] == no_rate_other['mask']
                per_source.append(dict(source=source, bpp=rate, ratio=ratio, bpp_minus_lr=delta,
                                       route_changed_vs_lr=b['mask'] != a['mask'],
                                       bpp_route_changed_across_rates=b['mask'] != other['mask']))
    write_table(output / 'rate_ablation_per_source.csv', per_source)
    summary = []
    for rate in rates:
        for ratio in ratios:
            rows = [r for r in per_source if r['bpp'] == rate and r['ratio'] == ratio]
            differences = [r['bpp_minus_lr'] for r in rows if r['bpp_minus_lr'] is not None]
            summary.append(dict(bpp=rate, ratio=ratio, paired_n=len(differences),
                                mean_bpp_minus_lr=average(differences),
                                bpp_improved_n=sum(d < 0 for d in differences),
                                bpp_route_changed_across_rates_n=sum(r['bpp_route_changed_across_rates'] for r in rows)))
    write_table(output / 'rate_ablation.csv', summary)


def freeze_analysis(protocol):
    timing_ids = protocol['additional_dev_ids'][:8]
    schedule = dict(timing_dev_ids=timing_ids, selection='First eight IDs in the previously seeded additional-dev draw',
                    timing_methods=['predicted_uniform', 'alpha', 'hr_search', 'lr_router', 'lr_bpp_router'],
                    scripts_sha256={name: sha(ROOT / 'scripts' / name)
                                    for name in ('step2_lr_router.py', 'step2_router_study.py')})
    schedule_path = OUT / 'analysis_protocol.json'
    if schedule_path.exists() and read(schedule_path) != schedule:
        raise RuntimeError('Analysis protocol or source changed. Use a new run directory for protocol changes.')
    if not schedule_path.exists():
        save_json(schedule_path, schedule)
    return timing_ids


def study(model, controller, rows, protocol):
    # Main owns launch status and contention handling, including the retry code.
    from __main__ import clean_measure, set_status

    timing_ids = freeze_analysis(protocol)
    summarize_retime(protocol)
    metric = lpips.LPIPS(net='alex', version='0.1', spatial=False).cuda().eval()
    with torch.inference_mode():
        dev_path = OUT / 'expanded_dev'
        quality_stage(model, controller, rows, protocol, metric, protocol['additional_dev_ids'],
                      dev_path, True, set_status)
        summarize_quality(protocol['additional_dev_ids'], dev_path, protocol['rates'], protocol['ratios'], dev_path)
        teacher_path = OUT / 'teacher'
        quality_stage(model, controller, rows, protocol, metric, protocol['train_ids'],
                      teacher_path, False, set_status)
    labels = {source: read(teacher_path / f'{source}.json') for source in protocol['train_ids']}
    counts = {str(rate): {str(ratio): sum(any(record['rate'] == rate and record['ratio'] == ratio
                                            for record in source['records']) for source in labels.values())
                           for ratio in protocol['ratios']} for rate in protocol['rates']}
    save_json(teacher_path / 'label_counts.json', counts)
    set_status('train_routers', labels=counts)
    routers = train_routers(OUT / 'checkpoints', labels, rows, protocol['router_training'])
    with torch.inference_mode():
        evaluate_routers(model, controller, rows, protocol, metric, routers, set_status)
        output = OUT / 'router_quality'
        compare_rate_conditioning(output, protocol['additional_dev_ids'], protocol['rates'], protocol['ratios'])
        summarize_quality(protocol['additional_dev_ids'], output, protocol['rates'], protocol['ratios'], output)
        evaluate_speed(model, controller, rows, protocol, routers, timing_ids, set_status, clean_measure)
        summary = summarize_quality(protocol['additional_dev_ids'], output, protocol['rates'],
                                    protocol['ratios'], output, OUT / 'router_timing')
    save_json(OUT / 'complete.json', dict(time=now(), quality_sources=protocol['additional_dev_ids'],
                                         timing_sources=timing_ids, teacher_sources=protocol['train_ids'],
                                         summary_rows=len(summary), summary=str(output / 'summary.csv')))
    set_status('complete')
