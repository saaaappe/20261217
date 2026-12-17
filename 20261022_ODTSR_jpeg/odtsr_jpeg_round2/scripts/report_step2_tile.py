"""Audit and plot the completed Step2 sparse inference pilot from saved artifacts."""

import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, uniform_filter

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/step2_tile_v1'
OUT = ROOT / 'reports/step2_tile_v1_assets'
SELECTION = ['random', 'gradient', 'alpha', 'hr_search']
RATIOS = [.25, .5, .75]
LABEL = {'random': 'Random (3 seeds)', 'gradient': 'Gradient', 'alpha': 'Alpha ranking',
         'hr_search': 'HR-guided search', 'bicubic': 'Bicubic', 'original': 'Original ODTSR',
         'predicted_uniform': 'Full + predicted alpha'}
COLORS = {'random': '#777777', 'gradient': '#21918c', 'alpha': '#d97706',
          'hr_search': '#1758a5', 'bicubic': '#838383', 'original': '#9f3971',
          'predicted_uniform': '#262626'}


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with (OUT / path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', dpi=180)
    plt.close(fig)


def group(method):
    return 'random' if method.startswith('random_') else method


def mean(values):
    return float(np.mean(list(values)))


def check_and_collect(protocol):
    end = read(RUN / 'complete.json')
    assert end['sources'] == protocol['dev_ids'] and end['rates'] == protocol['bpp']
    smoke = read(RUN / 'smoke_passed.json')
    assert all(smoke[field] for field in ('full_exact', 'empty_exact', 'uncovered_exact', 'cache_replay_exact'))

    per_source = []
    audits = {}
    for rate in protocol['bpp']:
        clean_ids, data = [], []
        flagged = trials = quality_rows = unique_masks = 0
        for source in protocol['dev_ids']:
            base = RUN / 'sources' / source / f'{rate:.4f}'
            completion = read(base / 'complete.json')
            assert completion['source'] == source and completion['rate'] == rate
            quality = read(base / 'quality.json')
            timings = read(base / 'timings.json')
            records = {(r['method'], r['ratio']): r for r in quality['results']}
            assert len(records) == 21 and len(timings) == 63
            unique_masks += quality['unique_masks']
            quality_rows += len(records)
            trials += len(timings)
            peers = sum(bool(r['timing']['concurrent_gpu_pids']) for r in timings)
            flagged += peers
            if not peers:
                clean_ids.append(source)
            repetitions = defaultdict(set)
            for row in timings:
                key = (row['method'], row['ratio'])
                assert {k: row[k] for k in records[key]} == records[key]
                sample = row['timing']
                assert sample['dit_calls'] == row['tiles_run'] == len(row['mask'])
                assert row['tiles_run'] == round(row['ratio'] * row['tiles_total'])
                assert row['lpips'] is not None and row['q'] == sample['q'] and row['bpp'] == sample['bpp']
                assert row['repeat'] not in repetitions[key]
                repetitions[key].add(row['repeat'])
            assert all(repeats == {1, 2, 3} for repeats in repetitions.values())

            baseline = records['predicted_uniform', 1.]
            groups = defaultdict(list)
            for row in records.values():
                groups[group(row['method']), row['ratio']].append(row)
            for (method, ratio), values in groups.items():
                matches = [v for v in values if max(abs(v['bpp'] - rate), abs(baseline['bpp'] - rate),
                                                   abs(v['bpp'] - baseline['bpp'])) <= rate * .02]
                timed = [r['timing'] for r in timings if group(r['method']) == method and r['ratio'] == ratio]
                data.append(dict(target_bpp=rate, source=source, method=method, ratio=ratio,
                                 tiles_run=values[0]['tiles_run'], tiles_total=values[0]['tiles_total'],
                                 lpips=mean(v['lpips'] for v in values),
                                 delta_lpips=mean(v['lpips'] - baseline['lpips'] for v in values),
                                 actual_bpp=mean(v['bpp'] for v in values),
                                 strict_matches=len(matches),
                                 nearest_jpeg_delta=mean(v['actual_lpips']-baseline['actual_lpips']
                                                         for v in matches) if matches else None,
                                 timing_n=len(timed), peer_flagged_trials_in_source_rate=peers,
                                 clean_source_rate=not peers,
                                 end_to_end_s=mean(t['e2e_seconds'] for t in timed) if not peers else None))
        audits[str(rate)] = dict(clean_source_ids=clean_ids, trials=trials, peer_flagged_trials=flagged,
                                 quality_rows=quality_rows, scored_unique_masks=unique_masks)
        per_source.extend(data)
    return per_source, audits


def summarize(per_source, protocol):
    groups = defaultdict(list)
    reference_time = {}
    for row in per_source:
        groups[row['target_bpp'], row['method'], row['ratio']].append(row)
    for rate in protocol['bpp']:
        reference_time[rate] = mean(r['end_to_end_s'] for r in groups[rate, 'predicted_uniform', 1.]
                                    if r['clean_source_rate'])
    rng = np.random.default_rng(20261130)
    resamples = rng.integers(0, len(protocol['dev_ids']), (10000, len(protocol['dev_ids'])))
    summary = []
    for (rate, method, ratio), values in sorted(groups.items()):
        delta = np.array([v['delta_lpips'] for v in values])
        lo, hi = np.quantile(delta[resamples].mean(1), [.025, .975])
        strict = [v['nearest_jpeg_delta'] for v in values if v['strict_matches']]
        clean = [v for v in values if v['clean_source_rate']]
        latency = mean(v['end_to_end_s'] for v in clean)
        summary.append(dict(target_bpp=rate, method=method, ratio=ratio, quality_n=len(values),
                            mean_lpips=mean(v['lpips'] for v in values), delta_all=mean(delta),
                            delta_bootstrap_lo=float(lo), delta_bootstrap_hi=float(hi),
                            delta_min=float(delta.min()), delta_max=float(delta.max()),
                            improved_images=int((delta < 0).sum()), strict_n=len(strict),
                            strict_delta=mean(strict) if strict else None,
                            timing_n=len(clean), latency_s=latency,
                            latency_saving_pct=100 * (1 - latency / reference_time[rate]),
                            clean_lpips=mean(v['lpips'] for v in clean),
                            clean_delta=mean(v['delta_lpips'] for v in clean)))
    return summary


def plot_latency(summary, rates):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharex=True, layout='constrained')
    for rate, ax in zip(rates, axes):
        rows = {(r['method'], r['ratio']): r for r in summary if r['target_bpp'] == rate}
        for method in SELECTION:
            values = [rows[method, ratio] for ratio in RATIOS] + [rows['predicted_uniform', 1.]]
            ax.plot([v['latency_s'] for v in values], [v['clean_delta'] for v in values], '-o',
                    color=COLORS[method], label=LABEL[method], lw=2 if method == 'hr_search' else 1.3)
            if method == 'hr_search':
                for val in values[:-1]:
                    ax.annotate(f'{val["ratio"]:.0%}', (val['latency_s'], val['clean_delta']),
                                xytext=(-2, -14), textcoords='offset points', color=COLORS[method],
                                fontsize=9, ha='center')
        for method, ratio, marker in [('bicubic', 0., 's'), ('original', 1., 'P'), ('predicted_uniform', 1., 'D')]:
            val = rows[method, ratio]
            ax.scatter(val['latency_s'], val['clean_delta'], color=COLORS[method], marker=marker, zorder=5,
                       label=LABEL[method], s=38)
        ax.axhline(0, color='black', lw=.7, alpha=.6)
        ax.axhline(.005, color='#aaa', lw=.8, ls=':')
        ax.grid(alpha=.18)
        ax.margins(y=.09)
        ax.set(title=f'{rate:.4f} bpp  |  {val["timing_n"]} common images', xlabel='Measured end-to-end time (s)')
    axes[0].set_ylabel('LPIPS change vs full + predicted alpha')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False, fontsize=9)
    save_figure(fig, 'quality_latency')


def engineering():
    timings = read(RUN / 'smoke_timing.json')
    fields = {
        'VAE encode (two passes)': ('vae_encode', 'condition_encode'), 'Prompt': ('prompt',),
        'DiT incl. offload': ('dit',), 'VAE decode': ('vae_decode',),
        'Fusion and postprocess': ('latent_fusion', 'postprocess'),
    }
    rows = []
    for method in ('full', 'partial', 'bicubic'):
        values = [r for r in timings if r['method'] == method]
        assert len(values) == 3
        stages = {label: mean(sum(r['steps_seconds'].get(k, 0.) for k in keys) for r in values)
                  for label, keys in fields.items()}
        sr = mean(r['sr_seconds'] for r in values)
        rows.append(dict(method=method, calls=values[0]['calls'], **stages, other_sr_s=sr-sum(stages.values()),
                         sr_s=sr, jpeg_s=mean(r['jpeg_seconds'] for r in values),
                         end_to_end_s=mean(r['e2e_seconds'] for r in values),
                         peak_allocated_mib=max(r['peak_allocated'] for r in values)/2**20,
                         peak_reserved_mib=max(r['peak_reserved'] for r in values)/2**20,
                         process_high_water_rss_gib=max(r['peak_rss_kib'] for r in values)/2**20))
    write_csv('engineering_timing.csv', rows)
    fig, ax = plt.subplots(figsize=(9.5, 3.4), layout='constrained')
    labels = [f'{r["calls"]}/20 tiles' for r in rows]
    left = np.zeros(3)
    series = [*fields, 'other_sr_s', 'jpeg_s']
    colors = ['#63a7b1', '#8196a8', '#195ba4', '#6f9d5b', '#d4a349', '#bdbdbd', '#965178']
    for key, color in zip(series, colors):
        values = [r[key] for r in rows]
        ax.barh(labels, values, left=left, color=color, height=.58,
                label={'other_sr_s': 'Other SR', 'jpeg_s': 'JPEG search + encode'}.get(key, key))
        left += values
    for index, row in enumerate(rows):
        ax.text(row['end_to_end_s'] + 1, index, f'{row["end_to_end_s"]:.2f} s', va='center')
    ax.invert_yaxis()
    ax.set(xlabel='Mean time (s), 3 repeats', title='Real tile skipping on source 0152', xlim=(0, 143))
    ax.grid(axis='x', alpha=.18)
    fig.legend(loc='outside lower center', ncol=4, frameon=False, fontsize=8)
    save_figure(fig, 'stage_cost')
    return rows


def plot_source_and_overlap(per_source, protocol):
    overlap = read(RUN / 'cross_rate_masks.json')
    assert len(overlap) == len(protocol['dev_ids']) * len(RATIOS)
    rows = [dict(r, low=' '.join(map(str, r['low'])), high=' '.join(map(str, r['high']))) for r in overlap]
    write_csv('cross_rate_masks.csv', rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout='constrained')
    lookup = {(r['source'], r['target_bpp'], r['ratio']): r['delta_lpips']
              for r in per_source if r['method'] == 'hr_search'}
    extent = max(abs(n) for n in lookup.values())
    for rate, ax in zip(protocol['bpp'], axes[:2]):
        matrix = [[lookup[s, rate, ratio] for ratio in RATIOS] for s in protocol['dev_ids']]
        im = ax.imshow(matrix, vmin=-extent, vmax=extent, cmap='RdBu_r', aspect='auto')
        for y, line in enumerate(matrix):
            for x, value in enumerate(line):
                ax.text(x, y, f'{value:+.3f}', ha='center', va='center', fontsize=9,
                        color='white' if abs(value) > extent * .58 else '#171717')
        ax.set(title=f'HR search at {rate:.4f} bpp', xticks=range(3), xticklabels=['25%', '50%', '75%'],
               yticks=range(8), yticklabels=protocol['dev_ids'], xlabel='Executed tile fraction')
    fig.colorbar(im, ax=list(axes[:2]), shrink=.76, label='LPIPS change vs full + predicted alpha')
    ax = axes[2]
    for j, ratio in enumerate(RATIOS):
        vals = [r['jaccard'] for r in overlap if r['ratio'] == ratio]
        ax.scatter(j + np.linspace(-.12, .12, len(vals)), vals, color='#4c749c', alpha=.65)
        ax.hlines(mean(vals), j-.24, j+.24, color='#282828', linewidth=2)
    ax.set(title='Mask overlap across rates', xticks=range(3), xticklabels=['25%', '50%', '75%'],
           ylim=(0, 1.06), ylabel='Jaccard overlap', xlabel='Executed tile fraction')
    ax.grid(axis='y', alpha=.2)
    save_figure(fig, 'per_source_and_masks')


def load_rgb(path):
    with Image.open(path) as img:
        return img.convert('RGB')


def jpeg_decode(im, q):
    buffer = io.BytesIO()
    im.save(buffer, 'JPEG', quality=q, subsampling=0, optimize=False, progressive=False)
    bpp = buffer.tell() * 8 / (im.width * im.height)
    buffer.seek(0)
    return Image.open(buffer).convert('RGB'), bpp


def failure_case(protocol):
    case_id = '0417'
    rate = 1.1334
    folder = RUN / 'sources' / case_id / f'{rate:.4f}'
    worst = read(folder / 'worst_half.json')
    result = worst['record']
    assert result['method'] == 'alpha'
    reference = next(r for r in read(folder / 'quality.json')['results'] if r['method'] == 'predicted_uniform')
    row = next(r for r in read(ROOT / 'configs/manifest.json') if r['id'] == case_id)
    gt = load_rgb(ROOT / row['hr'])
    bicubic = load_rgb(ROOT / row['lr']).resize(gt.size, Image.Resampling.BICUBIC)
    before = np.asarray(bicubic, dtype=np.float32)
    sr = np.asarray(load_rgb(ROOT / row['sr']), dtype=np.float32)
    reference_rgb = Image.fromarray(np.rint(np.clip(before + reference['alpha'] * (sr - before), 0, 255))
                                    .astype(np.uint8))
    predicted, predicted_bpp = jpeg_decode(reference_rgb, reference['q'])
    sparse, sparse_bpp = jpeg_decode(load_rgb(folder / 'worst_half.png'), result['q'])
    assert abs(sparse_bpp - result['bpp']) < 1e-12
    coverage = np.asarray(load_rgb(folder / 'coverage.png'))[..., 0] > 0
    inner_edge = coverage & (distance_transform_edt(coverage) <= 16)
    gap = np.mean(np.abs(np.asarray(predicted, dtype=np.float32) - np.asarray(sparse, dtype=np.float32)), axis=2)
    crop_size = 256
    heat = uniform_filter(gap, size=crop_size)
    yy, xx = np.indices(coverage.shape)
    half = crop_size // 2
    crop_support = inner_edge & (yy >= half) & (xx >= half) & (yy <= gt.height-half) & (xx <= gt.width-half)
    center_y, center_x = np.unravel_index(np.argmax(np.where(crop_support, heat, -np.inf)), heat.shape)
    x, y = int(center_x - half), int(center_y - half)
    crop = (x, y, x+crop_size, y+crop_size)
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.9), gridspec_kw={'width_ratios': [1.36, 1, 1, 1, 1]},
                             layout='constrained')
    axes[0].imshow(gt)
    axes[0].imshow(np.dstack([np.full(coverage.shape, .07), np.full(coverage.shape, .6),
                              np.ones(coverage.shape), .34 * coverage]))
    axes[0].add_patch(Rectangle((x, y), crop_size, crop_size, edgecolor='#ffdb56', lw=1.8, fill=False))
    axes[0].set_title('HR overview + coverage', fontsize=10)
    items = [(gt, 'HR reference'), (bicubic, 'Bicubic (pre-JPEG)'),
             (predicted, f'Full + alpha (cached SR)\nQ={reference["q"]}, {predicted_bpp:.4f} bpp'),
             (sparse, f'Alpha ranking, 10/20 tiles\nQ={result["q"]}, {sparse_bpp:.4f} bpp')]
    for ax, (image, title) in zip(axes[1:], items):
        ax.imshow(image.crop(crop))
        ax.set_title(title, fontsize=10)
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'{case_id}  |  {rate:.4f} bpp  |  Whole-image matched LPIPS change {result["lpips"]-reference["lpips"]:+.4f}')
    save_figure(fig, 'failure_case_0417')
    return dict(source=case_id, target_bpp=rate, method=result['method'], crop_xyxy=crop,
                sparse_q=result['q'], sparse_bpp=sparse_bpp, cached_reference_q=reference['q'],
                cached_reference_bpp=predicted_bpp, measured_reference_bpp=reference['bpp'],
                delta_lpips=result['lpips']-reference['lpips'], edge_pixels=worst['edge_pixels'],
                edge_mean_abs_to_bicubic=worst['edge_mean_abs_rgb'])


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold'})
    protocol = read(RUN / 'protocol.json')
    per_source, audit = check_and_collect(protocol)
    summary = summarize(per_source, protocol)
    write_csv('per_source.csv', per_source)
    write_csv('summary.csv', summary)
    engineering()
    plot_latency(summary, protocol['bpp'])
    plot_source_and_overlap(per_source, protocol)
    failure = failure_case(protocol)
    (OUT / 'audit.json').write_text(json.dumps(dict(completion=read(RUN / 'complete.json'), rates=audit,
                                                  figure_failure_case=failure), indent=2) + '\n')


if __name__ == '__main__':
    main()
