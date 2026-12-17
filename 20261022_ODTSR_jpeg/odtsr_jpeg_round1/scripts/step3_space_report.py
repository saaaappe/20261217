#!/usr/bin/env python3
"""Summarize frozen Step3a diagnostics, with explicit GT and rate caveats."""
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from step3_space import ROOT, OUT, CONFIG, ALPHAS, RATES, rows, check_frozen, now, save_json, sha

FIG = OUT/'figures'
REPORT = ROOT/'reports/Step3a_区域控制收益空间报告.md'
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False, 'font.size': 10})


def frame(path):
    return pd.read_csv(path, dtype={'image_id': str})


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'n': 0, 'mean': None, 'median': None, 'lo': None, 'hi': None, 'positive': 0}
    boots = np.random.default_rng(20261027).choice(a, size=(3000, len(a)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [.025, .975])
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)), lo=float(lo), hi=float(hi), positive=int((a>1e-5).sum()))


def stext(s):
    if not s['n']:
        return '无有效配对'
    return f"{s['mean']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def common_uniform(uniform, rate):
    d = uniform[uniform.target_bpp == rate]
    keep = []
    for image_id, g in d.groupby('image_id'):
        if len(g) == 5 and (g.status == 'matched').all() and (g.bpp.max()-g.bpp.min())/rate <= .02:
            keep.append(image_id)
    return d[d.image_id.isin(keep)]


def numerical(uniform, oracle):
    summaries, controls, local_rows, paired = [], [], [], []
    uniform_lines = ['| 预算 bpp | 五档共同有效 N | 统一 α | 整图 LPIPS ↓ | 相对原始 ODTSR 改善 [源图95%区间] |',
                     '|---:|---:|---:|---:|---:|']
    fixed_lines = ['| 预算 | 探索共同 N | 选定固定 α | 旧诊断共同 N | 相对 ODTSR 改善 [95%区间] |', '|---:|---:|---:|---:|---:|']
    for rate in RATES:
        c = common_uniform(uniform, rate)
        wide = c.pivot(index='image_id', columns='alpha', values='lpips')
        for alpha in ALPHAS:
            improvement = wide[1.] - wide[alpha]
            sm = stats(improvement)
            summaries.append(dict(kind='uniform_common', target_bpp=rate, alpha=alpha,
                                  lpips=float(wide[alpha].mean()), **sm))
            uniform_lines.append(f'| {rate:.4f} | {len(wide)} | {alpha:g} | {wide[alpha].mean():.4f} | {stext(sm)} |')
        explore_ids = c[c.split == 'explore'].image_id.unique()
        diag_ids = c[c.split == 'holdout'].image_id.unique()
        mean = wide.loc[explore_ids].mean()
        chosen = float(min(ALPHAS, key=lambda a: (mean[a], a)))
        ds = stats(wide.loc[diag_ids, 1.] - wide.loc[diag_ids, chosen])
        controls.append(dict(target_bpp=rate, fixed_alpha=chosen, explore_n=len(explore_ids), **{'diagnostic_'+k:v for k,v in ds.items()}))
        fixed_lines.append(f'| {rate:.4f} | {len(explore_ids)} | {chosen:g} | {len(diag_ids)} | {stext(ds)} |')
    for _, o in oracle[oracle.status == 'matched'].iterrows():
        u = uniform[(uniform.image_id == o.image_id) & (uniform.target_bpp == o.target_bpp)]
        finite = u[u.interp_lpips.notna()]
        interp_best = finite.loc[finite.interp_lpips.idxmin()] if len(finite) else None
        r = o.to_dict()
        r['interp_improvement_vs_initial'] = o.initial_interp_lpips-o.interp_lpips
        r['interp_best_scalar_alpha'] = float(interp_best.alpha) if interp_best is not None else np.nan
        r['interp_best_scalar_lpips'] = float(interp_best.interp_lpips) if interp_best is not None else np.nan
        r['interp_improvement_vs_best_scalar'] = r['interp_best_scalar_lpips']-o.interp_lpips
        r['rate_delta_vs_initial'] = o.bpp-o.initial_bpp
        local_rows.append(r)
        for alpha, name in [(0., 'bicubic'), (1., 'odtsr')]:
            base = u[u.alpha == alpha].iloc[0]
            feasible = base.status == 'matched' and abs(base.bpp-o.bpp)/o.target_bpp <= .02
            paired.append(dict(image_id=o.image_id, target_bpp=o.target_bpp, baseline=name,
                               status='matched' if feasible else 'unmatched',
                               baseline_bpp=base.bpp, local_bpp=o.bpp,
                               improvement=base.lpips-o.lpips if feasible else None))
    local = pd.DataFrame(local_rows)
    local.to_csv(OUT/'oracle_comparisons.csv', index=False)
    pd.DataFrame(paired).to_csv(OUT/'endpoint_comparisons.csv', index=False)
    local_lines = ['| 预算 | 有效 N/预选10 | 相对每图最佳统一强度：实测改善 [95%区间] | 实测改善图数 | 同目标插值：相对最佳统一强度改善 [95%区间] | 插值改善中位数 |',
                   '|---:|---:|---:|---:|---:|---:|']
    for rate in RATES:
        d = local[local.target_bpp == rate]
        raw, interpolated = stats(d.improvement), stats(d.interp_improvement_vs_best_scalar)
        for kind, sm in [('local_vs_scalar_measured', raw), ('local_vs_best_scalar_interpolated', interpolated)]:
            summaries.append(dict(kind=kind, target_bpp=rate, alpha=None, lpips=None, **sm))
        median_text = f"{interpolated['median']:+.4f}" if interpolated['median'] is not None else '—'
        local_lines.append(f"| {rate:.4f} | {len(d)}/10 | {stext(raw)} | {raw['positive']}/{raw['n']} | {stext(interpolated)} | {median_text} |")
    pd.DataFrame(summaries).to_csv(OUT/'summary.csv', index=False)
    pd.DataFrame(controls).to_csv(OUT/'fixed_alpha_selection.csv', index=False)
    return local, summaries, '\n'.join(uniform_lines), '\n'.join(fixed_lines), '\n'.join(local_lines)


def plots(uniform, local, protocol):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, rate in zip(axs, RATES):
        c = common_uniform(uniform, rate)
        values = c.groupby('alpha').lpips.mean().reindex(ALPHAS)
        ax.plot(ALPHAS, values, 'o-', color='#17695f')
        ax.set_title(f'{rate:.4f} bpp · 共同有效 N={c.image_id.nunique()}')
        ax.set_xticks(ALPHAS); ax.set_xlabel('整图统一残差保留比例 α')
        ax.set_ylabel('整图 LPIPS ↓'); ax.grid(alpha=.2)
    fig.suptitle('统一输出强度扫描；同一预算内使用相同源图子集')
    fig.tight_layout(); fig.savefig(FIG/'uniform_strength.png', dpi=160); fig.savefig(FIG/'uniform_strength.pdf'); plt.close(fig)
    fig, axs = plt.subplots(2, 1, figsize=(12, 8))
    for ax, rate in zip(axs, RATES):
        d = local[local.target_bpp == rate].set_index('image_id')
        ids = [i for i in protocol['oracle_ids'] if i in d.index]
        d = d.loc[ids]; x = np.arange(len(d))
        ax.bar(x-.18, d.improvement, .36, label='实测严格匹配：相对初始最佳统一强度', color='#17695f')
        ax.bar(x+.18, d.interp_improvement_vs_best_scalar, .36, label='共同目标码率插值：相对最佳统一强度', color='#d58b39')
        ax.axhline(0, color='black', lw=.8); ax.set_xticks(x, ids)
        ax.set_title(f'{rate:.4f} bpp · GT辅助区域搜索 · N={len(d)}/10')
        ax.set_ylabel('整图 LPIPS 改善 ↑'); ax.grid(axis='y', alpha=.2); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(FIG/'oracle_gains.png', dpi=160); fig.savefig(FIG/'oracle_gains.pdf'); plt.close(fig)


def visuals(uniform, local):
    source = {r['image_id']: r for r in rows()}
    index = []
    for _, r in local.iterrows():
        image_id, rate = r.image_id, r.target_bpp
        src = source[image_id]
        dest = OUT/'oracle'/image_id/f'{rate:.4f}'
        with Image.open(ROOT/src['hr_path']) as im:
            gt = im.convert('RGB')
        images, labels = [gt], ['GT']
        u = uniform[(uniform.image_id == image_id) & (uniform.target_bpp == rate)]
        for alpha, label in [(0., 'Bicubic + JPEG'), (1., 'ODTSR + JPEG'), (r.initial_alpha, f'Uniform alpha={r.initial_alpha:g} + JPEG')]:
            item = u[u.alpha == alpha].iloc[0]
            with Image.open(OUT/'uniform'/image_id/f'a{alpha:.2f}_{rate:.4f}.jpg') as im:
                images.append(im.convert('RGB'))
            labels.append(f'{label}\nQ{int(item.quality)} / {item.bpp:.4f} bpp / LPIPS {item.lpips:.4f}')
        with Image.open(dest/'controlled.jpg') as im:
            images.append(im.convert('RGB'))
        labels.append(f'GT-assisted local + JPEG\nQ{int(r.quality)} / {r.bpp:.4f} bpp / LPIPS {r.lpips:.4f}')
        mask = np.load(dest/'alpha.npz')['alpha']
        fig, axs = plt.subplots(2, 3, figsize=(15, 9.2))
        for ax, im, label in zip(axs.flat, images, labels):
            ax.imshow(im); ax.set_title(label, fontsize=9); ax.axis('off')
        m = axs.flat[5].imshow(mask, vmin=0, vmax=1, cmap='viridis')
        axs.flat[5].set_title('Residual retention alpha (GT-assisted)'); axs.flat[5].axis('off')
        fig.colorbar(m, ax=axs.flat[5], fraction=.04, pad=.02)
        fig.suptitle(f'{image_id} / {src["category"]} / target {rate:.4f} bpp\nGT-assisted exploratory search; full-image LPIPS gain vs initial uniform {r.improvement:+.4f}', fontsize=12)
        fig.tight_layout(pad=1.5, h_pad=3.5, rect=(0, 0, 1, .94)); overview = FIG/f'{image_id}_{rate:.4f}_overview.png'
        fig.savefig(overview, dpi=140); plt.close(fig)
        native = ''
        if rate == RATES[0]:
            x, y = (gt.width-512)//2, (gt.height-512)//2
            box = (x, y, x+512, y+512)
            w, h, margin, gap = 512, 512, 16, 12
            canvas = Image.new('RGB', (5*w+4*gap+2*margin, 650), 'white')
            draw = ImageDraw.Draw(canvas)
            font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
            draw.text((margin, 8), f'{image_id} | fixed center ROI {box} | target {rate:.4f} bpp | native pixels', font=font, fill='black')
            for j, (im, label) in enumerate(zip(images, labels)):
                xx = margin+j*(w+gap)
                draw.multiline_text((xx, 45), label, font=font, fill='black', spacing=4)
                canvas.paste(im.crop(box), (xx, 115))
            native_path = FIG/f'{image_id}_{rate:.4f}_center_native.tiff'
            canvas.save(native_path, compression='raw')
            with Image.open(native_path) as check:
                assert check.tag_v2[259] == 1
            native = str(native_path.relative_to(ROOT))
        index.append(dict(image_id=image_id, target_bpp=rate, overview=str(overview.relative_to(ROOT)), native=native))
    pd.DataFrame(index).to_csv(OUT/'visual_index.csv', index=False)
    return index


def validation(uniform, oracle, protocol):
    check_frozen(full=True)
    assert len(uniform) == 400 and not uniform.duplicated(['image_id', 'target_bpp', 'alpha']).any()
    assert set(uniform.image_id) == set(protocol['source_ids'])
    assert len(oracle) == 20 and set(oracle.image_id) == set(protocol['oracle_ids'])
    for image_id, group in uniform.groupby('image_id'):
        scan = frame(OUT/'uniform'/image_id/'scan.csv')
        assert len(scan) == 500
        for _, r in group.iterrows():
            part = scan[scan.alpha == r.alpha].copy()
            best = part.assign(err=(part.bpp-r.target_bpp).abs()).sort_values(['err','quality']).iloc[0]
            assert int(best.quality) == r.quality and int(best.bytes) == r.bytes
            assert (OUT/'uniform'/image_id/f'a{r.alpha:.2f}_{r.target_bpp:.4f}.jpg').stat().st_size == r.bytes
    old = frame(ROOT/'runs/main/jpeg_metrics.csv')
    old = old[(old.layer == 'target') & old.target_bpp.isin(RATES)].copy()
    old['alpha'] = old.method.map({'B': 0., 'S': 1.})
    j = uniform[uniform.alpha.isin([0.,1.])].merge(old, on=['image_id','target_bpp','alpha'], suffixes=('_new','_old'), validate='one_to_one')
    assert len(j) == 160
    assert (j.quality_new == j.quality_old).all() and (j.bytes_new == j.bytes_old).all()
    err = float(np.max(np.abs(j.lpips_new-j.lpips_old)))
    assert err < 2e-6
    accepted, proposals = 0, 0
    for _, r in oracle[oracle.status == 'matched'].iterrows():
        dest = OUT/'oracle'/r.image_id/f'{r.target_bpp:.4f}'
        scan = frame(dest/'scan.csv')
        best = scan.assign(err=(scan.bpp-r.target_bpp).abs()).sort_values(['err','quality']).iloc[0]
        assert int(best.quality) == r.quality and int(best.bytes) == r.bytes
        assert (dest/'controlled.jpg').stat().st_size == r.bytes
        assert r.target_error <= .02 and r.initial_pair_gap <= .02
        assert abs(r.bpp-r.anchor_bpp)/r.target_bpp <= .02
        assert r.lpips <= r.initial_lpips+2e-6
        trace = frame(dest/'search_trace.csv')
        a = trace[trace.accepted]
        assert a.full_scan.all() and a.rejection.isna().all()
        assert ((a.before_lpips-a.lpips)>1e-5).all()
        assert len(a) == r.accepted_cells and len(trace) == r.proposals
        accepted += len(a); proposals += len(trace)
        z = np.load(dest/'alpha.npz')
        assert np.isfinite(z['alpha']).all() and z['alpha'].min()>=0 and z['alpha'].max()<=1
    result = dict(time_cst=now(), uniform_rows=400, oracle_conditions=20,
                  oracle_matched=int((oracle.status=='matched').sum()),
                  endpoint_replay_conditions=160, endpoint_JPEG_bytes_and_Q_exact=True,
                  maximum_endpoint_LPIPS_replay_error=err, accepted_cells=accepted,
                  proposals=proposals, every_acceptance_exhaustively_scanned=True,
                  uniform_nearest_Q_and_saved_bytes_checked=400, uniform_scan_rows_checked=20000,
                  actual_rate_matching='passed', all_protected_hashes='passed',
                  reserved_60_sources_not_evaluated=True,
                  report_script_sha256=sha(Path(__file__)),
                  package_versions={k: version(k) for k in ['numpy', 'scipy', 'pandas', 'torch', 'torchvision', 'lpips', 'Pillow']})
    save_json(OUT/'validation_final.json', result)
    return result


def main():
    p = check_frozen()
    assert (OUT/'completed.json').exists()
    uniform, oracle = frame(OUT/'uniform_metrics.csv'), frame(OUT/'oracle_metrics.csv')
    local, summary, ut, ft, lt = numerical(uniform, oracle)
    plots(uniform, local, p)
    vi = visuals(uniform, local)
    val = validation(uniform, oracle, p)
    low = next(s for s in summary if s['kind']=='local_vs_scalar_measured' and s['target_bpp']==RATES[0])
    lowi = next(s for s in summary if s['kind']=='local_vs_best_scalar_interpolated' and s['target_bpp']==RATES[0])
    coverage = ['| 预算 | α=0 可匹配 | α=.25 | α=.5 | α=.75 | α=1 | 五档共同严格可比 |', '|---:|---:|---:|---:|---:|---:|---:|']
    for rate in RATES:
        d = uniform[uniform.target_bpp==rate]
        ns = [int(((d.alpha==a)&(d.status=='matched')).sum()) for a in ALPHAS]
        coverage.append('| '+f'{rate:.4f}'+' | '+' | '.join(f'{n}/40' for n in ns)+f' | {common_uniform(uniform,rate).image_id.nunique()}/40 |')
    per = ['| 图 | 预算 | 起始 α | 最终平均 α | 初始 LPIPS | 局部 LPIPS | 实测改善 | 插值相对最佳统一改善 | 实际 bpp：初始→局部 | 改动格数 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _, r in local.iterrows():
        per.append(f'| {r.image_id} | {r.target_bpp:.4f} | {r.initial_alpha:g} | {r.alpha_mean:.3f} | {r.initial_lpips:.4f} | {r.lpips:.4f} | {r.improvement:+.4f} | {r.interp_improvement_vs_best_scalar:+.4f} | {r.initial_bpp:.4f}→{r.bpp:.4f} | {int(r.accepted_cells)}/{int(r.cells)} |')
    visuals_table = ['| 图 | 预算 | 全图与强度图 | 固定中心原像素 TIFF |', '|---|---:|---|---|']
    for r in vi:
        native = f'[查看](../{r["native"]})' if r['native'] else '—'
        visuals_table.append(f'| {r["image_id"]} | {r["target_bpp"]:.4f} | [查看](../{r["overview"]}) | {native} |')
    skipped = oracle[oracle.status!='matched']
    skipped_text = '无跳过条件。' if not len(skipped) else '\n'.join(f'- {r.image_id} / {r.target_bpp:.4f}: {r.reason}' for _,r in skipped.iterrows())
    examples = []
    for image_id, rate in [('0801', 1.1334), ('0805', .4541)]:
        case = local[(local.image_id == image_id) & (local.target_bpp == rate)]
        if case.empty:
            continue
        r = case.iloc[0]
        examples.append(f'- {image_id} / {rate:.4f} bpp：最佳统一alpha={r.initial_alpha:g}，整图LPIPS由{r.initial_lpips:.4f}变为{r.lpips:.4f}；实际码率由{r.initial_bpp:.4f}变为{r.bpp:.4f} bpp。共同目标插值相对最佳统一强度的改善为{r.interp_improvement_vs_best_scalar:+.4f}。[全图与强度图](../runs/step3_space/figures/{image_id}_{rate:.4f}_overview.png)')
    if lowi['lo'] is not None and lowi['lo'] > 0:
        conclusion = '在本轮既有图像与输出混合控制空间内，相同目标码率的插值复核支持局部选择具有额外收益空间；收益大小与图间差异见下表。'
    elif lowi['mean'] is not None and lowi['mean'] > 0:
        conclusion = '局部控制在部分图上有收益，但低码率的共同目标插值改善区间跨0，尚不能确认稳定的平均额外收益。应将统一强度调整的收益与局部控制的增量分开判断。'
    else:
        conclusion = '相同目标码率的插值复核尚未支持局部控制的平均额外收益；应先检查控制空间与离散码率影响。'
    text = f'''# Step3a：区域控制是否有可利用的收益空间

日期：{now()[:10]}（Asia/Shanghai）。本轮完成；范围仅为 Step3 第一项。

## 结论与证据

{conclusion}

低码率 0.4541 bpp，预选10张探索图中有效 N={low['n']}。相对每张图由GT选出的最佳统一强度，局部搜索的实测整图LPIPS改善为 **{stext(low)}**；在同一目标bpp进行线性插值，并重新选取各图最佳统一强度后，改善为 **{stext(lowi)}**。

低码率插值复核后有 **{lowi['positive']}/{lowi['n']}** 张图改善，改善中位数为 **{lowi['median']:+.4f}**。平均值与中位数应一起看，避免少数大收益样本主导解释。

**这是GT辅助、复用探索图上的控制空间诊断，不是LR引导有效性的证据，也不是独立测试。** 实测改善非负是保留初始解并只接受改进的搜索设计所保证的；应重点看改善幅度、不同图的表现、码率插值复核与主观对照。Bootstrap区间只描述这些已优化图像的差异，不能消除GT搜索的乐观性。

## 思路、目的与执行

复用已有bicubic图B与ODTSR图S，构造 `Y = B + alpha * (S-B)`，再对完整Y编码JPEG并计算完整图像相对GT的LPIPS。alpha=0为B，alpha=1为S。

- 40张既有源图扫描统一alpha=0/0.25/0.5/0.75/1，两档预算0.4541/1.1334 bpp，共400条预算结果、20,000条全Q扫描记录。
- 在25张旧探索图内，按每类原pilot＋最小ID非pilot探索图预选10张：{', '.join(p['oracle_ids'])}。没有按本轮效果、匹配成功或错误大小挑图。
- 每图从GT选择的最佳可行统一强度出发，以256×256 HR网格（含右下不完整边缘）调整区域alpha至0/0.5/1。原起点若为0.25/0.75，未改动网格仍保留该值，保证初始解包含在候选空间。
- 按seed=20261027+整数图像ID固定随机顺序进行一轮坐标搜索，两档预算使用相同网格顺序；强度图用sigma=16 HR像素Gaussian平滑，nearest边界、truncate=3。每个区域比较所有候选，仅接受整图LPIPS降低超过1e-5的修改。
- 每次候选都重新编码整图。快速Q候选用于筛选；任何拟接受改进均完整扫描Q=1..100并重新评分。最终输出也完整扫描复核。未接受候选可能存在搜索遗漏，因此结果不是全局最优上界。
- 本轮复用了已生成的S；没有改变Diffusion、训练控制器或减少SR推理计算。GPU 1在启动时空闲，本轮用于LPIPS。剩余60对图像未评估。

## 同码率与指标协议

JPEG保持Pillow {p['jpeg']['pillow']} / libjpeg {p['jpeg']['libjpeg']}、4:4:4、optimize=False、progressive=False；bpp包含实际文件头。LPIPS为Alex v0.1，RGB映射[-1,1]、eval float32、整图原尺寸。全图LPIPS不是patch分数均值。

每张输出在Q=1..100中按实际字节寻找最接近预算的Q，Q选择不用LPIPS。候选与B锚点各自目标误差≤2%，双方码率差≤目标的2%。局部搜索还要求相对固定初始统一图的码率差≤2%。五档统一强度的共同曲线进一步要求该图五档实际bpp的最大差≤2%。

补充结果以目标两侧最近的实际编码点，在**bpp轴上线性插值LPIPS**；不做外推，不将插值值当成实际编码所得图像。该复核用于识别整数Q及2%匹配余量带来的影响，仍有插值近似误差。

{chr(10).join(coverage)}

不同预算的有效图集可能不同，不能直接用两档均值之差解释纯码率效应。所有未匹配结果与原因仍保留。

## 统一强度：是否只需整图减弱

{ut}

[统一强度曲线](../runs/step3_space/figures/uniform_strength.png) · [PDF](../runs/step3_space/figures/uniform_strength.pdf)

下面仅用原25张探索图的共同有效子集选一个预算对应的固定alpha，再在原15张已看过的诊断图共同子集上报告；这仍不是独立泛化结果。

{ft}

## GT辅助区域选择：是否超过每图最佳统一强度

{lt}

实测列对比本次搜索起点，即可严格匹配的五个统一强度中LPIPS最小者。插值列重新在所有可插值的五档统一强度中选最优，比较更严格；两列的统一强度参照可能不同。局部图由实测目标搜索产生，没有按插值结果重新优化。

[逐图收益](../runs/step3_space/figures/oracle_gains.png) · [PDF](../runs/step3_space/figures/oracle_gains.pdf)

{chr(10).join(per)}

跳过情况：{skipped_text}

下面两例用于事后解释结果，全部预选图均进入上述统计与下方展示，没有据此挑选评价样本：

{chr(10).join(examples)}

0801的中码率强度图在顶部背景与下部部分石面之间形成明显差异；0805的低码率强度图大部分仍接近初始统一值。应结合码率复核判断这些空间变化有没有净收益，不能仅凭强度图“看起来合理”认定引导有效。

## 全部预选图的主观对照

全图定位图展示GT、JPEG(B)、JPEG(S)、JPEG(最佳统一强度)、JPEG(局部控制)及alpha图；低码率额外提供固定几何中心512×512原像素无压缩TIFF。中心ROI预先按位置确定，不保证覆盖最明显变化，不能用它代替整图判断。定位图可能包含不可严格匹配的B/S端点，实际Q和bpp均标明；数值配对只按协议使用可比结果。

{chr(10).join(visuals_table)}

## 本轮能说明与不能说明的事

- GT辅助空间控制能否改善整图压缩后LPIPS，是本轮检验的对象；对LR预测控制、未知图像泛化、生成阶段控制、计算节省均不作结论。
- GT用于选择每图强度和区域修改，结果具有优化选择偏差；10张图与两档预算是开发诊断，不能宣称方法有效率或独立显著性。
- 插值仍是近似；局部搜索只有一个起点和一轮，失败也不能排除更大控制空间的潜力。
- 采用LPIPS符合当前研究重点；本轮没有用PSNR来选方案。指标改善仍需对照GT检查真实结构、伪纹理和过度平滑，不能称为已经完成人类盲评。

## 验证、文件与复现

- 160条B/S端点条件重放：Q与JPEG字节完全一致；LPIPS最大差={val['maximum_endpoint_LPIPS_replay_error']:.3g}。
- 400条统一强度结果；20个预选区域搜索条件，其中{val['oracle_matched']}个有效；共{val['proposals']}个区域候选，{val['accepted_cells']}次接受修改，全部通过完整Q扫描及码率门槛检查。
- 输入图像、Step1/Step2脚本与报告哈希保持不变；合成检查覆盖端点一致性、常量强度图、边缘区域和平滑范围。
- 协议：[step3_space_protocol.json](../configs/step3_space_protocol.json)。数值：[统一强度](../runs/step3_space/uniform_metrics.csv)、[区域结果](../runs/step3_space/oracle_metrics.csv)、[配对与插值](../runs/step3_space/oracle_comparisons.csv)、[汇总](../runs/step3_space/summary.csv)、[最终验证](../runs/step3_space/validation_final.json)。
- 每图Q扫描、完整输出PNG/JPEG、alpha图与搜索轨迹位于 `runs/step3_space/oracle/图像ID/预算/`。全部运行日志：`runs/step3_space/run.log`。

```bash
cd /mnt/hdd0/xjy/odtsr_jpeg_round1
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python scripts/step3_space.py all
/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python scripts/step3_space_report.py
```
'''
    REPORT.write_text(text)
    print('REPORT', REPORT, '\nVALIDATION', json.dumps(val, ensure_ascii=False))


if __name__ == '__main__':
    main()
