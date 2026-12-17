"""Plot original Step1 two-method RD curves from audited multi-budget results."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *

OUT=ROOT/'runs/step1_rd_v1'
ASSET=ROOT/'reports/step1_rd_v1_assets'
REPORT=ROOT/'reports/Step1_bpp_LPIPS曲线补充报告.md'


def main():
    ASSET.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/'configs/step1_rd_v1.json').read_text())
    completion=json.loads((OUT/'completion.json').read_text())
    assert completion['sources']==80 and completion['records']==1280 and not completion['changed']
    records=json.loads((OUT/'metrics.json').read_text())
    targets=protocol['targets_bpp'];ids=protocol['source_ids'];methods=['ODTSR','ODTSR+CNN']
    lookup={(r['id'],r['target'],r['method']):r for r in records}
    assert set(lookup)=={(ident,rate,method) for ident in ids for rate in targets for method in methods}
    common=[ident for ident in ids if all(lookup[ident,rate,method]['interp_lpips'] is not None for rate in targets for method in methods)]
    assert common,'No common feasible source population'
    rng=np.random.default_rng(20261116)
    draws=rng.integers(0,len(common),size=(5000,len(common)))
    summary=[];paired=[]
    for rate in targets:
        arrays={method:np.array([lookup[ident,rate,method]['interp_lpips'] for ident in common]) for method in methods}
        gain=arrays['ODTSR']-arrays['ODTSR+CNN']
        ci=np.quantile(gain[draws].mean(1),[.025,.975])
        strict=[]
        for ident in common:
            a=lookup[ident,rate,'ODTSR'];b=lookup[ident,rate,'ODTSR+CNN']
            feasible=(a['relative_error']<=.02 and b['relative_error']<=.02 and abs(a['bpp']-b['bpp'])/rate<=.02)
            if feasible:strict.append(a['lpips']-b['lpips'])
            paired.append(dict(id=ident,target=rate,odtsr_lpips=a['interp_lpips'],cnn_lpips=b['interp_lpips'],
                               gain=a['interp_lpips']-b['interp_lpips'],strict=feasible,
                               measured_gain=a['lpips']-b['lpips'],odtsr_bpp=a['bpp'],cnn_bpp=b['bpp']))
        summary.append(dict(target_bpp=rate,n_common=len(common),trained_budget=rate in RATES,
                    n_feasible_at_this_rate=sum(all(lookup[i,rate,m]['interp_lpips'] is not None for m in methods) for i in ids),
                    odtsr_lpips=float(arrays['ODTSR'].mean()),cnn_lpips=float(arrays['ODTSR+CNN'].mean()),
                    gain=float(gain.mean()),gain_ci_low=float(ci[0]),gain_ci_high=float(ci[1]),
                    median_gain=float(np.median(gain)),wins=int((gain>0).sum()),
                    strict_n=len(strict),strict_measured_gain=float(np.mean(strict)) if strict else None,
                    mean_actual_odtsr_bpp=float(np.mean([lookup[i,rate,'ODTSR']['bpp'] for i in common])),
                    mean_actual_cnn_bpp=float(np.mean([lookup[i,rate,'ODTSR+CNN']['bpp'] for i in common]))))
    anchors=json.loads((OUT/'anchor_replay.json').read_text())
    anchor_means=[]
    for rate in RATES:
        for method in methods:
            group=[r for r in anchors if r['target']==rate and r['method']==method and r['id'] in common]
            anchor_means.append(dict(target=rate,method=method,old_gpu_mean=float(np.mean([r['old_interp_lpips'] for r in group])),
                     new_cpu_mean=float(np.mean([r['new_interp_lpips'] for r in group])),
                     mean_difference=float(np.mean([r['new_interp_lpips']-r['old_interp_lpips'] for r in group])),
                     max_abs_source_difference=max(r['absolute_interp_difference'] for r in group)))
    audit=dict(time=now(),n_common=len(common),omitted_source_ids=[i for i in ids if i not in common],
              metrics_sha256=sha(OUT/'metrics.json'),checkpoint_sha256=sha(RUN/'checkpoints/best.pt'),
              max_cached_standard_difference=completion['standard_equivalence_max'],
              max_anchor_alpha_cpu_gpu_difference=max(r.get('max_abs_alpha_difference',0) for r in anchors),
              max_source_anchor_score_difference=max(r['absolute_interp_difference'] for r in anchors if r['absolute_interp_difference'] is not None),
              anchors=anchor_means,
              nonmonotonic_curve_records=sum(not r['rate_monotonic'] for r in records),
              protected_inputs_verified=completion['protected_inputs_verified'],
              bootstrap='5000 source-paired draws, seed20261116; pointwise descriptive dev intervals, no simultaneous/selection/multiseed correction')
    save_json(ASSET/'summary.json',dict(summary=summary,audit=audit))
    for filename,data in [('curve_summary.csv',summary),('per_source_gains.csv',paired),('anchor_replay_summary.csv',anchor_means)]:
        with (ASSET/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
    x=np.array(targets);blue='#326b9b';red='#c44e52'
    def rd(ax):
        ax.plot(x,[r['odtsr_lpips'] for r in summary],'o-',color=blue,label='ODTSR',lw=2,ms=5)
        ax.plot(x,[r['cnn_lpips'] for r in summary],'s-',color=red,label='ODTSR+CNN',lw=2,ms=5)
        ax.set(xlabel='Target JPEG rate (bpp)',ylabel='LPIPS↓')
        ax.set_xticks([.4541,.65,.85,1.05,1.1334]);ax.tick_params(axis='x',labelsize=9)
        ax.grid(alpha=.2);ax.legend(frameon=False)
    def gains(ax):
        g=np.array([r['gain'] for r in summary]);lo=np.array([r['gain_ci_low'] for r in summary]);hi=np.array([r['gain_ci_high'] for r in summary])
        ax.plot(x,g,'o-',color=red,lw=2,ms=5)
        ax.fill_between(x,lo,hi,color=red,alpha=.16,label='Pointwise descriptive 95% interval')
        ax.axhline(0,color='gray',ls='--',lw=1)
        ax.set(xlabel='Target JPEG rate (bpp)',ylabel='LPIPS(ODTSR) - LPIPS(ODTSR+CNN)',title='Paired quality gain (positive is better)')
        ax.set_xticks([.4541,.65,.85,1.05,1.1334]);ax.tick_params(axis='x',labelsize=9)
        ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
    for stem,draw in [('bpp_lpips',rd),('bpp_lpips_gain',gains)]:
        fig,ax=plt.subplots(figsize=(6.5,4.5),layout='constrained');draw(ax)
        for ext in ['png','pdf','svg']:fig.savefig(ASSET/f'{stem}.{ext}',dpi=220)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.5),layout='constrained');rd(axes[0]);gains(axes[1])
    for ext in ['png','pdf','svg']:fig.savefig(ASSET/f'bpp_lpips_and_gain.{ext}',dpi=220)
    plt.close(fig)
    table='\n'.join(f"| {r['target_bpp']:.4f} | {r['odtsr_lpips']:.6f} | {r['cnn_lpips']:.6f} | {r['gain']:+.6f} | {r['wins']}/{r['n_common']} |" for r in summary)
    anchor_table='\n'.join(f"| {r['target']:.4f} | {r['method']} | {r['old_gpu_mean']:.6f} | {r['new_cpu_mean']:.6f} | {r['mean_difference']:+.6f} |" for r in anchor_means)
    strict_table='\n'.join(f"| {r['target_bpp']:.4f} | {r['mean_actual_odtsr_bpp']:.6f} | {r['mean_actual_cnn_bpp']:.6f} | {r['strict_n']} | {r['strict_measured_gain']:+.6f} |" if r['strict_measured_gain'] is not None else f"| {r['target_bpp']:.4f} | — | — | 0 | — |" for r in summary)
    min_gain=min(r['gain'] for r in summary);max_gain=max(r['gain'] for r in summary)
    text=f'''# Step1：ODTSR / ODTSR+CNN 的 bpp–LPIPS 曲线补充

完成时间：{now()}。本轮回应 `20261111_汇报后总结.md` 写作部分的多码率曲线需求，仅补充原始 Step1 第一轮结果。

## 本轮能画什么

原来两个点只能呈现两档对照。现在使用同一个冻结 CNN 在 **8 个预算**上重新推理并完整 JPEG 编码评估，得到 0.4541–1.1334 bpp 区间的 bpp–LPIPS 曲线与改善量曲线。图中只保留 **ODTSR / ODTSR+CNN**。

本轮未重新训练、未生成新的 ODTSR 输出，也没有换用后续量化输入模型或 Transformer。两种方法均用同一 CPU FP32 LPIPS 后端评价。

CNN 只在 0.4541/1.1334 两档预算上训练。虽然连续 log-bpp 输入允许其他值，**新增六档是冻结模型的预算插值评估，不是这些码率上已经训练过的结果**。区间外的更低或更高预算尚未由这张曲线验证。

## bpp–LPIPS 曲线

![两种方法的多码率曲线](step1_rd_v1_assets/bpp_lpips.png)

图中每个标记对应一个实际补评预算；标记之间仅直线连接以便阅读，没有用两端旧结果拟合中间值。每个源图在各预算下都重新预测 α，随后对完整图像扫描整数 JPEG Q=1..100，根据目标两侧的真实 bpp 对标准整图 LPIPS 做线性插值，不外推。

横轴因此是**共同目标 bpp**，各点的插值分数并非某一张实际 JPEG 的分数。实际最近 Q 的 bpp 与严格配对结果另列。保持相同图集能避免不同码率混入不同难度源图造成均值变化。

| 目标 bpp | ODTSR LPIPS↓ | ODTSR+CNN LPIPS↓ | 改善量：前者−后者 | 改善图数 |
|---:|---:|---:|---:|---:|
{table}

全部曲线共用 **{len(common)} 张**原冻结开发图；两种方法与全部预算取可插值图像的交集。未纳入源图为 `{audit['omitted_source_ids']}`。

## 改善量曲线

![相同目标码率下的配对LPIPS改善](step1_rd_v1_assets/bpp_lpips_gain.png)

定义改善为 `LPIPS(JPEG(ODTSR),GT) − LPIPS(JPEG(ODTSR+CNN),GT)`，正值代表 CNN 输出控制更好；这与“同一方法压缩后减压缩前”的压缩损失 ΔLPIPS 是不同的差值。

八个预算的平均改善范围为 **{min_gain:+.6f} 至 {max_gain:+.6f}**。阴影为源图配对 bootstrap 5,000 次、seed=20261116 的逐点描述性95%区间；没有做同时置信带、训练选模、多种子或多重比较校正。这里使用了参与过选模的开发图，不能直接称为独立测试显著性。

## 最近整数 Q 的实际 JPEG 复核

| 目标 bpp | ODTSR 实际 bpp均值 | ODTSR+CNN 实际 bpp均值 | 严格配对 N | 严格实测平均改善 |
|---:|---:|---:|---:|---:|
{strict_table}

实际 bpp 包含文件头。每张候选的 Q 按字节选择，不看 LPIPS；严格配对要求双方相对目标误差≤2%，且双方码率差≤目标的2%。严格集合随预算变化，表中均值不可当作固定共同图集曲线；主图使用上面的固定交集插值口径。

## 与原来两档数字的衔接

| bpp | 方法 | 原 GPU 表格 | 本轮 CPU 复评 | 均值差：本轮−原来 |
|---:|---|---:|---:|---:|
{anchor_table}

本轮统一在 CPU 重新运行 CNN 和 LPIPS。没有用旧 GPU 数值替换端点以强行让曲线穿过旧表。原始报告保持原值；这张多点图及其表格使用统一 CPU 复评结果。逐图端点 LPIPS 最大差为 {audit['max_source_anchor_score_difference']:.8f}，α 网格最大差为 {audit['max_anchor_alpha_cpu_gpu_difference']:.8f}，完整对照见原始记录。

## 可复现性与写作边界

- 原始 epoch10 检查点 SHA256：`{audit['checkpoint_sha256']}`，始终固定，不按新增码率结果重选模型。
- 原720/80源图划分及80张开发图保持一致，DIV2K-valid 保留图未评价。
- JPEG 沿用 Pillow {protocol['jpeg']['pillow']} / libjpeg {protocol['jpeg']['libjpeg']}，4:4:4、optimize=False、progressive=False，256HR格、sigma16平滑。
- {audit['protected_inputs_verified']} 个受保护模型、代码和输入哈希在补评前后相符；缓存GT特征与标准 LPIPS 直接调用最大差为 {audit['max_cached_standard_difference']:.10g}。
- 完整 Q 曲线中非单调记录数为 {audit['nonmonotonic_curve_records']}，匹配按穷举结果执行，没有依赖 Q 单调性作最终选择。
- 当前控制是在完整 ODTSR 输出后做混合，曲线不代表减少了生成计算量，也不构成区域控制优于统一强度的消融证据。

这张图可作为“原始 Step1 冻结模型在开发集、训练预算区间内的多码率补充评估”。用于论文主结果时，应冻结模型与预算点后补独立测试，并按论文主张补多种子、强对照和其他质量指标。若要覆盖区间外码率，需另行验证条件分布外推，必要时增加训练预算，而不是沿图延长曲线。

## 文件

- [主图 PNG](step1_rd_v1_assets/bpp_lpips.png) / [PDF](step1_rd_v1_assets/bpp_lpips.pdf) / [SVG](step1_rd_v1_assets/bpp_lpips.svg)。
- [改善图 PNG](step1_rd_v1_assets/bpp_lpips_gain.png) / [PDF](step1_rd_v1_assets/bpp_lpips_gain.pdf)。
- [双栏合图](step1_rd_v1_assets/bpp_lpips_and_gain.png)。
- [曲线数据 CSV](step1_rd_v1_assets/curve_summary.csv)、[逐图配对 CSV](step1_rd_v1_assets/per_source_gains.csv)、[汇总与审计](step1_rd_v1_assets/summary.json)。
- [冻结协议](../configs/step1_rd_v1.json)、[逐图逐点原始测量](../runs/step1_rd_v1/metrics.json)、[完成记录](../runs/step1_rd_v1/completion.json)、[端点回放记录](../runs/step1_rd_v1/anchor_replay.json)。
- [评估脚本](../scripts/evaluate_step1_rd.py)、[绘图脚本](../scripts/report_step1_rd.py)。
'''
    REPORT.write_text(text)
    import re
    for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
        assert (REPORT.parent/link).exists(),link
    save_json(OUT/'report_complete.json',dict(time=now(),report=str(REPORT.relative_to(ROOT)),n_common=len(common),budget_points=len(targets)))
    save_json(OUT/'status.json',dict(time=now(),stage='complete',report=str(REPORT.relative_to(ROOT)),sources=80,budget_points=len(targets)))
    print(REPORT,flush=True)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
