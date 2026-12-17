"""Plot the quant-response CNN RD evaluation in the original Step1 style."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *

OUT=ROOT/'runs/quant_rd_v1'
ASSET=ROOT/'reports/quant_rd_v1_assets'
REPORT=ROOT/'reports/Step1_量化响应CNN_bpp曲线报告.md'


def main():
    ASSET.mkdir(parents=True,exist_ok=True)
    p=json.loads((ROOT/'configs/quant_rd_v1.json').read_text())
    complete=json.loads((OUT/'completion.json').read_text())
    assert complete['sources']==80 and complete['records']==1280 and not complete['changed']
    data=json.loads((OUT/'metrics.json').read_text())
    keys={(r['id'],r['target'],r['method']):r for r in data}
    methods=['ODTSR','ODTSR+CNN+Quant'];rates=p['targets_bpp']
    assert set(keys)=={(i,r,m) for i in p['source_ids'] for r in rates for m in methods}
    ids=[i for i in p['source_ids'] if all(keys[i,r,m]['interp_lpips'] is not None for r in rates for m in methods)]
    assert ids
    previous=json.loads((ROOT/'runs/step1_rd_v1/metrics.json').read_text())
    for r in previous:
        if r['method']=='ODTSR':assert r['interp_lpips']==keys[r['id'],r['target'],'ODTSR']['interp_lpips']
    draws=np.random.default_rng(20261116).integers(0,len(ids),(5000,len(ids)))
    summary=[];pairs=[]
    for rate in rates:
        baseline=np.array([keys[i,rate,methods[0]]['interp_lpips'] for i in ids])
        quant=np.array([keys[i,rate,methods[1]]['interp_lpips'] for i in ids])
        gain=baseline-quant;lo,hi=np.quantile(gain[draws].mean(1),[.025,.975]);strict=[]
        for i in ids:
            a,b=[keys[i,rate,m] for m in methods]
            valid=a['relative_error']<=.02 and b['relative_error']<=.02 and abs(a['bpp']-b['bpp'])/rate<=.02
            if valid:strict.append(a['lpips']-b['lpips'])
            pairs.append(dict(id=i,target=rate,odtsr=a['interp_lpips'],quant=b['interp_lpips'],gain=a['interp_lpips']-b['interp_lpips'],strict=valid))
        summary.append(dict(target_bpp=rate,n=len(ids),odtsr_lpips=float(baseline.mean()),quant_lpips=float(quant.mean()),
                       gain=float(gain.mean()),gain_ci_low=float(lo),gain_ci_high=float(hi),wins=int((gain>0).sum()),
                       strict_n=len(strict),strict_gain=float(np.mean(strict)) if strict else None))
    for name,rows in [('curve_summary.csv',summary),('per_source_gains.csv',pairs)]:
        with (ASSET/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    anchors=json.loads((OUT/'anchor_replay.json').read_text())
    assert len(anchors)==160 and all(r['features_recomputed_exactly'] for r in anchors)
    audit=dict(common_sources=len(ids),checkpoint_epoch=14,checkpoint_sha256=sha(ROOT/p['checkpoint']),
               scaler_sha256=sha(ROOT/'runs/quant_input_ablation_v1/scaler.json'),
               max_anchor_difference=max(r['absolute_interp_difference'] for r in anchors),
               standard_lpips_difference=complete['standard_equivalence_max'],baseline_identical_to_previous_rd=True)
    save_json(ASSET/'summary.json',dict(created=now(),summary=summary,audit=audit))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
    x=np.array(rates);blue='#326b9b';red='#c44e52'
    def rd(ax):
        ax.plot(x,[r['odtsr_lpips'] for r in summary],'o-',color=blue,label='ODTSR',lw=2,ms=5)
        ax.plot(x,[r['quant_lpips'] for r in summary],'s-',color=red,label='ODTSR+CNN+Quant',lw=2,ms=5)
        ax.set(xlabel='Target JPEG rate (bpp)',ylabel='LPIPS↓')
        ax.set_xticks([.4541,.65,.85,1.05,1.1334]);ax.tick_params(axis='x',labelsize=9);ax.grid(alpha=.2);ax.legend(frameon=False)
    def improvement(ax):
        ax.plot(x,[r['gain'] for r in summary],'o-',color=red,lw=2,ms=5)
        ax.fill_between(x,[r['gain_ci_low'] for r in summary],[r['gain_ci_high'] for r in summary],color=red,alpha=.16,label='Pointwise descriptive 95% interval')
        ax.axhline(0,color='gray',ls='--',lw=1)
        ax.set(xlabel='Target JPEG rate (bpp)',ylabel='LPIPS(ODTSR) - LPIPS(ODTSR+CNN+Quant)',title='Paired quality gain (positive is better)')
        ax.set_xticks([.4541,.65,.85,1.05,1.1334]);ax.tick_params(axis='x',labelsize=9);ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
    for stem,draw in [('bpp_lpips',rd),('bpp_lpips_gain',improvement)]:
        fig,ax=plt.subplots(figsize=(6.5,4.5),layout='constrained');draw(ax)
        for ext in ['png','pdf','svg']:fig.savefig(ASSET/f'{stem}.{ext}',dpi=220)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.5),layout='constrained');rd(axes[0]);improvement(axes[1])
    for ext in ['png','pdf','svg']:fig.savefig(ASSET/f'bpp_lpips_and_gain.{ext}',dpi=220)
    plt.close(fig)
    table='\n'.join(f"| {r['target_bpp']:.4f} | {r['odtsr_lpips']:.6f} | {r['quant_lpips']:.6f} | {r['gain']:+.6f} | {r['wins']}/{r['n']} |" for r in summary)
    REPORT.write_text(f'''# Step1：加入量化响应后 CNN 的 bpp–LPIPS 曲线

完成时间：{now()}。原量化输入匹配对照实验的最佳 epoch14 CNN，冻结权重与720张训练图估计的标准化参数，重新评估相同80张开发图、8档预算；没有重新训练或生成SR。图中 Quant 指量化响应输入，不是更换JPEG编码器。

## 曲线与结果

![bpp–LPIPS](quant_rd_v1_assets/bpp_lpips.png)

| 目标 bpp | ODTSR LPIPS↓ | ODTSR+CNN+Quant LPIPS↓ | 平均改善 | 改善图数 |
|---:|---:|---:|---:|---:|
{table}

全曲线采用两方法、八档预算共同有效的 {len(ids)} 张图，逐源图等权。横轴是共同目标bpp：每个CNN输出重新扫描JPEG Q=1..100，在实际字节码率上对包围目标的两点LPIPS插值，不外推。插值点不是一张实际JPEG的实测分数；最近整数Q的实测结果和严格2%配对记录另存于CSV/JSON。

![LPIPS改善量](quant_rd_v1_assets/bpp_lpips_gain.png)

红线为 ODTSR LPIPS 减量化CNN输出的LPIPS，浅红区域为5,000次源图配对Bootstrap逐点95%描述性区间，seed=20261116。不是同时置信带，不覆盖选模或训练种子变化。

## 输入及一致性核验

- 使用原量化组 epoch14 最佳检查点：`{p['checkpoint']}`，SHA256 `{audit['checkpoint_sha256']}`。
- 每个目标预算从 LR 的 bicubic 基底 B 的全Q实际码率曲线选最近Q，重新计算8通道量化响应；未使用GT/SR或它们的匹配Q生成输入。
- 沿用原训练集标准化，未重新拟合。新六档特征不是由两端特征插值得到。
- 两个原训练预算的重算特征与原缓存逐元素相同；160组端点LPIPS与原量化输入实验最大绝对差为 {audit['max_anchor_difference']:.10g}。
- ODTSR基线与此前无量化曲线逐图逐点一致，使用相同CPU FP32整图LPIPS；原SR不变，只有控制器输入与权重版本对应量化实验。
- 风格沿用之前主图：蓝色圆点ODTSR、红色方点控制器、无顶部标题、纵轴LPIPS↓，相同尺寸、字体与码率刻度。

## 解释边界

新增六个中间预算未参与原模型训练，属于预算插值评估；区间外未验证。这80张图参与过选模，仍是开发结果，不称为独立测试泛化结论。

此前第一轮的无量化曲线对应4通道epoch10模型，本轮是匹配量化输入实验中的12通道epoch14模型。两张图可以衔接展示总体性能，但不能把它们的差值全部归因于量化输入。量化输入的因果对照应参照同结构、同初始化的RGB组；两档预算的匹配对照已在[量化响应实验报告](Step1_量化响应输入对照实验报告.md)列出，不能由本图代替。

本轮仍在完整ODTSR输出后混合，不代表跳过生成或节省计算。

## 下载与复现

- [主图PNG](quant_rd_v1_assets/bpp_lpips.png) / [PDF](quant_rd_v1_assets/bpp_lpips.pdf) / [SVG](quant_rd_v1_assets/bpp_lpips.svg)。
- [改善量曲线](quant_rd_v1_assets/bpp_lpips_gain.png)、[双栏合图](quant_rd_v1_assets/bpp_lpips_and_gain.png)。
- [汇总CSV](quant_rd_v1_assets/curve_summary.csv)、[逐图配对CSV](quant_rd_v1_assets/per_source_gains.csv)、[汇总与审计](quant_rd_v1_assets/summary.json)。
- [冻结协议](../configs/quant_rd_v1.json)、[完整评估数据](../runs/quant_rd_v1/metrics.json)、[端点回放](../runs/quant_rd_v1/anchor_replay.json)、[日志](../runs/quant_rd_v1/run.log)。
- [评估脚本](../scripts/evaluate_quant_rd.py)、[绘图脚本](../scripts/report_quant_rd.py)。
''')
    save_json(OUT/'status.json',dict(time=now(),stage='complete',sources=80,budget_points=8,report=str(REPORT.relative_to(ROOT))))
    print(REPORT,flush=True)


if __name__=='__main__':main()
