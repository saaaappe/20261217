"""Finalize matched CPU quant-input ablation; never use reserved test images."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import ROOT,RUN,RATES,ALPHAS,manifest,rgb,tensor,now,save_json,sha
from diagnose_student_fit import fit_metrics
from quant_input_ablation import OUT,PROTOCOL,QuantController,load_scaler,standardized

ASSET=ROOT/'reports/quant_input_ablation_v1_assets'
REPORT=ROOT/'reports/Step1_量化响应输入对照实验报告.md'


def csv_write(path,rows):
    keys=sorted({k for r in rows for k in r})
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    ASSET.mkdir(parents=True,exist_ok=True)
    p=json.loads(PROTOCOL.read_text());assert (OUT/'training_complete.json').exists()
    old=json.loads((ROOT/'runs/teacher_diagnostic_v1/metrics.json').read_text())
    lookup={}
    for r in old:
        method=None
        if r['method']=='uniform_1':method='original_ODTSR'
        if r['method']==('uniform_0.5' if r['target']==RATES[0] else 'uniform_0.75'):method='fixed_alpha'
        if method:lookup[r['id'],r['target'],method]=dict(r,method=method)
    histories={};completion={};models={};allmetrics=[]
    for arm in p['arms']:
        completion[arm]=json.loads((OUT/arm/'complete.json').read_text())
        epoch=completion[arm]['best_epoch']
        metrics=json.loads((OUT/arm/f'dev/epoch_{epoch:03d}/metrics.json').read_text())
        for r in metrics:
            method=arm if r['method']=='regional' else arm+'_mean'
            lookup[r['id'],r['target'],method]=dict(r,method=method);allmetrics.append(dict(r,arm=arm))
        histories[arm]=[json.loads(s) for s in (OUT/arm/'history.jsonl').read_text().splitlines() if s]
        model=QuantController().eval();state=torch.load(OUT/arm/'best.pt',map_location='cpu',weights_only=False)
        assert state['protocol_sha256']==sha(PROTOCOL) and state['scaler_sha256']==sha(OUT/'scaler.json')
        model.load_state_dict(state['model']);models[arm]=model
    fit=[];scaler=load_scaler()
    for row in manifest():
        lr=tensor(rgb(ROOT/row['lr']))[None];features=standardized(row,scaler)
        with np.load(RUN/f"labels/{row['id']}.npz") as z:cost=z['costs'];area=z['areas']
        target=torch.softmax(-(torch.from_numpy(cost)-torch.from_numpy(cost).amin(1,keepdim=True))/.02,1).numpy()
        for arm,model in models.items():
            for ri,rate in enumerate(RATES):
                logits,alpha=model(lr,rate,features[ri][None],arm=='rgb_budget_quant')
                fit.append(dict(id=row['id'],split=row['split'],target=rate,arm=arm,**fit_metrics(logits.softmax(1)[0].numpy(),target[ri],cost[ri],area)))
    fit_summary=[]
    for arm in p['arms']:
        for split in ['train','dev']:
            for rate in RATES:
                group=[r for r in fit if r['arm']==arm and r['split']==split and r['target']==rate]
                fit_summary.append(dict(arm=arm,split=split,target=rate,n=len(group),**{k:float(np.mean([r[k] for r in group])) for k in ['teacher_entropy','cross_entropy','kl','alpha_mae','centered_alpha_rmse']}))
    ids=[r['id'] for r in manifest() if r['split']=='dev'];pairs=[];means=[]
    methods=['original_ODTSR','fixed_alpha','rgb_budget_mean','rgb_budget','rgb_budget_quant_mean','rgb_budget_quant']
    for rate in RATES:
        for method in methods:
            values=[lookup[i,rate,method]['interp_lpips'] for i in ids]
            valid=[v for v in values if v is not None]
            means.append(dict(target=rate,method=method,n=len(valid),mean_lpips=float(np.mean(valid)) if valid else None,missing=len(values)-len(valid)))
        for method,baseline in [('rgb_budget_quant','rgb_budget'),('rgb_budget_quant','rgb_budget_quant_mean'),('rgb_budget','rgb_budget_mean'),('rgb_budget_quant','fixed_alpha')]:
            gains=[];strict=[];paired_ids=[]
            for ident in ids:
                a,b=lookup[ident,rate,method],lookup[ident,rate,baseline]
                if a['interp_lpips'] is not None and b['interp_lpips'] is not None:
                    gains.append(b['interp_lpips']-a['interp_lpips']);paired_ids.append(ident)
                if a['relative_error']<=.02 and b['relative_error']<=.02 and abs(a['bpp']-b['bpp'])/rate<=.02:strict.append(b['lpips']-a['lpips'])
            a=np.array(gains);rng=np.random.default_rng(20261109)
            interval=np.quantile(a[rng.integers(0,len(a),(5000,len(a)))].mean(1),[.025,.975]) if len(a) else [None,None]
            pairs.append(dict(target=rate,method=method,baseline=baseline,n=len(a),mean_gain=float(a.mean()) if len(a) else None,
                              median_gain=float(np.median(a)) if len(a) else None,lo=float(interval[0]) if len(a) else None,hi=float(interval[1]) if len(a) else None,
                              improved=int((a>1e-5).sum()),n_strict=len(strict),strict_gain=float(np.mean(strict)) if strict else None,ids=paired_ids))
    save_json(ASSET/'summary.json',dict(created=now(),arms=completion,means=means,pairs=pairs,fit=fit_summary,initialization=json.loads((OUT/'initialization.json').read_text())))
    csv_write(ASSET/'fit_per_source.csv',fit);csv_write(ASSET/'fit_summary.csv',fit_summary);csv_write(ASSET/'quality_summary.csv',means);csv_write(ASSET/'quality_pairs.csv',pairs)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,rate in zip(axes,RATES):
        for arm,label in [('rgb_budget','RGB + budget'),('rgb_budget_quant','RGB + budget + quant')]:
            h=[r for r in histories[arm] if r['val']]
            ax.plot([r['epoch'] for r in h],[r['val']['by_rate'][str(rate)] for r in h],'o-',label=label)
        ax.set(title=f'{rate} bpp, dev N=80',xlabel='Epoch',ylabel='Whole-image LPIPS at target bpp');ax.legend();ax.grid(alpha=.2)
    fig.savefig(ASSET/'dev_curves.png',dpi=180);fig.savefig(ASSET/'dev_curves.pdf');plt.close(fig)
    names=dict(original_ODTSR='原始ODTSR',fixed_alpha='固定α',rgb_budget_mean='RGB组预测统一α',rgb_budget='RGB组区域控制',rgb_budget_quant_mean='量化组预测统一α',rgb_budget_quant='量化组区域控制')
    table='| 方法 | 0.4541 bpp LPIPS↓ | 1.1334 bpp LPIPS↓ |\n|---|---:|---:|\n'
    for method in methods:
        vals=[next(r for r in means if r['target']==rate and r['method']==method) for rate in RATES]
        table+='| '+names[method]+' | '+' | '.join(f"{v['mean_lpips']:.6f} (N={v['n']})" if v['mean_lpips'] is not None else '无有效结果' for v in vals)+' |\n'
    pairtable='| bpp | 方法 vs 参照 | LPIPS改善均值 [描述性95%区间] | 改善图数 | 严格实测N / 改善 |\n|---:|---|---:|---:|---:|\n'
    facts=[]
    for r in pairs:
        if r['n']:
            strict=f"{r['strict_gain']:+.6f}" if r['strict_gain'] is not None else '不可比'
            pairtable+=f"| {r['target']} | {names[r['method']]} vs {names[r['baseline']]} | {r['mean_gain']:+.6f} [{r['lo']:+.6f}, {r['hi']:+.6f}] | {r['improved']}/{r['n']} | {r['n_strict']} / {strict} |\n"
        if r['method']=='rgb_budget_quant' and r['baseline']=='rgb_budget':
            facts.append(f"- {r['target']} bpp：加入量化响应相对匹配RGB基线，LPIPS平均改善 {r['mean_gain']:+.6f}，描述性区间 [{r['lo']:+.6f}, {r['hi']:+.6f}]，{r['improved']}/{r['n']}图改善。")
    fittable='| 组别 | 数据 | bpp | KL↓ | α MAE↓ | 中心化空间RMSE↓ |\n|---|---|---:|---:|---:|---:|\n'
    for s in fit_summary:fittable+=f"| {names[s['arm']]} | {s['split']} ({s['n']}) | {s['target']} | {s['kl']:.6f} | {s['alpha_mae']:.6f} | {s['centered_alpha_rmse']:.6f} |\n"
    checks='\n'.join(f"- {names[a]}：最佳epoch {completion[a]['best_epoch']}，实际训练至epoch {completion[a]['epochs_completed']}，早停={completion[a]['early_stopped']}。" for a in p['arms'])
    text=f'''# Step1：量化响应输入的匹配对照实验

报告时间：{now()}。本轮使用CPU FP32重新训练两组匹配控制器；不训练ODTSR、不新增SR、不使用DIV2K-valid保留测试图。所有效果数字是开发结果，尚不能作为独立测试结论。

## 主要结果

{chr(10).join(facts)}

这里“改善”为参照LPIPS减量化组LPIPS，正值越好。结论还应结合量化组与其预测统一α的对照：仅超过RGB组不自动证明区域分配超过统一强度。

## 设计与公平性

- 冻结原720/80源图划分、原始软教师代价、两档预算、softmax温度0.02、交叉熵+0.01TV和优化器参数。只改变是否提供量化响应。
- 两组都采用12输入通道的同结构CNN、相同初始权重和每轮样本顺序；RGB组将8个量化通道置零。相同参数量、训练种子和初始化指纹见[初始化审计](../runs/quant_input_ablation_v1/initialization.json)。这是新的匹配CPU基线，旧GPU控制器仅作背景，不作为输入消融的因果对照。
- 所有训练与验证使用float32，无autocast或低精度替代。CPU与GPU不能保证完全相同训练轨迹；两组均在CPU下运行以避免后端混杂。
- 最大30epoch，每2epoch以全部80开发图的整图真实JPEG目标bpp插值LPIPS选模，改善阈值1e-4；连续3次检查无改善早停。两组采用同一规则，不使用保留测试图选参数。

{checks}

## 量化响应从哪里来

输入仅依赖LR、目标预算，以及bicubic基底自身的JPEG扫描。每图从B侧Q=1..100的实际字节码率中选最近预算的代理Q，不使用SR匹配Q。已有B侧曲线可复用；每个选择的实际编码字节重新核对，固定首图额外独立重算全部100个Q验证。

每个256HR区域使用亮度浮点正交DCT及实际Pillow亮度量化表，提取8通道：对数量化归一幅值、AC归零能量比、取整边界平均距离、近边界比例、低/中/高频log量化MSE、AC能量有效性。小于0.25² DN²的平均AC能量不计算比例，比例置0并以有效性标记区分。边缘复制补齐8×8块，保留不完整区域。

只在720张训练图上估计标准化均值/方差，各图/预算等权、图内按面积；标准差下限0.05、标准化裁至[-5,5]。特征网格复制到LR输入空间后随RGB送入同一个CNN。浮点量化响应是代理，不声称精确复现libjpeg整数系数。

## 最终开发质量

{table}

{pairtable}

最近整数Q的实测结果另按双方目标误差≤2%、双方码率差≤目标2%配对；不同配对有效图集不同，不混用排名。插值分数来自真实JPEG两侧码率点，不是一张实际可传输JPEG。所有Q按字节选取，不看LPIPS选Q。

![开发曲线](quant_input_ablation_v1_assets/dev_curves.png)

## 教师拟合与泛化

使用各组最佳检查点静态复评全部训练/开发图；KL为扣除教师熵后的分布误差，α误差为强度单位。

{fittable}

## 解释边界

这是单次匹配初始化、反复使用开发集选模的实验。5000次源图配对bootstrap仅描述当前开发图差异，未覆盖训练种子、选模或多重比较，不当作独立显著性。量化响应是LR的派生表示；改善（若有）支持该表示在当前训练设置下有用，不等于增加了新的外部观测，也不证明原失败只有一个原因。

当前链路仍完整生成ODTSR后混合，没有区域跳过执行和计算节省的证据。特征提取也有额外计算成本，本轮不把训练/验证墙钟当作部署时延。

## 产物

- [冻结协议](../configs/quant_input_ablation_v1.json)、[特征检查](../runs/quant_input_ablation_v1/feature_sanity.json)、[冒烟检查](../runs/quant_input_ablation_v1/smoke.json)
- [汇总JSON](quant_input_ablation_v1_assets/summary.json)、[开发质量CSV](quant_input_ablation_v1_assets/quality_summary.csv)、[配对CSV](quant_input_ablation_v1_assets/quality_pairs.csv)、[拟合CSV](quant_input_ablation_v1_assets/fit_summary.csv)
- [RGB组最佳权重](../runs/quant_input_ablation_v1/rgb_budget/best.pt)、[量化组最佳权重](../runs/quant_input_ablation_v1/rgb_budget_quant/best.pt)
- [训练完成记录](../runs/quant_input_ablation_v1/training_complete.json)、[运行脚本](../scripts/quant_input_ablation.py)、[报告脚本](../scripts/report_quant_input_ablation.py)
- 实时日志 `runs/quant_input_ablation_v1/run.log`；状态 `runs/quant_input_ablation_v1/status.json`；各组逐轮历史和开发逐图指标保留在其目录。
'''
    REPORT.write_text(text)
    # Ensure the automatic report is concrete and all local links resolve.
    import re
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if target.startswith(('http:','https:','#')):continue
        path=REPORT.parent/target
        assert path.exists(),target
    save_json(OUT/'complete.json',dict(time=now(),report=str(REPORT.relative_to(ROOT)),weights_original_unchanged=True))
    print('QUANT_ABLATION_REPORT_COMPLETE',REPORT,flush=True)


if __name__=='__main__':main()
