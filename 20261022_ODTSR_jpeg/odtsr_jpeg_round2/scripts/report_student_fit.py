"""Explain soft supervision and report frozen train/dev student-fit checks."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, RUN, RATES, now, save_json

OUT=ROOT/'runs/student_fit_diagnostic_v1'
ASSET=ROOT/'reports/student_fit_diagnostic_v1_assets'
REPORT=ROOT/'reports/Step1_CNN教师拟合与泛化诊断报告.md'


def write_csv(path,rows):
    keys=sorted({k for r in rows for k in r})
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)


def avg(rows,key):
    vals=[r[key] for r in rows if r[key] is not None]
    return float(np.mean(vals)) if vals else None


def main():
    ASSET.mkdir(parents=True,exist_ok=True)
    p=json.loads((ROOT/'configs/student_fit_diagnostic_v1.json').read_text())
    completion=json.loads((OUT/'completion.json').read_text())
    fit=json.loads((OUT/'fit_metrics.json').read_text());quality=json.loads((OUT/'quality_metrics.json').read_text())
    assert completion['sources']==800 and completion['fit_records']==4800 and completion['quality_records']==448
    assert not completion['changed']
    decomposition=max(abs(r['alpha_mse']-r['mean_alpha_bias']**2-r['centered_alpha_mse']) for r in fit)
    assert decomposition<1e-10
    assert min(r['kl'] for r in fit)>-2e-6
    summaries=[]
    for split in ('train','dev'):
        for rate in RATES:
            groups={model:[r for r in fit if r['split']==split and r['target']==rate and r['model']==model] for model in ('train_prior','best','latest')}
            prior=avg(groups['train_prior'],'kl')
            for model,rows in groups.items():
                s=dict(split=split,target=rate,model=model,n=len(rows),**{k:avg(rows,k) for k in rows[0] if k not in ('id','split','target','model','epoch')})
                s['kl_reduction_vs_prior']=1-s['kl']/prior if prior else None
                s['spatial_correlation_valid_n']=sum(r['spatial_correlation'] is not None for r in rows)
                summaries.append(s)
    lookup={(r['id'],r['target'],r['method']):r for r in quality}
    names=dict(fixed_alpha='固定α',teacher_soft='直接软教师',teacher_mean='软教师均值统一α',
               best='epoch10区域',best_mean='epoch10均值统一α',latest='epoch30区域',latest_mean='epoch30均值统一α')
    quality_summary=[];pairs=[]
    for split,ids in [('train',p['quality_train_ids']),('dev',p['quality_dev_ids'])]:
        for rate in RATES:
            for method in names:
                quality_summary.append(dict(split=split,target=rate,method=method,n=len(ids),mean_lpips=float(np.mean([lookup[i,rate,method]['interp_lpips'] for i in ids]))))
            for method,baseline in [('best','teacher_soft'),('latest','teacher_soft'),('latest','best'),('best','best_mean'),('latest','latest_mean')]:
                gains=[];strict=[]
                for ident in ids:
                    a,b=lookup[ident,rate,method],lookup[ident,rate,baseline]
                    gains.append(b['interp_lpips']-a['interp_lpips'])
                    if a['relative_error']<=.02 and b['relative_error']<=.02 and abs(a['bpp']-b['bpp'])/rate<=.02:strict.append(b['lpips']-a['lpips'])
                a=np.array(gains);rng=np.random.default_rng(20261109)
                lo,hi=np.quantile(a[rng.integers(0,len(a),(5000,len(a)))].mean(1),[.025,.975])
                pairs.append(dict(split=split,target=rate,method=method,baseline=baseline,n=len(ids),mean_gain=float(a.mean()),median_gain=float(np.median(a)),
                                  lo=float(lo),hi=float(hi),improved=int((a>1e-5).sum()),n_strict=len(strict),strict_mean=float(np.mean(strict)) if strict else None))
    # Same direct teachers should reproduce previous CPU teacher audit.
    previous=json.loads((ROOT/'runs/teacher_diagnostic_v1/metrics.json').read_text())
    old={(r['id'],r['target'],r['method']):r for r in previous}
    teacher_replay=max(abs(lookup[i,r,'teacher_soft']['interp_lpips']-old[i,r,'soft_teacher']['interp_lpips']) for i in p['quality_dev_ids'] for r in RATES)
    assert teacher_replay<2e-7
    save_json(ASSET/'summary.json',dict(created=now(),fit=summaries,quality=quality_summary,pairs=pairs,completion=completion,
                                      max_mse_decomposition_error=decomposition,max_teacher_quality_replay_difference=teacher_replay))
    write_csv(ASSET/'fit_summary.csv',summaries);write_csv(ASSET/'quality_summary.csv',quality_summary);write_csv(ASSET/'quality_pairs.csv',pairs)
    write_csv(ASSET/'per_source_fit.csv',fit)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,rate in zip(axes,RATES):
        for split,offset,color in [('train',-.18,'#4c83b6'),('dev',.18,'#d38b47')]:
            vals=[next(s['kl'] for s in summaries if s['split']==split and s['target']==rate and s['model']==m) for m in ('train_prior','best','latest')]
            ax.bar(np.arange(3)+offset,vals,width=.35,label=split,color=color)
        ax.set(xticks=np.arange(3),xticklabels=['Budget prior','Epoch 10','Epoch 30'],ylabel='Excess soft CE = KL (lower is better)',title=f'{rate} bpp; all 720 train / 80 dev')
        ax.legend();ax.grid(axis='y',alpha=.2)
    fig.savefig(ASSET/'train_dev_kl.png',dpi=180);fig.savefig(ASSET/'train_dev_kl.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,rate in zip(axes,RATES):
        for split,style in [('train','o-'),('dev','s--')]:
            vals=[next(s['mean_lpips'] for s in quality_summary if s['split']==split and s['target']==rate and s['method']==m) for m in ('teacher_soft','best','latest')]
            ax.plot(range(3),vals,style,label=f'{split} first16')
        ax.set(xticks=range(3),xticklabels=['Direct teacher','Epoch 10','Epoch 30'],ylabel='Whole-image LPIPS at target bpp',title=f'{rate} bpp; frozen first16 per split')
        ax.legend();ax.grid(alpha=.2)
    fig.savefig(ASSET/'teacher_student_quality.png',dpi=180);fig.savefig(ASSET/'teacher_student_quality.pdf');plt.close(fig)
    table1='| 数据 | bpp | 教师熵H | 预算先验KL | epoch10 KL | epoch30 KL |\n|---|---:|---:|---:|---:|---:|\n'
    table2='| 数据 | bpp | 检查点 | CE | α MAE | 空间中心化RMSE | 平均空间相关 | 相对预算先验的KL降低 |\n|---|---:|---|---:|---:|---:|---:|---:|\n'
    observations=[]
    for split in ('train','dev'):
        for rate in RATES:
            d={s['model']:s for s in summaries if s['split']==split and s['target']==rate}
            table1+=f"| {split} ({d['best']['n']}图) | {rate} | {d['best']['teacher_entropy']:.6f} | {d['train_prior']['kl']:.6f} | {d['best']['kl']:.6f} | {d['latest']['kl']:.6f} |\n"
            for model in ('best','latest'):
                s=d[model];corr=f"{s['spatial_correlation']:.4f}" if s['spatial_correlation'] is not None else '无定义'
                table2+=f"| {split} | {rate} | {'epoch10' if model=='best' else 'epoch30'} | {s['cross_entropy']:.6f} | {s['alpha_mae']:.6f} | {s['centered_alpha_rmse']:.6f} | {corr} | {s['kl_reduction_vs_prior']:.1%} |\n"
    for rate in RATES:
        d={(s['split'],s['model']):s for s in summaries if s['target']==rate}
        observations.append(f"- **{rate} bpp：** epoch10→30，训练KL {d['train','best']['kl']:.6f}→{d['train','latest']['kl']:.6f}；开发KL {d['dev','best']['kl']:.6f}→{d['dev','latest']['kl']:.6f}。epoch30训练/开发α MAE分别 {d['train','latest']['alpha_mae']:.6f}/{d['dev','latest']['alpha_mae']:.6f}。")
    qualitytable='| 数据 | bpp | 固定α | 直接软教师 | 教师均值α | epoch10区域 | epoch10均值α | epoch30区域 | epoch30均值α |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    pairtable='| 数据 | bpp | 方法 vs 参照 | 平均改善 [描述性95%区间] | 改善图数 | 严格实测N / 均值 |\n|---|---:|---|---:|---:|---:|\n'
    for split in ('train','dev'):
        for rate in RATES:
            d={s['method']:s['mean_lpips'] for s in quality_summary if s['split']==split and s['target']==rate}
            qualitytable+='| '+split+' (16图) | '+str(rate)+' | '+' | '.join(f'{d[m]:.6f}' for m in names)+' |\n'
            for c in [c for c in pairs if c['split']==split and c['target']==rate]:
                strict=f"{c['strict_mean']:+.6f}" if c['strict_mean'] is not None else '不可比'
                pairtable+=f"| {split} | {rate} | {names[c['method']]} vs {names[c['baseline']]} | {c['mean_gain']:+.6f} [{c['lo']:+.6f}, {c['hi']:+.6f}] | {c['improved']}/16 | {c['n_strict']} / {strict} |\n"
    interpretation='''## 本轮判读

**当前最直接的证据指向明显的训练—开发泛化差距。模型能学习训练图上的区域策略，但仍有剩余拟合误差；不能把当前失败简单解释为“CNN完全学不会”。**

- epoch10→30，两档训练KL都下降，开发KL都上升。epoch30相对预算先验的训练KL降低83.2%/85.1%，开发只降低9.8%/−17.6%。后一个负值只表示概率分布KL差于先验，不等于所有α或图像质量指标都更差。
- epoch30训练α MAE约0.049/0.045，开发约0.153/0.153；去均值后的空间相关也由训练0.909/0.873下降到开发0.596/0.442。差距不只来自全图平均强度偏差。
- 固定训练16图中，epoch30相对epoch10的LPIPS分别改善0.002145/0.003008，更接近教师；开发16图的变化则约+0.000035/−0.000273，描述性区间均跨0。这不支持“标签拟合改善必然破坏最终质量”作为主要解释，更支持当前学到的收益没有稳定迁移到未训练图像。
- 数学上的目标转换风险仍存在，但本轮没有将其单独隔离，也没有证明它是主因。RGB+bpp输入缺少显式量化响应是实现事实，其是否导致泛化差距仍需保持其他条件一致的训练消融；本轮没有进行该重训。
- 这些是既有划分、单次训练与固定小子集上的诊断证据，不是保留测试集结果。后续应维持教师和数据划分，先以单一输入变量验证量化响应是否改善开发泛化，并保留统一强度对照和开发集早停。

'''
    text=f'''# Step1：CNN教师拟合、目标转换与泛化诊断

报告时间：{now()}。本轮只复评既有epoch10与epoch30权重，不训练、不更新参数、不读取DIV2K-valid保留测试图。

{interpretation}

## 1. 软标签和代码中的符号

对源图i、区域p、预算r，k=0,1,2,3,4分别对应α_k=0,0.25,0.5,0.75,1。c_(p,k)是该候选“整图统一α”经真实JPEG匹配预算后，spatial LPIPS热图在区域p内的均值；目标位于两个实际码率点之间时使用bpp线性插值。它不是DCT系数，也不是混合区域图重新编码后的整图代价。

代码以温度T=0.02构造教师分布：

```text
p*_k = exp(-(c_k-min_j c_j)/T) / sum_j exp(-(c_j-min_j c_j)/T)
```

代价越低，概率越大。减去min只用于数值稳定；这是人为构造的偏好分布，不是“真正最优强度的校准概率”。软标签在多档上分配监督权重；硬标签只将最低代价的一档设为1。举例（仅说明含义）：五档软标签为[0.05,0.10,0.60,0.20,0.05]，解码强度为0.525，而不是硬选0.5。

网络输出另一组概率p_theta，并训练区域面积加权交叉熵加TV：

```text
CE(p*,p_theta) = -sum_k p*_k log(p_theta_k)
loss = mean_area(CE) + 0.01 TV(alpha_theta)
alpha_theta = sum_(k=0..4) p_theta_k alpha_k
```

对软标签，CE=H(p*)+KL(p*||p_theta)。CE最低值通常不为0；在忽略TV约束时，预测等于教师可达到教师熵H。加入TV后可能为了平滑而牺牲精确拟合。因此本轮分开报告熵、CE、KL和强度误差，不用原始loss单独判断拟合充分。

先前的式子L(sum_k p_k alpha_k) != sum_k p_k L(alpha_k)表示一般不相等，没有断言左边一定更大或更小。右边是对多档动作损失取加权平均；左边是先平均成一个新强度，再执行图像混合、量化、JPEG码率匹配和LPIPS。二者顺序不同；非线性意味着分类分布拟合更好不自动保证最终图像更好。它是需要检查的目标转换风险，不是已经证明失败由此导致。

## 2. 本轮范围和比较设计

- 全部720张训练图、80张开发图，两档预算、两个现有检查点；另加只按预算输出固定概率的先验基线，共4800条拟合记录。
- 预算先验只由720张训练图估计：每图先区域面积归一化，再源图等权平均。它不读取开发标签来拟合。
- 输出质量固定取训练清单前16图、开发清单前16图，两档预算、七种方法，共448条真实JPEG质量记录。源图选择先于新结果冻结，不能在结果上换图。
- 所有比较使用CPU、同一LPIPS-Alex v0.1；每个新混合图扫描真实JPEG Q=1..100，不外推，首要比较使用共同目标bpp插值；实测最近Q另列严格配对。
- 保存每图两个模型的概率图，便于后续复核，无需重复推理。

## 3. 全量训练/开发拟合结果

{chr(10).join(observations)}

{table1}

{table2}

KL降低以同预算、同划分上的训练先验KL为参照。空间相关在每图内去均值，分母退化时标无定义，不填0；表中取有效源图平均。α MAE是控制强度单位，不是LPIPS。

![训练开发KL](student_fit_diagnostic_v1_assets/train_dev_kl.png)

固定权重复评与历史训练loss不完全相同：历史每轮loss在参数持续更新时取样本均值；这里使用轮末固定权重、eval模式计算。主要解释应采用本轮同口径的KL与α误差。

## 4. 固定子集：拟合差距是否传导到最终质量

所有表中LPIPS越低越好。

{qualitytable}

{pairtable}

正改善表示表中方法优于参照。区间是5000次源图配对bootstrap，仅描述这个固定小子集；开发集已用于原检查点选择，不是独立泛化显著性。不同严格实测配对的有效图集不同，不能横向混排名。

![教师学生实际质量](student_fit_diagnostic_v1_assets/teacher_student_quality.png)

## 5. 怎样区分三类问题

1. **教师拟合/优化：** 训练KL是否接近其0下界、强度误差与空间误差是否足够小；与预算先验比较，检查是否学到超出预算平均偏好的内容信息。不存在一个通用KL阈值能自动证明“充分”，还需看实际输出。
2. **泛化：** 在相同教师定义下比较训练和开发KL、α误差；特别检查epoch10→30训练改善而开发变差的模式。这与过拟合相容，但并不独自解释所有图像质量差距。
3. **训练目标/执行转换：** 若训练拟合继续改善，训练图上的实际JPEG质量仍停滞或变差，说明即使在已见图像上也存在“拟合标签→执行强度→最终质量”的落差。若只在开发图变差，应更重视泛化因素。
4. **输入信息/表示：** 当前代码只有RGB和bpp，没有显式量化响应。拟合诊断能定位差距，但不能单独证明LR信息不足或量化输入一定有效，也不能完全分开网络容量、优化、监督不可预测性；这需要后续受控输入/结构消融。从LR派生量化响应主要改变表示和归纳偏置，不是凭空增加独立观测。

本轮不以某个单一结果强行归因。教师搜索使用HR/SR，不等于其策略必然可由LR精确预测；训练误差低也不保证输出质量最优。

## 6. 复核与边界

- {completion['protected_files']}个冻结输入、原始权重和代码SHA256前后保持一致；未修改原始模型或历史结果。
- 缓存HR特征LPIPS与标准完整调用最大差：{completion['max_cached_standard_lpips_difference']:.10g}；开发子集直接教师与上一轮CPU评价最大差：{teacher_replay:.10g}。
- CPU推理的epoch10 α网格与原GPU导出最大差：{completion['max_alpha_cpu_original_difference']:.10g}。本报告统一使用当前CPU推理和评价，不替换原实验GPU记录。
- 加权α MSE=均值偏差平方+中心化MSE，数值复核最大残差：{decomposition:.10g}。
- 没有进行单图过拟合训练、输入模态训练消融或多随机种子重训；未把这些未执行实验写成原因已经证实。

## 7. 产物

- [冻结方案](../configs/student_fit_diagnostic_v1.json)、[完成审计](../runs/student_fit_diagnostic_v1/completion.json)
- [汇总JSON](student_fit_diagnostic_v1_assets/summary.json)、[全量逐图拟合CSV](student_fit_diagnostic_v1_assets/per_source_fit.csv)、[质量配对CSV](student_fit_diagnostic_v1_assets/quality_pairs.csv)
- [全部拟合原始指标](../runs/student_fit_diagnostic_v1/fit_metrics.json)、[全部质量原始指标](../runs/student_fit_diagnostic_v1/quality_metrics.json)
- [诊断脚本](../scripts/diagnose_student_fit.py)、[报告脚本](../scripts/report_student_fit.py)
- 每图概率缓存：`runs/student_fit_diagnostic_v1/predictions/<ID>.npz`；日志：`runs/student_fit_diagnostic_v1/run.log`。
'''
    REPORT.write_text(text)
    print(json.dumps(dict(fit=summaries,quality=quality_summary,pairs=pairs),ensure_ascii=False,indent=2))
    print('REPORT',REPORT)


if __name__=='__main__':main()
