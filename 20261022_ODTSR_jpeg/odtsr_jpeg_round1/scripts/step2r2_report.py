#!/usr/bin/env python3
"""Round-2 diagnostic report; never calls reused images an independent test."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from step1_jpeg import ROOT, rows, bicubic
from step2_prepare import read_frame, sha
from step2r2 import OUT, OLD, CONFIG, check_frozen
from step2_report import heat

FIG=OUT/'figures'
CONTROL={'repair_raw':'原始特征', 'repair_clip_only':'仅限制外推',
         'repair_valid_only':'仅有效性处理','repair_valid_clip':'有效性＋限制外推'}
GROUPS={'edge':'边缘', 'edge_valid':'边缘＋对比度/有效性', 'structure':'结构', 'quant':'量化',
        'structure_quant':'结构＋量化','structure_quant_cost':'结构＋量化＋代价','full':'完整特征（含跨尺度）'}
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})


def subset(ev,regime='target_bpp',condition=.4541,evaluation='reused_diagnostic'):
    return ev[(ev.regime==regime)&(ev.condition==condition)&(ev.evaluation==evaluation)].set_index('ablation')


def table(d,arms):
    lines=['| 配置（均含预算） | MAE ↓ | 图内 Spearman ↑ | 前25%实际收益 | 前25%收益提升 [源图95%区间] |',
           '|---|---:|---:|---:|---:|']
    for arm,name in arms.items():
        r=d.loc[arm]
        lines.append(f'| {name} | {r.mae:.4f} | {r.spearman:.3f} | {r.top_u:+.4f} | {r.top_lift:+.4f} [{r.top_lift_lo:+.4f}, {r.top_lift_hi:+.4f}] |')
    return '\n'.join(lines)


def pair_text(p,a,b,rate=.4541,regime='target_bpp'):
    r=p[(p.regime==regime)&(p.condition==rate)&(p.evaluation=='reused_diagnostic')&(p.ablation==a)&(p.baseline==b)].iloc[0]
    return (f'MAE 改善 {r.mae_improvement:+.4f} [{r.mae_lo:+.4f}, {r.mae_hi:+.4f}]；'
            f'前25%收益改善 {r.top_u_improvement:+.4f} [{r.top_u_lo:+.4f}, {r.top_u_hi:+.4f}]。')


def plots(ev):
    d=subset(ev)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for ax,metric,title in zip(axs,['mae','top_lift'],['修复对照：MAE ↓','修复对照：前25%收益提升 ↑']):
        for i,(arm,name) in enumerate(CONTROL.items()):
            r=d.loc[arm];v=r[metric]
            ax.errorbar(v,i,xerr=[[max(0,v-r[metric+'_lo'])],[max(0,r[metric+'_hi']-v)]],fmt='o',color='#15665e',capsize=3)
        ax.set_yticks(range(4),list(CONTROL.values()));ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.2)
    fig.suptitle('同一 Ridge α=100；0.4541 bpp；10张复用诊断图\n探索性结果，不是新增独立测试',fontsize=12)
    fig.tight_layout();fig.savefig(FIG/'repair_controls.png',dpi=170);fig.savefig(FIG/'repair_controls.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(16,5.5))
    for ax,metric,title in zip(axs,['mae','spearman','top_lift'],['MAE ↓','图内 Spearman ↑','前25%收益提升 ↑']):
        for learner,offset,color,label in [('ridge',-.15,'#8e6baf','固定 Ridge＋限幅'),('tree',.15,'#12665f','固定 ExtraTrees')]:
            for i,g in enumerate(GROUPS):
                r=d.loc[learner+'_'+g];v=r[metric]
                ax.errorbar(v,i+offset,xerr=[[max(0,v-r[metric+'_lo'])],[max(0,r[metric+'_hi']-v)]],fmt='o',ms=4,color=color,capsize=2,label=label if i==0 else None)
        ax.set_yticks(range(len(GROUPS)),list(GROUPS.values()) if ax==axs[0] else [])
        ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.2)
    axs[2].legend(fontsize=9)
    fig.suptitle('相同学习器内比较引导；全部采用有效性处理\n0.4541 bpp，10张复用诊断图，区间按源图bootstrap',fontsize=12)
    fig.tight_layout();fig.savefig(FIG/'guidance_ablations.png',dpi=170);fig.savefig(FIG/'guidance_ablations.pdf');plt.close(fig)


def spatial(pred,features):
    low=pred[(pred.regime=='target_bpp')&(pred.condition==.4541)&(pred.evaluation=='reused_diagnostic')]
    wide=low.pivot(index=['image_id','roi_id'],columns='ablation',values='pred').reset_index()
    truth=low[low.ablation=='budget'][['image_id','roi_id','u_post']]
    f=features[(features.regime=='target_bpp')&(features.condition==.4541)]
    data=f.merge(wide,on=['image_id','roi_id'],validate='one_to_one').merge(truth,on=['image_id','roi_id'],validate='one_to_one')
    index=[]
    for source in rows():
        g=data[data.image_id==source['image_id']].copy()
        if g.empty:continue
        b=bicubic(source);g['validity']=g.v_s_grad
        fig,axs=plt.subplots(2,3,figsize=(14,8))
        axs[0,0].imshow(b);axs[0,0].set_title('LR bicubic 放大');axs[0,0].axis('off')
        heat(axs[0,1],g,'validity',b.width,b.height,'梯度分母有效性（1=有效）',vmin=0,vmax=1)
        limit=max(.1,float(np.max(np.abs(g[['repair_raw','repair_valid_clip','tree_full','u_post']].to_numpy()))))
        for ax,col,title in [(axs[0,2],'repair_raw','原始 Ridge 预测'),(axs[1,0],'repair_valid_clip','修订 Ridge 预测'),
                             (axs[1,1],'tree_full','预定主配置：完整树模型预测'),(axs[1,2],'u_post','实测压缩后收益')]:
            heat(ax,g,col,b.width,b.height,title,cmap='RdBu',vmin=-limit,vmax=limit)
        fig.suptitle(f'{source["image_id"]} | 0.4541 bpp | 复用诊断集，非独立验证\n预测/实测四图共用色标；256×256网格；灰色边缘未评价',fontsize=12)
        fig.tight_layout();dest=FIG/f'{source["image_id"]}_repair_maps.png';fig.savefig(dest,dpi=140);plt.close(fig)
        index.append(dict(image_id=source['image_id'],path=str(dest.relative_to(ROOT)),n_patches=len(g),invalid_grad=int((g.v_s_grad==0).sum())))
    pd.DataFrame(index).to_csv(OUT/'visual_index.csv',index=False)
    return index


def validation(pred,ev):
    protocol=check_frozen()
    assert len(pred)==len(read_frame(OLD/'labels.csv'))*len(protocol['arms'])
    assert not pred.duplicated(['regime','ablation','image_id','roi_id','condition']).any()
    assert np.isfinite(pred[['u_post','pred']].to_numpy()).all()
    assert set(pred[pred.evaluation=='explore_oof'].image_id).isdisjoint(set(pred[pred.evaluation=='reused_diagnostic'].image_id))
    old=read_frame(OLD/'predictions.csv')
    old=old[(old.regime=='target_bpp')&(old.evaluation=='holdout')&(old.ablation=='budget_structure_quant_cost_consistency')]
    new=pred[(pred.regime=='target_bpp')&(pred.evaluation=='reused_diagnostic')&(pred.ablation=='repair_raw')]
    j=old.merge(new,on=['image_id','roi_id','condition'],suffixes=('_old','_new'),validate='one_to_one')
    replay=float(np.max(np.abs(j.pred_old-j.pred_new)));assert replay<1e-10
    # The overlapping full Ridge paths are intentionally identical controls.
    a=pred[pred.ablation=='repair_valid_clip'];b=pred[pred.ablation=='ridge_full']
    j=a.merge(b,on=['image_id','roi_id','condition','regime','evaluation'],suffixes=('_a','_b'),validate='one_to_one')
    assert np.allclose(j.pred_a,j.pred_b,rtol=0,atol=1e-12)
    result={'source_hashes':'passed','source_split_disjoint':'passed','finite_predictions':'passed',
            'raw_control_max_error_vs_round1':replay,'identical_control_paths':'passed',
            'prediction_rows':len(pred),'summary_rows':len(ev),'reserved_source_images':60}
    (OUT/'validation_final.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def flat_audit(pred,features):
    f=features[(features.regime=='target_bpp')&(features.condition==.4541)][['image_id','roi_id','v_s_grad','v_s_dct']].copy()
    f['subset']=np.where((f.v_s_grad==0)&(f.v_s_dct==0),'flat','nonflat')
    d=pred[(pred.regime=='target_bpp')&(pred.condition==.4541)&(pred.evaluation=='reused_diagnostic')].merge(f,on=['image_id','roi_id'],validate='many_to_one')
    d['abs_error']=np.abs(d.u_post-d.pred)
    per=d.groupby(['ablation','subset','image_id']).agg(mae=('abs_error','mean'),n_patches=('abs_error','size'),pred_max=('pred','max')).reset_index()
    per.to_csv(OUT/'flat_subgroup_by_image.csv',index=False)
    return per


def main():
    FIG.mkdir(exist_ok=True)
    ev=read_frame(OUT/'evaluation.csv');pred=read_frame(OUT/'predictions.csv')
    features=read_frame(OUT/'features_valid.csv');pairs=read_frame(OUT/'paired_bootstrap.csv')
    valid=validation(pred,ev);flat=flat_audit(pred,features)
    plots(ev);images=spatial(pred,features)
    d=subset(ev);primary=d.loc['tree_full'];edge=d.loc['tree_edge'];raw=d.loc['repair_raw'];repaired=d.loc['repair_valid_clip']
    im=read_frame(OUT/'image_metrics.csv')
    case=im[(im.regime=='target_bpp')&(im.condition==.4541)&(im.evaluation=='reused_diagnostic')&(im.image_id=='0843')].set_index('ablation')
    lines=['# Step2 Round 2：平坦区域修订与引导消融','',
        f'日期：{datetime.now(ZoneInfo("Asia/Shanghai")).date()}。状态：本轮19组配置×两种压缩协议已完成。','',
        '**本轮是修订诊断，不是新增独立验证。** 沿用25张探索图与15张已看过的诊断图；其中低码率严格匹配的诊断图为10张、357个patch。剩余60对DIV2K图像保留未用。无需下载数据或权重，本轮复用上一轮标签，在CPU完成。','',
        '## 主要结果','',
        f'在同一个Ridge模型（α=100）下，完整特征的低码率诊断MAE由 **{raw.mae:.4f} 降至 {repaired.mae:.4f}**；0843失败图的MAE由 **{case.loc["repair_raw"].mae:.4f} 降至 {case.loc["repair_valid_clip"].mae:.4f}**。具体是哪一部分修订有帮助，见下面2×2对照，不能将修复效果直接等同于新增引导收益。','',
        f'预先指定的主配置为有效性处理后的完整ExtraTrees模型。它在低码率复用诊断集上的MAE={primary.mae:.4f}、图内Spearman={primary.spearman:.3f}、前25%区域收益提升={primary.top_lift:+.4f}；同一学习器的边缘基线对应为{edge.mae:.4f}、{edge.spearman:.3f}、{edge.top_lift:+.4f}。','',
        '完整树模型相对边缘树模型：'+pair_text(pairs,'tree_full','tree_edge'),'',
        '完整树模型相对结构树模型：'+pair_text(pairs,'tree_full','tree_structure'),'',
        '完整树模型的点估计优于边缘基线，但MAE与区域收益的配对区间均跨0；相对结构基线也一样。因此本轮尚不能确认新增引导带来了稳定的额外增益。','',
        '以上区间是复用数据上的探索性不确定性描述；无论区间是否跨0，均不能替代新增独立图像的验证。','',
        '## 冻结设计','',
        '- 上一轮发现平坦区域的比值分母退化，虽然epsilon保证结果有限，得到的0却被误当作有效结构描述。本轮用预先固定的0.25灰度级（DN）门槛判断分母是否充分。',
        '- 梯度/频段能量/自相关/跨尺度相关/归零能量比例/零游程均增加相应有效性标记；无效比值设为NaN。原有58个特征加16个有效性标记，共74个局部输入。没有将平坦区域的真实收益强制设为0。',
        '- 缺失值使用各训练折的列中位数填充；训练折全缺失列使用0作为占位。标准化只在训练折拟合。限幅配置将标准化后的输入限制到[-5,5]，训练和推理一致；不裁剪预测收益。',
        '- 2×2修复对照全部固定Ridge α=100，分别开关有效性处理与输入限幅，避免把换模型的效果误当成修复效果。',
        '- 引导消融分别在Ridge（α=100，限幅）和ExtraTrees（160树、深度8、叶节点至少10样本、max_features=0.8）内比较，参数固定。预定主配置是完整树模型，不按本轮诊断评分改选。树模型预测被验证处于训练标签范围。',
        '- 25张探索图内部按源图五折验证；全量拟合仍仅使用这25张图。15张旧留出图仅作复用诊断。本轮没有超参数搜索；报告所有预定配置。',
        '- GT、SR和SR匹配Q仍只用于标签或事后评价；输入来自LR与已知预算。同码率量化代理保持为B侧预编码Q，暂不混入新的码率条件估计方法。',
        '- 保持原有JPEG、LPIPS、完整256×256网格、严格同码率匹配门槛、源图等权和2000次源图bootstrap协议。固定Q仍是不同实际码率下的机制实验。','',
        '## 修复对照：0.4541 bpp','',table(d,CONTROL),'',
        f'仅限幅时，0843的MAE仍为{case.loc["repair_clip_only"].mae:.4f}，图内相关为{case.loc["repair_clip_only"].spearman:.3f}；仅做有效性处理，MAE已降至{case.loc["repair_valid_only"].mae:.4f}。这支持把分母有效性作为本轮关键修订，而不是仅靠压低异常预测。有效性处理单独使用的整体MAE为{d.loc["repair_valid_only"].mae:.4f}，略低于两者结合的{repaired.mae:.4f}；本轮没有证明额外限幅必然更好，也未据此改选预定主配置。','',
        '有效性＋限幅相对原始特征：'+pair_text(pairs,'repair_valid_clip','repair_raw'),'',
        '[对照图PNG](../runs/step2_round2/figures/repair_controls.png) · [PDF](../runs/step2_round2/figures/repair_controls.pdf)','',
        '## 同一学习器的引导消融','',
        '### 固定ExtraTrees：低码率复用诊断集','',table(d,{'tree_'+g:n for g,n in GROUPS.items()}),'',
        '### 固定Ridge＋限幅：低码率复用诊断集','',table(d,{'ridge_'+g:n for g,n in GROUPS.items()}),'',
        '[消融图PNG](../runs/step2_round2/figures/guidance_ablations.png) · [PDF](../runs/step2_round2/figures/guidance_ablations.pdf)','',
        '量化/代价/跨尺度输入是否有额外价值，应比较同一学习器中的“结构→结构＋量化→再加代价→完整”以及配对区间。修复平坦区域并不自动证明这些额外信号有价值。','',
        '### 探索集源图分组OOF（固定ExtraTrees，低码率）','',
        table(subset(ev,evaluation='explore_oof'),{'tree_'+g:n for g,n in GROUPS.items()}),'',
        '## 失败图与平坦子集','',
        '| 0843配置 | MAE | 图内Spearman | 前25%收益提升 |','|---|---:|---:|---:|']
    for a,n in {**CONTROL,'tree_edge':'树模型：边缘','tree_full':'树模型：完整'}.items():
        r=case.loc[a];lines.append(f'| {n} | {r.mae:.4f} | {r.spearman:.3f} | {r.top_lift:+.4f} |')
    lines+=['','平坦子集按LR侧梯度与AC能量有效性均为0定义，未根据GT或收益挑选。以下MAE先在每张包含该子集的图内平均，再跨图平均；它不是全数据效果。','',
        '| 配置 | 平坦源图数 / patch数 | 平坦MAE | 平坦最大预测 |','|---|---:|---:|---:|']
    for a,n in {**CONTROL,'tree_full':'树模型：完整'}.items():
        g=flat[(flat.ablation==a)&(flat.subset=='flat')]
        lines.append(f'| {n} | {len(g)} / {int(g.n_patches.sum())} | {g.mae.mean():.4f} | {g.pred_max.max():+.4f} |')
    lines+=['','## 其他预算（预定完整树模型）','',
        '| 协议/预算 | 诊断源图 / patch | MAE | 图内Spearman | 前25%收益提升 |','|---|---:|---:|---:|---:|']
    for regime,condition in [('target_bpp',1.1334),('target_bpp',2.3423)]+[('fixed_q',q) for q in (10,20,30,50,70)]:
        r=subset(ev,regime,condition).loc['tree_full']
        lines.append(f'| {regime} / {condition:g} | {r.n_images} / {r.n_patches} | {r.mae:.4f} | {r.spearman:.3f} | {r.top_lift:+.4f} |')
    lines+=['','各预算的全部消融与配对区间保存在 `evaluation.csv` 和 `paired_bootstrap.csv`；高码率只有3张有效诊断图，不能据此作稳健推广。','',
        '## 全部低码率诊断图','',
        '全部10张均输出，未按预测效果挑选。四张收益热图使用相同色标；原始预测异常很大时，其余热图对比会变弱，具体改善同时看数值表。灰色边缘不纳入评价。','',
        '| 图 | patch | 梯度无效patch | 空间对照 |','|---|---:|---:|---|']
    for r in images:lines.append(f'| {r["image_id"]} | {r["n_patches"]} | {r["invalid_grad"]} | [查看](../{r["path"]}) |')
    lines+=['','## 验证与可复核产物','',
        '- 合成用例：四种亮度纯色、线性渐变、锐利边缘、重复纹理。纯色区域的无定义比值正确标记缺失；真实幅度为0仍保留0；测试训练折填充、全缺失列及极端输入限幅。',
        f'- 原始Ridge对照重放与上一轮同码率主模型最大差为 {valid["raw_control_max_error_vs_round1"]:.3g}，验证修复对照确实从同一原始模型出发。',
        f'- 共 {valid["prediction_rows"]:,} 条配置×patch预测，{valid["summary_rows"]} 行汇总；输入文件与旧脚本哈希未变，源图划分互斥。相同的完整Ridge修复路径预测一致。',
        '- 冻结协议：`configs/step2_round2_protocol.json`。74特征：`runs/step2_round2/features_valid.csv`；有效性与缺失统计：`patch_validity.csv`、`missing_by_split.csv`。',
        '- 模型与结果：`models.pkl`、`predictions.csv`、`image_metrics.csv`、`evaluation.csv`、`paired_bootstrap.csv`、`flat_subgroup_by_image.csv`。',
        '- 验证：`validation_initial.json`、`validation_final.json`、`synthetic_feature_checks.csv`；运行日志：`prepare.log`、`run.log`。','',
        '## 后续边界','',
        '本轮所有判断限于修订诊断。下一次确认性实验应先锁定候选及基线，再使用保留的60对图中的预定子集生成SR、匹配码率并评分；不能看结果后挑图或调参，再将其称为独立验证。纯色输入与有限训练范围的问题得到处理，也不等于生成强度控制已经有效：后续仍需实际生成干预和整图同码率比较。','',
        '复现命令（实验根目录）：','',
        '```bash','export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4',
        'PY=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python',
        '$PY scripts/step2r2.py freeze','$PY scripts/step2r2.py tests','$PY scripts/step2r2.py prepare',
        '$PY scripts/step2r2.py run','$PY scripts/step2r2_report.py','```','']
    report=ROOT/'reports/Step2_Round2_平坦区域修订与引导消融报告.md'
    report.write_text('\n'.join(lines));print('REPORT COMPLETE',report,flush=True)


if __name__=='__main__':main()
