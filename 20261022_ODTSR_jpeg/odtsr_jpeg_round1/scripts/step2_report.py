#!/usr/bin/env python3
"""Render frozen Step2 evaluation and all pre-specified spatial comparisons."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from step1_jpeg import bicubic, rows, sr
from step2_prepare import ROOT, OUT, read_frame

SHORT={
 'budget':'预算', 'budget_edge':'预算＋边缘', 'budget_structure':'预算＋结构',
 'budget_quant':'预算＋量化', 'budget_structure_quant':'预算＋结构＋量化',
 'budget_structure_quant_cost':'结构＋量化＋代价（含预算）',
 'budget_structure_quant_cost_consistency':'完整58特征＋预算',
}
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})
FIG=OUT/'figures'


def f(value):return f'{value:+.4f}'


def table(df,with_ci=False):
    lines=['| 输入 | 源图 / patch | MAE ↓ | 图内 Spearman ↑ | 前25%实际收益 | 相对全图网格平均的提升 |',
           '|---|---:|---:|---:|---:|---:|']
    for a in SHORT:
        r=df[df.ablation==a].iloc[0]
        ci=f" [{f(r.top_lift_lo)}, {f(r.top_lift_hi)}]" if with_ci else ''
        lines.append(f'| {SHORT[a]} | {r.n_images} / {r.n_patches} | {r.mae:.4f} | {r.spearman:.3f} | {f(r.top_u)} | {f(r.top_lift)}{ci} |')
    return '\n'.join(lines)


def ablation_plot(ev,low):
    fig,axs=plt.subplots(1,3,figsize=(16,5.5))
    for ax,metric,title in zip(axs,['mae','spearman','top_lift'],['预测误差 MAE ↓','图内排序 Spearman ↑','前25%区域收益提升 ↑']):
        for split,offset,color,label in [('explore_oof',-.16,'#7c96ae','探索集交叉验证'),('holdout',.16,'#12665f','留出集')]:
            d=ev[(ev.regime=='target_bpp')&(ev.condition==low)&(ev.evaluation==split)].set_index('ablation').loc[list(SHORT)]
            x=np.arange(len(SHORT))+offset;y=d[metric].to_numpy()
            err=np.stack([y-d[metric+'_lo'].to_numpy(),d[metric+'_hi'].to_numpy()-y])
            ax.errorbar(y,x,xerr=err,fmt='o',ms=4,color=color,capsize=2,label=label)
        ax.set_yticks(np.arange(len(SHORT)),list(SHORT.values()) if ax==axs[0] else [])
        ax.invert_yaxis();ax.set_title(title);ax.grid(axis='x',alpha=.2)
        if metric!='mae':ax.axvline(0,color='gray',lw=.7)
    axs[2].legend(fontsize=9,loc='best')
    fig.suptitle(f'Step2：{low:.4f} bpp；误差线为源图 bootstrap 95% CI\n探索集数值用于选择模型，不是嵌套交叉验证的无偏估计',fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG/'low_rate_ablations.png',dpi=160)
    fig.savefig(FIG/'low_rate_ablations.pdf')
    plt.close(fig)


def heat(ax,g,column,w,h,title,cmap='viridis',vmin=None,vmax=None):
    array=np.full(((h+255)//256,(w+255)//256),np.nan)
    for _,r in g.iterrows():array[int(r.y0)//256,int(r.x0)//256]=r[column]
    cm=plt.get_cmap(cmap).copy();cm.set_bad('#dddddd')
    ax.set_facecolor('#dddddd')
    im=ax.imshow(array,extent=[0,array.shape[1]*256,array.shape[0]*256,0],interpolation='nearest',cmap=cm,vmin=vmin,vmax=vmax)
    ax.set_xlim(0,w);ax.set_ylim(h,0);ax.set_title(title,fontsize=10);ax.axis('off')
    plt.colorbar(im,ax=ax,fraction=.03,pad=.02)


def maps(features,pred,selection,low):
    target=pred[(pred.regime=='target_bpp')&(pred.condition==low)&(pred.ablation==selection['primary']['target_bpp'])]
    m=features[(features.regime=='target_bpp')&(features.condition==low)].merge(
        target[['image_id','roi_id','u_post','pred','evaluation']],on=['image_id','roi_id'],validate='one_to_one')
    result=[]
    rois=json.loads((ROOT/'configs/rois.json').read_text())['showcase']
    for source in rows():
        image_id=source['image_id'];g=m[m.image_id==image_id]
        if g.empty or not (source['split']=='holdout' or source['pilot']=='yes'):continue
        b=bicubic(source);s=sr(source)
        with Image.open(ROOT/source['hr_path']) as im:gt=im.convert('RGB')
        with Image.open(ROOT/f'runs/main/jpeg/target/{low:.4f}/S/{image_id}.jpg') as im:js=im.convert('RGB')
        fig,axs=plt.subplots(3,3,figsize=(15,10))
        for ax,image,title in [(axs[0,0],b,'LR bicubic 放大'),(axs[0,1],s,'SR（压缩前）'),(axs[0,2],js,'SR → JPEG（目标码率）'),(axs[1,0],gt,'GT：红框为 Step1 预设 ROI')]:
            ax.imshow(image);ax.set_title(title);ax.axis('off')
        for roi in rois:
            if roi['image_id']==image_id:
                x0,y0,x1,y1=roi['box'];axs[1,0].add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='red',lw=1))
        heat(axs[1,1],g,'s_coherence',b.width,b.height,'结构：方向一致性',vmin=0,vmax=1)
        heat(axs[1,2],g,'q_y_zero_energy',b.width,b.height,'量化：Y 的 AC 归零能量比例',vmin=0,vmax=1)
        heat(axs[2,0],g,'c_y_nonzero_fraction',b.width,b.height,'代价代理：Y 非零 AC 比例',vmin=0,vmax=1)
        limit=max(.1,float(np.max(np.abs(g[['pred','u_post']].to_numpy()))))
        heat(axs[2,1],g,'pred',b.width,b.height,'预测压缩后收益',cmap='RdBu',vmin=-limit,vmax=limit)
        heat(axs[2,2],g,'u_post',b.width,b.height,'实测压缩后收益（监督标签）',cmap='RdBu',vmin=-limit,vmax=limit)
        split='留出集' if source['split']=='holdout' else '探索集 OOF（非留出）'
        fig.suptitle(f'{image_id} | {split} | {low:.4f} bpp | {SHORT[selection["primary"]["target_bpp"]]}\n256×256 非重叠网格；灰色边缘未评价；图像已缩放，仅用于定位，非原像素画质判断',fontsize=12)
        fig.tight_layout();dest=FIG/f'{image_id}_low_maps.png';fig.savefig(dest,dpi=140);plt.close(fig)
        sp=g[['pred','u_post']].corr(method='spearman').iloc[0,1]
        result.append(dict(image_id=image_id,split=source['split'],category=source['category'],n=len(g),spearman=sp,path=str(dest.relative_to(ROOT))))
    pd.DataFrame(result).to_csv(OUT/'visual_index.csv',index=False)
    return result


def main():
    FIG.mkdir(exist_ok=True)
    ev=read_frame(OUT/'evaluation.csv');paired=read_frame(OUT/'paired_bootstrap.csv')
    pred=read_frame(OUT/'predictions.csv');features=read_frame(OUT/'features.csv')
    labels=read_frame(OUT/'labels.csv')
    selection=json.loads((OUT/'model_selection_frozen.json').read_text())
    target_rates=sorted(ev[ev.regime=='target_bpp'].condition.unique());low=target_rates[0]
    ablation_plot(ev,low);visuals=maps(features,pred,selection,low)
    primary=selection['primary']['target_bpp']
    hold=ev[(ev.regime=='target_bpp')&(ev.condition==low)&(ev.evaluation=='holdout')]
    best=hold[hold.ablation==primary].iloc[0]
    lines=['# Step2：LR 引导预测压缩后高价值超分区域', '',
           f'日期：{datetime.now(ZoneInfo("Asia/Shanghai")).date()}。状态：特征提取、固定 Q 局部标签、两种协议的消融与可视化已完成。', '',
           '## 本轮回答的问题', '',
           '在生成前，仅使用 LR 派生信号和已知压缩条件，能否预测现有 ODTSR → JPEG 链路的局部净收益？本轮为预测可行性实验，未训练或修改 Diffusion，也未验证生成强度控制的因果效果。', '',
           '没有新增模型或数据下载。复用 Step1 40 对 DIV2K LR/GT、40 张 ODTSR SR、JPEG 缓存和 LPIPS-Alex v0.1 权重。固定 Q 局部标签在物理 GPU 1 上补算，手工特征与小模型在 CPU 上运行。', '',
           '## 主要结果', '',
           '**本轮发现 LR 特征具有区域排序信号，但完整引导尚未证明优于简单边缘基线；低码率主模型在平坦区域出现严重外推错误。不能据此宣布新增引导有效或直接进入 Diffusion 改造。**', '',
           f'按探索集低码率 MAE 预先选出的主配置为 **{SHORT[primary]}**，模型为 `{selection["choices"]["target_bpp"][primary]["param"]}`。', '',
           f'在 {low:.4f} bpp 的 {int(best.n_images)} 张有效留出源图、{int(best.n_patches)} 个 patch 上：MAE={best.mae:.4f}，平均图内 Spearman={best.spearman:.3f}；预测前25%区域的实际收益为 {f(best.top_u)}，相对各图全部网格均值提升 {f(best.top_lift)}，95% 图级 bootstrap CI [{f(best.top_lift_lo)}, {f(best.top_lift_hi)}]。', '']
    for baseline in ['budget','budget_edge']:
        pair=paired[(paired.regime=='target_bpp')&(paired.condition==low)&(paired.evaluation=='holdout')&(paired.ablation==primary)&(paired.baseline==baseline)]
        if pair.empty:continue
        p=pair.iloc[0]
        lines.append(f'相对“{SHORT[baseline]}”：MAE 改善 {f(p.mae_improvement)} [{f(p.mae_lo)}, {f(p.mae_hi)}]；前25%区域收益改善 {f(p.top_u_improvement)} [{f(p.top_u_lo)}, {f(p.top_u_hi)}]。此处正数表示改善。')
    if best.top_lift_lo>0:
        lines+=['','主配置的区域排序相对不看内容的预算基线显示正向信号，但相对边缘基线的收益改善区间跨0，且点估计更差。本轮没有证据证明完整引导更优。']
    else:
        lines+=['','当前数据尚不能确认主配置能稳定选出优于图内平均的区域；不要据此声称引导已有效。']
    lines+=['','## 冻结协议与防泄漏','','- 沿用 25 张探索 / 15 张留出。按源图分组做五折交叉验证；同图的不同 patch、Q 和码率条件始终在同一折。',
            '- 探索集选择 Ridge α∈{1,10,100} 或 ExtraTrees（160 树、深度8、叶节点最少10/30样本）。所有配置在查看 Step2 留出评分前写入 `model_selection_frozen.json`。',
            '- 同码率模型按探索集最低码率的等源图 MAE 选择；固定 Q 模型按五档 Q 的等源图/条件 MAE 选择。训练时源图/条件等权。',
            '- 输入只有特征白名单与压缩预算；GT、SR、类别、图像 ID、SR 匹配 Q、LPIPS 均不作为预测器输入。GT/SR 只用于标签及展示。',
            '- Step1 已报告过该留出集的总体结果，因此它是沿用的诊断留出集，不是完全未见的新外部测试集。探索集 OOF 用于选超参数，报告值不是嵌套交叉验证的无偏估计。', '',
            '同码率目标：`U_post = LPIPS(J(B)_patch,GT_patch) - LPIPS(J(S)_patch,GT_patch)`。JPEG 先对整图编码解码，再裁 256×256 网格；每个 patch 只继承整图预算，不拥有测得的独立 bpp。严格同码率样本沿用 Step1 的双边误差与码率差均≤2%门槛。', '',
            '量化条件只查 B 的 Q=1..100 预编码结果，选择最接近目标 bpp 的 Q；没有用 SR 的匹配 Q 反推输入。这是可在生成前得到的 B 侧代理，通常不同于最终 SR 的实际量化条件；误差见 `target_proxy_audit.csv`。固定 Q 实验中 Q 本来已知，两条链路使用相同 Q，但实际码率不同，不能解释为同码率获益。', '',
            '## 引导实现', '',
            '| 组 | 特征 | 边界 |','|---|---|---|',
            '| 结构 | 梯度均值/P90、结构张量方向一致性、方向熵、LR 梯度自相关（2–16 LR 像素位移）、DCT 分频段能量 | 不预设边缘一定值得生成 |',
            '| 量化 | Y/Cb/Cr 归一化 DCT 幅值、AC 归零能量比例、距量化边界的距离、分频段量化 MSE | 使用实际量化表，但浮点 DCT/Pillow 色彩转换只是实际整数 JPEG 的近似 |',
            '| 编码代价 | 量化后非零 AC 比例、幅值类别、零游程、ZRL、末尾零比例 | 不是实际码流比特数，也不是 SR 增量编码代价 |',
            '| 跨尺度一致性 | B 缩小2/4倍再放大的梯度方向一致性、幅值相关与比值 | 不是已校准的生成置信度 |',
            '| 预算 | 已知 Q 或目标 bpp 的 one-hot，以及局部特征与中心化 log 预算的交互 | 本轮只测试已知档位，未验证未见预算外推 |', '',
            '所有局部信号聚合到256×256网格，不将它们宣称为经过验证的像素级引导。量化与代价组存在相关性，消融增益才是判断额外价值的依据。', '',
            '## 低码率消融', '',
            f'### 留出集：{low:.4f} bpp','',table(hold,True),'',
            '前25%采用图内排序；遇到并列分数，按并列权重分摊，避免常数预测靠网格顺序获得虚假提升。常数预测的图内 Spearman 记为0。指标先按图计算再等权平均；区间为2000次源图 bootstrap，未作多重比较校正。', '',
            f'### 探索集交叉验证：{low:.4f} bpp','',
            table(ev[(ev.regime=='target_bpp')&(ev.condition==low)&(ev.evaluation=='explore_oof')]),'',
            '[消融图 PNG](../runs/step2/figures/low_rate_ablations.png) · [可导出 PDF](../runs/step2/figures/low_rate_ablations.pdf)', '',
            '## 其他码率与固定 Q', '']
    for rate in target_rates[1:]:
        lines += [f'### {rate:.4f} bpp 留出结果','',table(ev[(ev.regime=='target_bpp')&(ev.condition==rate)&(ev.evaluation=='holdout')]),'']
    fqprimary=selection['primary']['fixed_q']
    lines += [f'固定 Q 主配置（独立按探索集选择）：**{SHORT[fqprimary]}**。以下结果只说明同 Q 下的机制关系，不能当作同码率比较。','',
              '| Q | 源图 / patch | MAE | Spearman | 前25%收益提升 [95% CI] |','|---:|---:|---:|---:|---:|']
    for _,r in ev[(ev.regime=='fixed_q')&(ev.ablation==fqprimary)&(ev.evaluation=='holdout')].sort_values('condition').iterrows():
        lines.append(f'| {r.condition:g} | {r.n_images} / {r.n_patches} | {r.mae:.4f} | {r.spearman:.3f} | {f(r.top_lift)} [{f(r.top_lift_lo)}, {f(r.top_lift_hi)}] |')
    audit=read_frame(OUT/'target_proxy_audit.csv')
    lines += ['','### B 侧量化条件代理的偏差','','Q差仅作诊断，未用于模型输入。B侧预编码达到目标不意味着它的Q可以直接用于SR。','',
              '| 目标 bpp | 有效图数（探索＋留出） | B代理Q−实际SR匹配Q：均值 | Q差绝对值均值 |','|---:|---:|---:|---:|']
    for c,g in audit.groupby('condition'):
        lines.append(f'| {c:.4f} | {len(g)} | {g.proxy_q_minus_s_q.mean():+.2f} | {g.proxy_q_minus_s_q.abs().mean():.2f} |')
    lines += ['','## 空间对照图','','按预设规则输出全部低码率有效留出图及五张原始 pilot，未根据模型表现挑图。每张图包括 B、SR、JPEG、GT、结构/量化/代价图，以及预测和实测收益图。探索图使用 OOF 预测。灰色边缘未纳入网格。图片为缩放后的定位图；原像素画质比较请使用 Step1 TIFF。','',
              '| 图 | 分组 | 主导类别 | patch数 | 图内相关 | 对照图 |','|---|---|---|---:|---:|---|']
    for r in visuals:
        lines.append(f'| {r["image_id"]} | {r["split"]} | {r["category"]} | {r["n"]} | {r["spearman"]:.3f} | [查看](../{r["path"]}) |')
    diagnostic=OUT/'posthoc_extrapolation_diagnostic.csv'
    if diagnostic.exists():
        diag=read_frame(diagnostic);worst=diag.iloc[0]
        lines += ['','## 失败案例复核：平坦区域的特征外推','',
                  '此节为查看留出结果后的事后诊断，不用于改动冻结模型、重新选择超参数或排除样本。', '',
                  '0843 是黑色背景上的花朵。部分 LR 网格为完全常量（RGB均为16），GT相应区域也近乎常量；已核对原始图像，不是图像路径或坐标错误。', '',
                  '在零梯度/零AC能量区域，跨尺度梯度相关、幅值比值与频段能量占比的分母退化；当前实现用 epsilon 避免非有限数，得到0。但这些0并不代表有意义的“结构不一致”。探索集没有覆盖这种极端输入：例如幅值比值2倍尺度的训练范围约为0.940–1.069，常量区域取0后标准化约为−53。Ridge据此产生很大的线性外推。', '',
                  f'复核样例 {worst.image_id}/{worst.roi_id}：预测收益 {worst.pred:+.4f}，实际收益 {worst.truth:+.4f}。完整模型在0843上的平均绝对误差为0.8371。保存模型重放与原预测一致，未裁剪预测值或删去失败图。', '',
                  '下一轮首先应处理平坦区域的特征有效性：显式有效性掩码、对零能量区域单独定义特征，并考虑限制模型外推。由于此问题已通过留出集被发现，修订后的结果必须标为探索性，或使用新增独立数据进行确认；不能在同一留出集反复调到满意后仍称其为独立验证。', '',
                  '[数值贡献诊断 CSV](../runs/step2/posthoc_extrapolation_diagnostic.csv) · [0843 空间对照图](../runs/step2/figures/0843_low_maps.png)']
    lines += ['','## 解读边界与下一步','',
              '- 本轮预测的是固定 ODTSR、固定种子/生成设置下的净收益代理；不能证明具体一条纹理的价值，更不能据此确定最优生成强度。',
              '- 40张源图的独立样本量很小，patch数不等于独立图数；低码率留出只有10张，高码率只有3张。高码率结果仅作补充。',
              '- 严格码率匹配会排除一部分图，结论只适用于可匹配子集。后续验证应扩充独立图，并改善离散Q可达性，而不是放宽门槛后混算。',
              '- 若完整引导未稳定超过边缘基线，应先调整/验证特征与压缩条件代理，不直接据此投入 Diffusion 改造。即使预测有效，下一阶段也须对生成强度做实际干预，并重新按整图码率评价。', '',
              '## 文件与复现','',
              f'- LR特征：`runs/step2/features.csv`（{len(features)} 行，含全部40图、5档Q和3档目标码率）。',
              f'- 标签：`runs/step2/labels.csv`（{len(labels)} 行；固定Q为 {sum(labels.regime=="fixed_q")}，严格同码率为 {sum(labels.regime=="target_bpp")}）。',
              '- 冻结协议：`configs/step2_protocol.json`；特征分组：`runs/step2/feature_schema.json`。',
              '- 选择记录：`cv_candidates.csv`、`cv_image_folds.csv`、`model_selection_frozen.json`。',
              '- 结果：`predictions.csv`、`image_metrics.csv`、`evaluation.csv`、`paired_bootstrap.csv`、`target_proxy_audit.csv`。',
              '- 已训练的小模型：`runs/step2/models.pkl`；图像索引：`visual_index.csv`。', '',
              '数据复核：DCT往返、量化表、常量输入有限性与源图划分检查通过；全部120个B侧Q代理核对通过；新算压缩前patch LPIPS与Step1最大差为0；抽查6次B预编码与缓存JPEG字节完全一致。记录见 `runs/step2/validation.json`。注意“常量特征数值有限”没有保证统计含义正确，平坦区域失败说明下一轮需增加有效性检查。', '',
              '在实验根目录运行（现有中间文件可复用）：','',
              '```bash',
              'export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4',
              'PY=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python',
              '$PY scripts/step2_prepare.py validate',
              '$PY scripts/step2_prepare.py freeze',
              '$PY scripts/step2_prepare.py features',
              'CUDA_VISIBLE_DEVICES=1 $PY scripts/step2_prepare.py labels',
              '$PY scripts/step2_fit.py',
              '$PY scripts/step2_report.py',
              '```','']
    path=ROOT/'reports/Step2_LR引导预测与消融报告.md'
    # Preserve the manually curated literature provenance when refreshing metrics.
    if path.exists():
        previous=path.read_text()
        start=previous.find('## 引导模态是怎样找到的\n')
        end=previous.find('\n## 主要结果\n',start) if start>=0 else -1
        if start>=0 and end>=0:
            insertion=lines.index('## 主要结果')
            lines[insertion:insertion]=[previous[start:end].rstrip(),'']
    path.write_text('\n'.join(lines))
    print('REPORT COMPLETE',path,flush=True)


if __name__=='__main__':main()
