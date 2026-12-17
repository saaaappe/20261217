"""Summarize frozen teacher diagnostic artifacts; no model training or GPU work."""
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import ROOT, RUN, RATES, ALPHAS, assets, blend, encode, manifest, save_json, now, sha

OUT = ROOT/'runs/teacher_diagnostic_v1'
ASSET = ROOT/'reports/teacher_diagnostic_v1_assets'
REPORT = ROOT/'reports/Step1_教师标签诊断报告.md'
P = json.loads((ROOT/'configs/teacher_diagnostic_v1.json').read_text())
NAMES = dict(soft_teacher='软标签直接解码教师', hard_teacher='局部最低代价教师',
             soft_teacher_mean='软教师图的均值统一强度', best_uniform_gt='逐图GT最佳统一强度',
             joint_search='整图复评区域搜索', controller='已训练CNN区域控制',
             predicted_uniform='CNN预测统一强度', fixed='预算固定强度', S='原始ODTSR')


def write_csv(path, rows):
    keys=sorted({k for r in rows for k in r})
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)


def summary(values, seed=20261109):
    a=np.asarray(values,np.float64)
    rng=np.random.default_rng(seed)
    means=a[rng.integers(0,len(a),size=(5000,len(a)))].mean(1)
    lo,hi=np.quantile(means,[.025,.975])
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),lo=float(lo),hi=float(hi),
                improved=int((a>1e-5).sum()),worse=int((a < -1e-5).sum()),ties=int((np.abs(a)<=1e-5).sum()))


def main():
    ASSET.mkdir(parents=True,exist_ok=True)
    completion=json.loads((OUT/'completion.json').read_text())
    protected=json.loads((OUT/'protected_verified.json').read_text())
    assert completion['sources']==80 and completion['search_sources']==8 and protected['data_code_model_unchanged']
    allrecords=json.loads((OUT/'metrics.json').read_text())
    old=json.loads((OUT/'cpu_baselines.json').read_text())
    aliases=[]
    for r in allrecords:
        method=None
        if r['method']=='uniform_1':method='S'
        if r['method']==('uniform_0.5' if r['target']==RATES[0] else 'uniform_0.75'):method='fixed'
        if method:aliases.append(dict(r,method=method))
    records=allrecords+aliases+old
    lookup={(r['id'],r['target'],r['method']):r for r in records}
    comparisons=[];per_source=[]
    pairs80=[('soft_teacher','soft_teacher_mean'),('hard_teacher','soft_teacher'),
             ('soft_teacher','fixed'),('hard_teacher','fixed'),
             ('soft_teacher','best_uniform_gt'),('hard_teacher','best_uniform_gt'),
             ('controller','soft_teacher'),('controller','predicted_uniform')]
    pairs8=[('joint_search','best_uniform_gt'),('joint_search','soft_teacher'),
            ('joint_search','hard_teacher'),('joint_search','controller'),
            ('soft_teacher','best_uniform_gt'),('hard_teacher','best_uniform_gt')]
    for subset,pairs in [('dev80',pairs80),('search8',pairs8)]:
        ids=P['direct_ids'] if subset=='dev80' else P['search_ids']
        for rate in RATES:
            for method,baseline in pairs:
                gains=[];measured=[]
                for ident in ids:
                    a=lookup[ident,rate,method];b=lookup[ident,rate,baseline]
                    gain=b['interp_lpips']-a['interp_lpips'];gains.append(gain)
                    strict=(a['relative_error']<=.02 and b['relative_error']<=.02 and abs(a['bpp']-b['bpp'])/rate<=.02)
                    if strict:measured.append(b['lpips']-a['lpips'])
                    per_source.append(dict(subset=subset,id=ident,target=rate,method=method,baseline=baseline,
                                           gain=gain,strict=strict,measured_gain=(b['lpips']-a['lpips']) if strict else None))
                comparisons.append(dict(subset=subset,target=rate,method=method,baseline=baseline,**summary(gains),
                                         n_strict=len(measured),measured_mean=float(np.mean(measured)) if measured else None))
    means={}
    for subset,ids in [('dev80',P['direct_ids']),('search8',P['search_ids'])]:
        means[subset]={}
        for rate in RATES:
            methods=['S','fixed','predicted_uniform','controller','soft_teacher','hard_teacher','soft_teacher_mean','best_uniform_gt']
            if subset=='search8':methods+=['joint_search']
            means[subset][str(rate)]={m:float(np.mean([lookup[i,rate,m]['interp_lpips'] for i in ids])) for m in methods}
    # Proxy optimism for hard labels: what independent spatial costs predict vs
    # actual whole-image LPIPS after the same decisions are combined and smoothed.
    proxy=[]
    for ident in P['direct_ids']:
        with np.load(RUN/f'labels/{ident}.npz') as z:
            c=z['costs'];areas=z['areas']
        for ri,rate in enumerate(RATES):
            a=lookup[ident,rate,'best_uniform_gt']['alpha'];ai=ALPHAS.index(a)
            predicted=float(((c[ri,ai]-c[ri].min(0))*areas).sum()/areas.sum())
            actual=lookup[ident,rate,'best_uniform_gt']['interp_lpips']-lookup[ident,rate,'hard_teacher']['interp_lpips']
            proxy.append(dict(id=ident,target=rate,proxy_spatial_gain=predicted,actual_whole_gain=actual))
    traces=[json.loads((OUT/'sources'/f'{i}.json').read_text()) for i in P['search_ids']]
    audit=dict(completion=completion,protected=protected,all_comparisons_cpu=True,
               searches=sum(len(s['searches']) for s in traces),
               proposals=sum(len(t['proposals']) for s in traces for t in s['searches']),
               exhaustive_candidate_audits=sum(p['exact_audited'] for s in traces for t in s['searches'] for p in t['proposals']),
               accepted=sum(len(t['accepted']) for s in traces for t in s['searches']),
               nonmonotonic_exact_candidates=sum(not p['exact']['rate_monotonic'] for s in traces for t in s['searches'] for p in t['proposals'] if p['exact_audited']),
               source_seconds_sum=sum(json.loads((OUT/'sources'/f'{i}.json').read_text())['seconds'] for i in P['direct_ids']))
    save_json(ASSET/'summary.json',dict(created=now(),means=means,comparisons=comparisons,audit=audit))
    write_csv(ASSET/'paired_gains.csv',per_source);write_csv(ASSET/'comparisons.csv',comparisons);write_csv(ASSET/'proxy_vs_actual.csv',proxy)
    # Fixed charts, all frozen sources, no favorable-case filtering.
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    methods=['fixed','predicted_uniform','controller','soft_teacher','hard_teacher','soft_teacher_mean','best_uniform_gt']
    english=['Fixed alpha','CNN mean alpha','CNN regional','Soft teacher','Hard teacher','Soft teacher mean','GT-best scalar']
    for ax,rate in zip(axes,RATES):
        vals=[means['dev80'][str(rate)][m] for m in methods]
        ax.barh(np.arange(len(vals)),vals,color=['#999999','#6a9ed3','#e49d52','#c85d66','#a885c4','#64a99a','#333333'])
        ax.set(yticks=np.arange(len(vals)),yticklabels=english,title=f'Dev N=80, {rate} bpp',xlabel='Whole-image LPIPS (lower is better)')
        ax.invert_yaxis();ax.set_xlim(max(0,min(vals)-.012),max(vals)+.01)
        for y,v in enumerate(vals):ax.text(v+.0003,y,f'{v:.4f}',va='center',fontsize=8)
    fig.savefig(ASSET/'teacher_dev80.png',dpi=180);fig.savefig(ASSET/'teacher_dev80.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,rate in zip(axes,RATES):
        for method,label,marker in [('soft_teacher','Soft teacher','o'),('hard_teacher','Hard teacher','x'),('joint_search','Whole-image search','s')]:
            vals=[lookup[i,rate,'best_uniform_gt']['interp_lpips']-lookup[i,rate,method]['interp_lpips'] for i in P['search_ids']]
            ax.plot(np.arange(8),vals,marker=marker,label=label)
        ax.axhline(0,color='black',lw=.8);ax.set(xticks=np.arange(8),xticklabels=P['search_ids'],title=f'Frozen first 8 sources, {rate} bpp',ylabel='GT-best scalar LPIPS - method LPIPS')
        ax.tick_params(axis='x',rotation=45);ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(ASSET/'search8_gains.png',dpi=180);fig.savefig(ASSET/'search8_gains.pdf');plt.close(fig)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    visuals=[]
    rows={r['id']:r for r in manifest()}
    for ident in P['search_ids'][:3]:
        lr,gt,b,s=assets(rows[ident])
        for rate in RATES:
            folder=OUT/'images'/ident/str(rate)
            scalar=lookup[ident,rate,'best_uniform_gt']
            images=[gt,Image.open(io.BytesIO(encode(blend(b,s,scalar['alpha']),scalar['quality']))).convert('RGB')]
            images += [Image.open(folder/f'{m}.jpg').convert('RGB') for m in ('soft_teacher','hard_teacher','joint_search')]
            images += [Image.open(RUN/f'dev/best/images/{ident}/{rate}/controller.jpg').convert('RGB')]
            labels=['HR reference','GT-best scalar','Soft teacher','Hard teacher','Whole-image search','CNN regional']
            methods=[None,'best_uniform_gt','soft_teacher','hard_teacher','joint_search','controller']
            width=320;canvas=Image.new('RGB',(width*6,810),'white');draw=ImageDraw.Draw(canvas)
            x0=(gt.width-384)//2;y0=(gt.height-384)//2
            for k,(im,label,method) in enumerate(zip(images,labels,methods)):
                draw.text((k*width+5,5),label,font=font,fill='black')
                if method:
                    r=lookup[ident,rate,method]
                    draw.text((k*width+5,25),f"Q={r['quality']} bpp={r['bpp']:.4f}",font=font,fill='black')
                thumb=im.copy();thumb.thumbnail((width,260));canvas.paste(thumb,(k*width,55))
                roi=im.crop((x0,y0,x0+384,y0+384));roi.thumbnail((width,width));canvas.paste(roi,(k*width,330))
            for k,method in [(2,'soft_teacher'),(3,'hard_teacher'),(4,'joint_search')]:
                amap=Image.open(folder/f'{method}_alpha.png').convert('RGB');amap.thumbnail((width,145));canvas.paste(amap,(k*width,660))
            file=f'{ident}_{rate}_fixed_center.png';canvas.save(ASSET/file);visuals.append((ident,rate,file))
    # Markdown tables and data-driven factual statements.
    def comparison_table(subset,pairs):
        text='| bpp | 方法相对参照的LPIPS改善 | 均值 [描述性95%区间] | 中位数 | 改善图数 | 严格实测 N / 均值 |\n|---:|---|---:|---:|---:|---:|\n'
        for rate in RATES:
            for method,baseline in pairs:
                c=next(c for c in comparisons if c['subset']==subset and c['target']==rate and c['method']==method and c['baseline']==baseline)
                measured=f"{c['measured_mean']:+.6f}" if c['measured_mean'] is not None else '不可比'
                text+=f"| {rate} | {NAMES[method]} vs {NAMES[baseline]} | {c['mean']:+.6f} [{c['lo']:+.6f}, {c['hi']:+.6f}] | {c['median']:+.6f} | {c['improved']}/{c['n']} | {c['n_strict']} / {measured} |\n"
        return text
    def means_table(subset):
        text='| 方法 | 0.4541 bpp LPIPS↓ | 1.1334 bpp LPIPS↓ |\n|---|---:|---:|\n'
        for method in means[subset][str(RATES[0])]:
            text+=f"| {NAMES[method]} | {means[subset][str(RATES[0])][method]:.6f} | {means[subset][str(RATES[1])][method]:.6f} |\n"
        return text
    evidence=[]
    for rate in RATES:
        soft=next(c for c in comparisons if c['subset']=='dev80' and c['target']==rate and c['method']=='soft_teacher' and c['baseline']=='soft_teacher_mean')
        hard=next(c for c in comparisons if c['subset']=='dev80' and c['target']==rate and c['method']=='hard_teacher' and c['baseline']=='best_uniform_gt')
        joint=next(c for c in comparisons if c['subset']=='search8' and c['target']==rate and c['method']=='joint_search' and c['baseline']=='best_uniform_gt')
        evidence.append(f"- **{rate} bpp：** 软标签教师相对自己的均值统一强度，平均改善 {soft['mean']:+.6f}，改善 {soft['improved']}/80；局部最低代价教师相对逐图最佳统一强度，平均改善 {hard['mean']:+.6f}，改善 {hard['improved']}/80；整图复评搜索在固定8图上相对逐图最佳统一强度改善 {joint['mean']:+.6f}，改善 {joint['improved']}/8。")
    proxytext=[]
    for rate in RATES:
        group=[r for r in proxy if r['target']==rate]
        proxytext.append(f"- {rate} bpp：独立区域 spatial 代价预计硬教师相对同一最佳统一强度改善平均 {np.mean([r['proxy_spatial_gain'] for r in group]):+.6f}；实际组合、平滑并重新整图编码后，标准整图 LPIPS 改善平均 {np.mean([r['actual_whole_gain'] for r in group]):+.6f}。")
    visualtext='\n'.join(f'- {i} / {r} bpp：[固定中心对照](teacher_diagnostic_v1_assets/{f})。' for i,r,f in visuals)
    conclusions='''**结论需要按码率区分，不能把本轮失败统一归因于教师不准确。**

- **低码率：当前独立区域监督存在需要修订的迹象。** 绕过CNN后，软教师仍平均不如自己的均值统一强度；硬选择也未解决这一问题。固定8图上，加入整图反馈的搜索能超过现有软教师，支持先改进监督构造再训练。
- **中码率：当前教师本身有明显区域收益，学生没有充分兑现。** 软/硬教师在80图上均超过逐图五档最佳统一强度；固定8图上，单轮整图搜索并未平均超过现有软教师。因此中码率应同时检查学习、目标转换与泛化，不能只更换教师生成方式。
- **联合搜索的收益不是可学习性证明。** 该搜索使用HR反馈且保留起点；搜索收益的非负性受算法保证。结果仅说明当前子集存在可搜索的控制空间，不保证LR可预测，也不保证换标签重训后的实际收益。
'''
    report=f'''# Step1：教师标签诊断报告

报告时间：{now()}。本轮只诊断既有教师监督，没有重新训练、重新生成SR或读取DIV2K-valid保留测试图。所有LPIPS越低越好。

## 1. 本轮实际回答的问题

先绕过CNN，直接把当前区域代价转换为强度图，检查教师本身是否有用；再用固定开发子集执行“修改区域→重新编码整图→检查最终整图LPIPS→决定接受”的搜索，检查这种反馈能否修正当前监督近似。

本轮直接评价全部80张开发图，两档预算共160个源图×预算条件。联合区域搜索固定为开发清单前8张：{', '.join(P['search_ids'])}，两档共16个条件。子集在新教师结果产生前冻结，没有按失败大小或收益挑图。旧开发集已用于选模，本轮也读取HR进行标签诊断，不是独立泛化验证。

## 2. 主要观察

{conclusions}

{chr(10).join(evidence)}

上述数值用于判断当前标签管线与实际输出是否一致，不应直接等同于“修复后训练一定有效”。逐图GT选择与区域搜索具有乐观性，尤其搜索保留统一起点并只接受改善，因此搜索收益非负由算法设计保证；应看幅度和覆盖图数，不能仅凭非负或其区间声称泛化成立。

## 3. 方法定义与隔离

| 方法 | 实际操作 | 诊断目的 |
|---|---|---|
| 软标签直接解码教师 | 当前代价按温度0.02转换概率，对五档α取期望，再沿用sigma16平滑；不经过CNN | 检查现有监督分布直接解码后的质量；未另行优化训练TV项 |
| 局部最低代价教师 | 每格选择当前五档代价最小的α，再按同一方式平滑 | 检查除去软概率平均后，独立区域决策是否有效 |
| 软教师图的均值统一强度 | 将上述软教师的平滑图取像素平均，整图采用同一值 | 保持图像平均强度，移除空间分配 |
| 逐图GT最佳统一强度 | 每图每预算在五档统一强度中，以最终整图LPIPS选最好者 | 更强的GT辅助诊断参照；不是部署基线 |
| 整图复评区域搜索 | 从上述最佳统一强度出发，对每格尝试0/0.5/1，逐次重新整图编码和评价，只接受大于1e-5的改善 | 检查加入实际组合反馈后能获得多少区域控制收益 |
| 固定α / CNN / CNN均值 | 复用Step1已冻结的输出和Q选择，统一用CPU重新评价LPIPS | 与现有训练结果衔接，并移除CPU/GPU后端差异 |

软教师是当前监督分布的直接解码，不等于完整“交叉熵+TV”损失下的最优解；硬教师是辅助诊断，不是本轮CNN实际监督目标。当前CNN没有量化响应输入；本轮没有改变这一事实。

## 4. 全部80图：直接教师是否可靠

{means_table('dev80')}

{comparison_table('dev80',pairs80)}

正改善表示表中方法优于参照。改善图数使用1e-5阈值。区间为5000次源图配对bootstrap，仅描述这些已复用开发图；未覆盖训练随机性、多重比较、GT优化和选模的不确定性。

![80图教师评价](teacher_diagnostic_v1_assets/teacher_dev80.png)

## 5. 固定8图：整图复评是否提供额外价值

{means_table('search8')}

{comparison_table('search8',pairs8)}

![固定8图逐图收益](teacher_diagnostic_v1_assets/search8_gains.png)

本轮仅一轮固定种子坐标搜索。每格包括当前解和0/0.5/1候选；若初始α为0.25或0.75，未修改区域保留该值。候选先用当前Q邻域与二分查询寻找实际码率括点，任何拟接受修改都必须完整扫描Q=1..100，再按共同目标bpp重新计算整图LPIPS确认。未接受候选可能受快速码率括点遗漏影响，搜索结果是可行参考，不是区域控制上界或全局最优解。

## 6. 局部代价预计改善，能否兑现为最终改善

{chr(10).join(proxytext)}

这里spatial代价与标准整图LPIPS不是同一个聚合实现，不应把两者绝对数值视为完全一致。方向对照揭示的是“独立区域标签目标→实际组合后评价”的整体落差，不能独自区分JPEG全局Q耦合、平滑、特征边界与指标聚合各自贡献。

## 7. 码率、数值与完整性验证

- 首要比较是在真实JPEG Q曲线的目标两侧点之间，沿实际bpp插值整图LPIPS，不外推；插值值不是一张实际可传输JPEG的分数。
- 另存最近整数Q的实际JPEG结果。严格实测配对要求双方目标误差≤2%、双方bpp差≤目标2%；各对有效图集不同，严格实测均值不能直接横向排名。
- 继承JPEG 4:4:4、optimize=False、progressive=False、RGB uint8 round混合；256HR网格含边缘小块；沿用原始冻结SR，文件头计入bpp。
- CPU缓存HR特征实现与标准LPIPS直接调用的最大差 {completion['max_cached_standard_difference']:.10g}；在80图的B/ODTSR/固定α回放中，与原GPU插值LPIPS最大差 {completion['max_cpu_gpu_interp_difference']:.10g}，实测LPIPS最大差 {completion['max_cpu_gpu_measured_difference']:.10g}。因此本报告全部比较统一采用CPU指标：额外回放全部160组CNN区域及160组CNN均值输出，核对重构图像像素、实际字节码率与原始插值权重后重新计算。原GPU分数仅保留为数值差异审计，不混入比较。
- 完成 {audit['searches']} 条区域搜索、{audit['proposals']} 个候选；其中 {audit['exhaustive_candidate_audits']} 个候选经过完整Q扫描复核，接受 {audit['accepted']} 次区域修改。已复核候选中检测到非单调码率曲线 {audit['nonmonotonic_exact_candidates']} 条。
- 对 {protected['files']} 个冻结文件做SHA256复核，所有数据、权重、输入清单和冻结代码保持一致。运行期间原训练报告 `Step1_区域控制器训练实验报告.md` 文本发生修改，触发了后台末尾保护检查，因而原自动汇总没有启动；该文本修改如实保留在[保护审计](../runs/teacher_diagnostic_v1/protected_verified.json)，没有覆盖或改写为“全部文件未变”。确认没有数据/权重/代码变动后完成汇总。本轮CPU运行，CUDA不可见。
- 首次诊断曾发现并行JPEG共享Pillow图像的参数竞争，已废弃并归档该次全部分数。当前采用每线程独立图像副本，Q=1..100的并行/串行编码逐字节一致；全部正式结果来自修复后的重跑。

## 8. 固定样例

展示固定子集前三张、两档预算，不按结果筛选。每图列为HR、GT最佳统一强度、软教师、硬教师、整图搜索、CNN区域控制；中间为固定几何中心384HR像素ROI，显示时统一缩放；下方给出三种教师强度图。JPEG列标注实际Q/bpp，未满足严格门槛的图示不自动成为同码率证据。

{visualtext}

## 9. 解释边界与后续决策

本轮能直接检查“绕过CNN后现有标签是否可靠”，以及“把整图反馈纳入搜索能否改善教师”。两种教师还同时存在软/硬转换、平滑、目标聚合、GT搜索等差异，不能据此认定所有问题仅由JPEG重编码一项造成，也不能保证重训后超过统一α。

应优先根据第4—6节检查现有教师是否需要修订。若联合搜索仍只带来很小增量，需先判断这种混合控制的区域收益空间是否值得学习；若出现明确收益，再制作与实际执行一致的训练标签，并单独验证LR与量化响应能否预测。保留测试集继续封存，不在本轮诊断中使用。

## 10. 复现入口

- [冻结诊断协议](../configs/teacher_diagnostic_v1.json)
- [逐方法原始指标](../runs/teacher_diagnostic_v1/metrics.json)、[完成记录](../runs/teacher_diagnostic_v1/completion.json)、[输入保护复核](../runs/teacher_diagnostic_v1/protected_verified.json)
- [汇总JSON](teacher_diagnostic_v1_assets/summary.json)、[逐图配对CSV](teacher_diagnostic_v1_assets/paired_gains.csv)、[局部代理与整图结果CSV](teacher_diagnostic_v1_assets/proxy_vs_actual.csv)
- 各源图搜索轨迹：`runs/teacher_diagnostic_v1/images/<ID>/<bpp>/search_trace.json`；教师强度网格、融合PNG与实测JPEG保存在同目录。
- [诊断脚本](../scripts/diagnose_teacher.py)、[报告脚本](../scripts/report_teacher_diagnostic.py)。原始任务日志：`runs/teacher_diagnostic_v1/run.log`。
'''
    REPORT.write_text(report)
    print(json.dumps(dict(means=means,audit=audit),ensure_ascii=False,indent=2))
    print('REPORT',REPORT)


if __name__=='__main__':main()
