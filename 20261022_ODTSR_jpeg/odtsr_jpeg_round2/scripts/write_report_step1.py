"""Render the completed-run report from the audited saved results."""
import csv
from common import *

OUT=ROOT/'reports/step1_report_assets'
a=json.loads((OUT/'audit.json').read_text())
names={'B':'Bicubic','S':'原始 ODTSR','fixed':'预算对应固定 α','predicted_uniform':'预测统一 α','controller':'预测区域 α'}
means={(x['target'],x['method']):x for x in a['means']}
metrics=json.loads((RUN/'dev/best/metrics.json').read_text())
index={(r['id'],r['target'],r['method']):r for r in metrics}
mean_table='\n'.join(f"| {names[m]} | {means[RATES[0],m]['lpips']:.6f} | {means[RATES[1],m]['lpips']:.6f} |" for m in names)
gain_table='\n'.join(f"| {s['target']:.4f} | {names[s['baseline']]} | {s['gain']:+.6f} | [{s['ci_low']:+.6f}, {s['ci_high']:+.6f}] | {s['median']:+.6f} | {s['wins']}/80 |" for s in a['comparisons'])
strict_table='\n'.join(f"| {s['target']:.4f} | {names[s['baseline']]} | {s['n_strict']} | {s['strict_gain']:+.6f} |" for s in a['comparisons'])
visual_table='\n'.join(f"| {v['id']} | {v['target']:.4f} | {'开发清单前三张，未按效果筛选' if v['selection']=='fixed_manifest_order' else '事后按低码率相对预测统一 α 的最差/最好收益选择'} | [对照图](step1_report_assets/{v['path']}) |" for v in a['visuals'])
alpha=list(csv.DictReader((OUT/'alpha_statistics.csv').open()))
alpha_table='\n'.join(f"| {rate:.4f} | {np.mean([float(r['mean']) for r in alpha if float(r['target'])==rate]):.4f} | {np.mean([float(r['spatial_std']) for r in alpha if float(r['target'])==rate]):.4f} |" for rate in RATES)
worst=a['worst_case']; best=a['best_case']
w=index[worst['id'],worst['target'],'controller'];u=index[worst['id'],worst['target'],'predicted_uniform']
text=f'''# ODTSR round2 Step1：区域强度控制器实验报告

报告日期：2026-11-09。实验完成时间：2026-11-07 18:57:28（Asia/Shanghai）。本报告复核既有训练产物，未重新训练、未占用 GPU、未评价独立保留测试图。

## 1. 是否正常完成，以及最主要的结果

**按本次冻结并启动的训练方案，实验已正常完成。** 800 张 ODTSR 缓存、800 份区域监督、30 个 epoch、5,400 次优化器更新和最终开发集导出均齐全。最佳权重为 **epoch 10**，末轮权重为 epoch 30。

**相对原始 ODTSR，压缩后感知指标改善；但区域化本身尚未表现出稳定额外价值。** 在 80 张开发图的共同目标 bpp 插值结果上：

- 0.4541 bpp：相对原始 ODTSR，LPIPS 平均降低 **0.022146**；相对预测统一 α，反而升高 **0.005896**，80 张中仅 **17 张**改善。
- 1.1334 bpp：相对原始 ODTSR，LPIPS 平均降低 **0.017058**；相对预测统一 α，仅降低 **0.000393**，配对区间跨 0，80 张中 **38 张**改善。
- 训练损失一直下降，但 epoch 20/30 的整图开发 LPIPS 均差于 epoch 10。不能把拟合教师更好理解为最终压缩质量更好。

因此，本轮支持“输出强度调整比始终采用完整 ODTSR 更合适”，**尚不支持“学习空间强度分配稳定优于统一强度”，也没有证明节省生成计算**。开发集用于选择检查点，所有结果均不应写成独立测试结论。

## 2. 本轮实现与当前任务文档的差异

本轮执行依据是启动时保存的[训练方案](Step1_区域控制器训练方案.md)和[冻结配置](../configs/protocol.json)。本次对照您打开的 [ODTSR-round2-Step1明确任务.md](/home/xjy/20261022_ODTSR/20261022_ODTSR_Upload/ODTSR-round2-Step1明确任务.md) 后，需明确以下差异：

| 项目 | 当前任务文档的目标 | 实际完成情况 |
|---|---|---|
| 数据划分 | 700 train / 100 validation | **720 train / 80 dev**，固定源图划分 |
| 控制器输入 | LR + bpp + 量化响应 | **仅 LR RGB + bpp**；无显式量化响应输入，也未做该模态消融 |
| 教师图 | 区域强度教师图 α* | 五档统一强度图的区域代价形成软标签，**并非联合搜索得到的区域最优教师图** |
| 生成控制 | 只在选中区域调用昂贵 ODTSR | **所有源图均完整运行 ODTSR 后做输出混合**；没有区域跳过执行 |
| 质量评价 | LPIPS、DISTS；MUSIQ、MANIQA 辅助 | 已测 LPIPS 与 JPEG 实际 bpp；其余指标未测 |
| 计算成本 | 端到端与 SR 时延、FLOPs/MACs、峰值显存 | 有任务与批处理日志时间；未做部署条件下的成对成本测量 |

**本次执行方案未覆盖上述完整目标，不能把流水线完成写成全部 round2 任务完成。** 本报告保留实际划分和模型定义，不将未执行内容补写成已完成。若后续改为 700/100 或加入量化响应，必须作为新实验版本记录，不能直接沿用本次结果声称对应新设置。

## 3. 数据、模型与训练方式

DIV2K train 共 800 对 HR / 官方 bicubic ×4 LR，编号 0001–0800。Random(20261106) 打乱源图，前 80 张为 dev，其余 720 张训练；同一源图的区域和预算不跨集合。[源图清单](../configs/manifest.json)及其哈希已复核。正式训练不使用 DIV2K valid；旧图 0830 仅做隔离的工程冒烟，相关权重不进入本轮正式模型。

冻结上一轮 ODTSR，使用 CFG=1、fidelity=1、seed=42、空提示、wavelet 对齐、latent tile=64/stride=48 与层级 CPU offload 生成 S。由 LR 得到 bicubic 图 B，控制器输出 α 后构造 `Y = round(B + α·(S−B))`，再编码完整 Y。

### 区域监督如何产生

预算为 0.4541 / 1.1334 bpp；候选 α 为 0/.25/.5/.75/1。每档统一 α 输出均完整扫描 JPEG Q=1..100，根据真实字节数在目标 bpp 两侧找编码点。对其 spatial LPIPS-Alex v0.1 热图按 bpp 线性插值，再按 256×256 HR 网格取均值，保留右下不完整区域。

这使候选 α 改变后，JPEG Q 也重新依据该候选的真实输出确定，**没有直接复用原 ODTSR 的 Q 或收益标签**。但标签仍来自“整图统一 α”的五张图；拼接为局部变化 α 后，整图编码与相邻区域的影响可能改变。它是独立区域代价近似，不是联合区域 oracle。

软标签为 `softmax(−(cost−min(cost))/0.02)`。800 张图的两档标签均有效；训练使用 720 张源图、1,440 个源图×预算样本，无因码率不可达而删去的训练样本。开发图的标签也已生成，但训练样本筛选只读取 train 源图；开发选模依据实际控制输出的整图质量。

### 网络与优化

控制器含 **161,117 个参数**。六层 stride=2 卷积，通道 24/32/48/64/64/64，GroupNorm + SiLU，再由卷积头输出五档 logits。输入为 RGB 与归一化 log-bpp 条件；输出为概率加权的连续 α∈[0,1]，每格对应 64 LR / 256 HR 像素。复制为全图后以 sigma=16 HR 的 Gaussian 平滑。

损失为区域面积加权软标签交叉熵 + 0.01×TV(α)。AdamW，初始 lr=2e-4、weight_decay=1e-4、cosine 衰减，累积 8 个整图/预算样本更新一次，梯度裁剪阈值 1。训练 30 epoch，每轮 180 次更新，总计 5,400 次。固定单个训练种子，未运行多种子重复。

## 4. 运行过程和完成证据

| 阶段 | 时间（Asia/Shanghai） | 证据 |
|---|---|---|
| 当前有效流水线启动 | 11-06 18:41:35 | [launch.json](../runs/step1/launch.json) |
| 800 张 SR 完成 | 11-07 17:51:52 | [sr_complete.json](../runs/step1/sr_complete.json) |
| 800 份标签完成 | 11-07 17:52:00 | [labels_complete.json](../runs/step1/labels_complete.json) |
| 第一次正式参数更新 | 11-07 17:52:24 | [训练日志](../runs/step1/logs/train.log) |
| 最佳模型复评与导出完成 | 11-07 18:57:28 | [training_complete.json](../runs/step1/training_complete.json) |

总墙钟约 **24 小时 16 分钟**，主要用于 ODTSR 缓存；首次正式更新到最终导出约 **65 分钟**，其中包含开发验证和图像保存，不能当成纯训练或单图部署时延。

使用 GPU 0/4 生成缓存，GPU 3 构造监督并训练。最初 18:29 曾使用 GPU 1，但其在模型加载期间新增其他用户任务，于 18:40 主动停止本任务并改用 GPU 4。pipeline 日志中的首次 `KeyboardInterrupt` 对应这一人工切换；之后有效运行正常完成，没有训练 NaN/OOM 或未结束进程的证据。

两个 SR 分片的日志计时分别为 75,845.91 / 83,122.35 秒，各处理 400 张；这是现有 offload 与共享机器环境下的批处理时间，不是“区域跳过节省计算”的实验结果。

本次 CPU 审计复核了：800 张 SR PNG 的结构/尺寸与教师记录 SHA256；800 份标签的有限值、形状和面积；30 轮历史；best/latest 的协议哈希、有限权重与优化器步数；四次开发评价各 800 条记录；160 张最终 JPEG 的真实字节数及保存 Q 的逐字节重编码一致性。best 复评与 epoch 10 的全部 JSON 记录完全一致。

另对开发清单前三张、两档预算进行 CPU 重载推理；α 与原 GPU 导出的最大绝对差为 **{max(x['max_abs_alpha_diff'] for x in a['inference_cpu_samples']):.8f}**，并非逐位一致。本报告保持原 GPU 导出与评价，不用 CPU 结果替换正式结果。详见[审计记录](step1_report_assets/audit.json)。

## 5. 训练曲线与检查点选择

| Epoch | 训练损失 | 开发整图插值 LPIPS，两预算均值↓ |
|---:|---:|---:|
| 1 | 1.496268 | 未评估 |
| 10 | 1.216746 | **0.254939** |
| 20 | 1.135298 | 0.255448 |
| 30 | 1.119962 | 0.255781 |

![训练与开发曲线](step1_report_assets/training_curves.png)

只在预设的 10/20/30 epoch 进行完整选模，最佳为其中的 epoch 10，不代表第 1–9 或其余未评估 epoch 一定更差。训练拟合持续改善而开发输出指标变差，与过拟合或监督近似和最终目标不一致相容；本轮尚未用实验区分这些原因。

## 6. 压缩后质量结果

所有质量数值均为 LPIPS-Alex v0.1，越小越好。最终评价使用非 spatial 的标准整图 LPIPS，不以局部标签均值冒充整图质量。JPEG 为 4:4:4、optimize=False、progressive=False；实际 bpp 包含文件头。

### 共同目标 bpp 上的插值比较

对每种方法独立扫描 Q，并在目标两侧真实 bpp 点插值 LPIPS，不外推。以下两档预算、五种方法均有共同 **80/80** 张图，无缺失或惩罚分数介入。**插值值并非某一张实际 JPEG 的实测分数。**

| 方法 | 0.4541 bpp，LPIPS↓ | 1.1334 bpp，LPIPS↓ |
|---|---:|---:|
{mean_table}

固定 α 沿用上一轮选择：低码率 .5、中码率 .75。预测统一 α 为“当前区域控制器的平滑 α 图取像素平均后用于整图”，它保留图像级强度选择、移除空间分配；不是另训的全局控制器。该对照是判断区域化额外价值的重要参照。

定义收益 `Δ = LPIPS(对照) − LPIPS(区域控制)`，正值代表区域控制更好：

| 目标 bpp | 对照 | 平均 Δ | 描述性 95% 区间 | Δ 中位数 | 改善图数 |
|---:|---|---:|---|---:|---:|
{gain_table}

区间为本报告事后新增的源图配对 bootstrap，5,000 次，seed=20261109，逐源图等权。它们**未校正开发集选模、训练种子或多重比较**，仅描述当前选定模型在这 80 张图上的差异，不能解释为独立泛化显著性。

![各对照的配对收益](step1_report_assets/paired_gains.png)

低码率下空间分配相对预测统一 α 有明显负向描述性结果；中码率下均值收益很小、区间跨 0，且中位数为负、改善图数不足一半。综合两档预算，尚未建立稳定的区域化增益。

### 实际 JPEG 的严格同码率配对

每种方法按实际字节选最接近目标的整数 Q，选择 Q 不使用 LPIPS。表中每一对要求双方相对目标误差≤2%，且双方实际 bpp 差≤目标的2%。各对照的有效图集不同，N 不同，不能横向把这些均值当作共同图集排名。

| 目标 bpp | 对照 | 严格配对 N/80 | 实测平均 Δ |
|---:|---|---:|---:|
{strict_table}

实测结果与插值复核方向一致：相对原始 ODTSR 有收益，低码率相对统一控制更差。完整来源见[逐图配对数据](step1_report_assets/per_source_gains.csv)、[原始评价](../runs/step1/dev/best/metrics.json)。

## 7. 强度图、固定样例与失败案例

下面统计基于未平滑的区域网格，按各区域实际面积加权后逐图等权汇总；平均空间标准差用于描述图是否变化，不代表这些变化有用。

| 目标 bpp | 平均 α | 平均图内空间标准差 |
|---:|---:|---:|
{alpha_table}

视觉图固定为 GT、ODTSR JPEG、固定 α JPEG、预测统一 α JPEG、区域控制 JPEG、α 图。上排为整图缩略图，下排为几何中心 **384×384 原像素区域**；各 JPEG 列标出实际 Q/bpp。JPEG 最近码率点可能未满足2%门槛，图示不自动等于严格同码率证据。

前三张取开发清单的固定顺序 0152、0784、0283，未按当前指标筛选；另给出低码率相对预测统一 α 最差/最好的事后案例，并明确其筛选方式。中心 ROI 只提供固定局部观察，未保证覆盖指标变化最大的位置，也不等于已做系统接缝审计或人工盲评。

| 图像 | 目标 bpp | 选择方式 | 图像链接 |
|---|---:|---|---|
{visual_table}

![固定样例 0152，低码率](step1_report_assets/0152_0.4541_fixed_manifest_order.png)

**失败案例 {worst['id']}，0.4541 bpp：** 区域控制插值 LPIPS 为 {w['interp_lpips']:.6f}，预测统一 α 为 {u['interp_lpips']:.6f}，收益为 **{worst['gain']:+.6f}**。对应实际编码 bpp 分别为 {w['bpp']:.6f}/{u['bpp']:.6f}。α 图存在清楚的空间变化，但这种变化没有转化为更低的整图 LPIPS；不能用“图像中的强度有结构”替代最终质量判断。

![低码率事后最差案例](step1_report_assets/{worst['id']}_0.4541_posthoc_worst.png)

相对地，低码率事后最佳案例为 {best['id']}，收益 {best['gain']:+.6f}。两种极端案例均只作诊断，不改变全体 80 图的结论。

## 8. 结论边界与下一步

本轮已证明代码、数据、训练和输出评估流程可以完整运行，并得到可用的 α 控制器权重；相对“完整 ODTSR 输出不调强度”的改进不能自动归因于区域策略，因为更简单的统一强度也能带来收益。

优先建议是保留预测统一 α / 固定 α 对照，再改进区域策略。可检验的方向包括：让教师候选在区域组合后重新执行整图 JPEG 与评价，缩小独立区域代价近似的偏差；按当前任务定义加入 LR 可取得的量化响应并做同训练条件消融；对空间分配施加相对统一策略的约束。这些是待检验假设，不是已确认的失败原因。

如果下一阶段目标是降低计算成本，需要单独实现“先预测、后只生成选定区域”的执行路径，处理上下文与接缝，并实际测量质量—时延折中。当前完整 SR 缓存后混合的代码无论 α 多小都已付出完整生成开销。

DISTS、MUSIQ、MANIQA、部署端到端时延、SR 时延、FLOPs/MACs、峰值显存和多种子结果均未由本轮给出；不填推测数值。冻结新方案后再使用独立保留测试集，避免在其结果上反复选择结构或超参数。

## 9. 文件与复现入口

- [最佳权重 best.pt（epoch 10）](../runs/step1/checkpoints/best.pt)，SHA256：`{a['checkpoint_sha256']['best']}`。
- [末轮权重 latest.pt（epoch 30）](../runs/step1/checkpoints/latest.pt)，SHA256：`{a['checkpoint_sha256']['latest']}`。
- [训练历史](../runs/step1/history.jsonl)、[最终摘要](../runs/step1/dev/best/summary.json)、[审计与统计](step1_report_assets/audit.json)。
- 全部 160 组 α 网格、强度图、混合 PNG 和 JPEG 位于 `runs/step1/dev/best/images/<ID>/<bpp>/`。
- [CPU 审计与图表脚本](../scripts/report_step1.py)、[Markdown 生成脚本](../scripts/write_report_step1.py)。本次没有重新计算 GPU LPIPS；表格来源是已保存的正式评价记录。

训练完成后只生成 α 图：

```bash
cd /mnt/hdd0/xjy/odtsr_jpeg_round2
/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python scripts/infer_controller.py \\
  --checkpoint runs/step1/checkpoints/best.pt \\
  --lr path/to/LR.png --bpp 0.4541 --out path/to/output
```

可选 `--sr path/to/SR.png` 导出混合图。推理仅支持本轮验证过的两档目标预算；跨码率泛化尚未验证。
'''
dest=ROOT/'reports/Step1_区域控制器训练实验报告.md'
dest.write_text(text)
print(dest)
