# 超分辨率图像的 JPEG 质量提升实验

| 内容 | 位置 |
| --- | --- |
| 第一轮的 JPEG 码率扫描、LPIPS 和区域对照 | [脚本](20261022_ODTSR_jpeg/odtsr_jpeg_round1/scripts) · [配置](20261022_ODTSR_jpeg/odtsr_jpeg_round1/configs) · [运行记录](20261022_ODTSR_jpeg/odtsr_jpeg_round1/runs) |
| 第二轮的控制器训练、消融、跨模型评估 | [脚本](20261022_ODTSR_jpeg/odtsr_jpeg_round2/scripts) · [配置](20261022_ODTSR_jpeg/odtsr_jpeg_round2/configs) · [运行记录](20261022_ODTSR_jpeg/odtsr_jpeg_round2/runs) |
| 论文 v4 的表格、图例、逐图数据与复核脚本 | [数据与脚本](SR_to_JPEG_writing/提质量letter_v4/analysis) · [图例](SR_to_JPEG_writing/提质量letter_v4/figures) · [PSNR、LPIPS 对照](SR_to_JPEG_writing/提质量letter_v4/figure_review) |

第二轮的 [manifest.json](20261022_ODTSR_jpeg/odtsr_jpeg_round2/configs/manifest.json) 记录了 DIV2K 训练集内部 720 张训练图与 80 张开发图的划分。80 张开发图同时用于选模和评估。图 4(a) 使用第一轮的验证图 0805。

## 从存档复核

在仓库根目录用 Python 3.10 或更高版本执行。第一条核对两轮存档、ODTSR 八档曲线、六种超分模型转移结果和 JPEG 个例的字节数与哈希值。后两项复算会刷新当前检出的 CSV 和 LaTeX 表格行。

```bash
python3 -B SR_to_JPEG_writing/提质量letter_v4/analysis/verify.py
python3 -B SR_to_JPEG_writing/提质量letter_v4/analysis/regions.py
python3 -B SR_to_JPEG_writing/提质量letter_v4/analysis/results.py
python3 -B SR_to_JPEG_writing/提质量letter_v4/analysis/ablation.py
```

各实验目录的 `runs/` 保留原始配置对应的日志、逐图指标、可用的项目检查点、特征和标签。第二轮 `runs/区域控制器稳定性-第三步/` 保存 CNN(II) 检查点与 ODTSR 八档 JPEG 结果，`runs/backbone_quality/` 保存跨模型评估和逐图记录。论文的补测端点见 `analysis/additional_scores.csv`，后续逐图 PSNR 回放见 `figure_review/curves_per_source.csv`。

## 从原始图像重跑

完整训练和生成需要 [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)、各超分 backbone 的发布权重、PyTorch、Pillow/libjpeg 和 LPIPS-Alex v0.1。量化响应脚本还需要 NumPy、g++ 与 libjpeg 开发库。仓库包含用于核对的原始个例及其输出。完整数据集、批量 SR/编码图像缓存、依赖安装目录及第三方大权重从原始来源或已有实验环境恢复。按两轮 `configs/manifest.*` 和脚本装配路径。部分训练脚本、日志和配置保留原服务器绝对路径，迁移时按本地环境调整调用路径。第一轮 [环境快照](20261022_ODTSR_jpeg/odtsr_jpeg_round1/environment) 记录了原环境的版本和安装来源。

上游项目入口见 [ODTSR](https://github.com/RedMediaTech/ODTSR)、[TSD-SR](https://github.com/Microtreei/TSD-SR)、[CODSR](https://github.com/Chanson94/CODSR)、[PiSA-SR](https://github.com/csslc/PiSA-SR)、[FreqOrtho-SR](https://github.com/sonhm3029/FreqOrtho-SR)、[FiDeSR](https://github.com/Ar0Kim/FiDeSR)、[ResShift](https://github.com/zsyOAOA/ResShift) 和 [VOSR](https://github.com/cswry/VOSR)。PiSA-SR 和 FiDeSR 按上游说明获取，放在第二轮目录下的 `backbone_optionals/`。模型权重的历史路径见[模型放置记录](20261022_ODTSR_jpeg/模型文件放置说明.txt)，其中对旧归档包所含文件的描述以旧包为准。
