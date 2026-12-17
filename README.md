# 超分辨率图像的 JPEG 质量提升实验

## 先看两轮实验

第一轮做 JPEG 码率扫描和区域对照。第二轮训练区域控制器，再做消融和跨模型评估。两轮的脚本、配置和运行记录如下。

| 内容 | 位置 |
| --- | --- |
| 第一轮的 JPEG 码率扫描、LPIPS 和区域对照 | [脚本](20261022_ODTSR_jpeg/odtsr_jpeg_round1/scripts) · [配置](20261022_ODTSR_jpeg/odtsr_jpeg_round1/configs) · [运行记录](20261022_ODTSR_jpeg/odtsr_jpeg_round1/runs) |
| 第二轮的控制器训练、消融、跨模型评估 | [脚本](20261022_ODTSR_jpeg/odtsr_jpeg_round2/scripts) · [配置](20261022_ODTSR_jpeg/odtsr_jpeg_round2/configs) · [运行记录](20261022_ODTSR_jpeg/odtsr_jpeg_round2/runs) |

要核对数据划分，先看第二轮的 `manifest.json`。我们从 DIV2K 训练集划出 720 张训练图和 80 张开发图。开发图同时用于选模和评估。第一轮的区域对照还用到验证图 0805。[第二轮数据划分](20261022_ODTSR_jpeg/odtsr_jpeg_round2/configs/manifest.json)

## 去哪里查实验结果

先看各实验目录的 `runs/`。里面有对应配置的日志、逐图指标、检查点、特征和标签。

要核对 CNN(II) 或 ODTSR 八档 JPEG 结果，看第二轮的 `区域控制器稳定性-第三步/`。要核对各个超分模型的评估结果和逐图记录，看 `backbone_quality/`。[CNN(II) 与 ODTSR 记录](20261022_ODTSR_jpeg/odtsr_jpeg_round2/runs/区域控制器稳定性-第三步) · [跨模型记录](20261022_ODTSR_jpeg/odtsr_jpeg_round2/runs/backbone_quality)

早期 CNN(I) 的固定 QF 实验和补充码率扫描放在一起，里面有代码、逐图指标和样例。[2026-11-19 补测](20261022_ODTSR_jpeg/odtsr_jpeg_round2/followup_20261119)

## 从原始图像重跑

先按两轮的 `configs/manifest.*` 放好数据，再按脚本补齐模型权重和环境。仓库里有供核对的原始个例和对应输出。完整数据集、批量 SR 和编码图像缓存、依赖安装目录及第三方大权重可从原始来源或已有环境恢复。[DIV2K 数据集](https://data.vision.ee.ethz.ch/cvl/DIV2K/) · [模型放置记录](20261022_ODTSR_jpeg/模型文件放置说明.txt)

训练和生成需要 PyTorch、Pillow/libjpeg、LPIPS-Alex v0.1 和各超分模型的发布权重。跑量化响应脚本时，还需要 NumPy、g++ 和 libjpeg 开发库。部分脚本、日志和配置沿用了服务器上的绝对路径，换机器时按本地目录调整调用路径。[第一轮环境快照](20261022_ODTSR_jpeg/odtsr_jpeg_round1/environment)

查模型时可以从各自的上游仓库入手。[ODTSR](https://github.com/RedMediaTech/ODTSR) · [TSD-SR](https://github.com/Microtreei/TSD-SR) · [CODSR](https://github.com/Chanson94/CODSR) · [PiSA-SR](https://github.com/csslc/PiSA-SR) · [FreqOrtho-SR](https://github.com/sonhm3029/FreqOrtho-SR) · [FiDeSR](https://github.com/Ar0Kim/FiDeSR) · [ResShift](https://github.com/zsyOAOA/ResShift) · [VOSR](https://github.com/cswry/VOSR)

要恢复本次实验用的 PiSA-SR 和 FiDeSR 推理代码，先检出对应的上游提交，再应用实验补丁。下面的命令从仓库根目录运行。[实验补丁](20261022_ODTSR_jpeg/odtsr_jpeg_round2/backbone_patches)

```bash
round2="$PWD/20261022_ODTSR_jpeg/odtsr_jpeg_round2"
git clone https://github.com/csslc/PiSA-SR.git "$round2/backbone_optionals/PiSA-SR"
git -C "$round2/backbone_optionals/PiSA-SR" checkout --detach 9c76e12e261d1980148738a0cff41e5e27d18c9f
git -C "$round2/backbone_optionals/PiSA-SR" apply "$round2/backbone_patches/PiSA-SR.patch"
git clone https://github.com/Ar0Kim/FiDeSR.git "$round2/backbone_optionals/FiDeSR"
git -C "$round2/backbone_optionals/FiDeSR" checkout --detach 8042f139fc3f6f91ac450c41f69a14c45f16ac4b
git -C "$round2/backbone_optionals/FiDeSR" apply "$round2/backbone_patches/FiDeSR.patch"
```

模型放置记录里的文件清单对应当时的归档包。照其中的目录放置本次重跑需要的权重。
