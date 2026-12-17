"""Summarize the diffusion fallback comparison and the regional mechanism check."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


DEFAULT = Path(__file__).resolve().parents[1] / "runs/diffusion_fallback_20261214"
NAMES = {
    "odtsr_resshift": "ODTSR + ResShift",
    "odtsr_vosr2": "ODTSR + VOSR 2.0",
    "odtsr_resshift_uniform": "ODTSR + ResShift（统一 α）",
    "resshift_direct": "ResShift 直接 JPEG",
    "vosr2_direct": "VOSR 2.0 直接 JPEG",
}


def interval(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(20261214)
    draws = rng.integers(len(values), size=(10000, len(values)))
    return np.quantile(values[draws].mean(axis=1), [0.025, 0.975])


def whole_summary(scores):
    rows = []
    for (rate, method), group in scores.groupby(["target_bpp", "method"]):
        lo, hi = interval(group.gain)
        at_rate = scores[scores.target_bpp == rate]
        uniform = at_rate[at_rate.method == "odtsr_resshift_uniform"]
        spatial_gain = (uniform.set_index("source_id").interp_lpips - group.set_index("source_id").interp_lpips
                        if method == "odtsr_resshift" and len(uniform) else pd.Series(dtype=float))
        strict_direct = pd.Series(dtype=float)
        if method.startswith("odtsr_"):
            name = method.removeprefix("odtsr_").removesuffix("_uniform")
            direct = at_rate[at_rate.method == name + "_direct"].set_index("source_id")
            fused = group.set_index("source_id")
            close = ((direct.bpp - rate).abs() <= 0.02 * rate) & ((fused.bpp - rate).abs() <= 0.02 * rate)
            close &= (direct.bpp - fused.bpp).abs() <= 0.02 * rate
            strict_direct = (direct.lpips - fused.lpips)[close]
        rows.append(dict(target_bpp=rate, method=method, n=len(group), lpips=group.interp_lpips.mean(),
                         baseline_lpips=group.baseline_lpips.mean(), cnn_i_lpips=group.cnn_i_lpips.mean(),
                         baseline_rescanned=int(group.baseline_rescanned.sum()),
                         baseline_archive_mean_drift=(group.baseline_lpips - group.archived_baseline_lpips).mean(),
                         baseline_archive_max_abs_drift=(group.baseline_lpips - group.archived_baseline_lpips).abs().max(),
                         gain=group.gain.mean(), lo=lo, hi=hi, wins=int((group.gain > 0).sum()),
                         direct_gain=group.direct_gain.mean(), strict_n=group.strict_gain.count(),
                         strict_gain=group.strict_gain.mean(), spatial_gain=spatial_gain.mean(),
                         strict_direct_n=len(strict_direct), strict_direct_gain=strict_direct.mean()))
    return pd.DataFrame(rows)


def region_summary(regions):
    rows = []
    for (rate, name), group in regions.groupby(["target_bpp", "fallback"]):
        group = group.assign(raw_gain=group.bicubic - group[name])
        all_pixels = group.pixels.sum()
        for subset in ("all", "strict"):
            current = group[group.strict_pair] if subset == "strict" else group
            by_image = {}
            for worse, cells in current.groupby("odtsr_worse"):
                weighted = cells.assign(weight_alpha=cells.alpha * cells.pixels,
                                        weight_raw=cells.raw_gain * cells.pixels,
                                        weight_jpeg=cells.jpeg_gain * cells.pixels)
                pixels = cells.pixels.sum()
                sums = weighted.groupby("source_id")[["pixels", "weight_alpha", "weight_raw", "weight_jpeg"]].sum()
                values = sums[["weight_alpha", "weight_raw", "weight_jpeg"]].div(sums.pixels, axis=0)
                by_image[worse] = values.weight_jpeg
                lo, hi = interval(values.weight_jpeg)
                rows.append(dict(target_bpp=rate, fallback=name, subset=subset, odtsr_worse=worse,
                                 n_images=len(values), n_cells=len(cells), area_fraction=pixels / all_pixels,
                                 alpha=values.weight_alpha.mean(), raw_gain=values.weight_raw.mean(),
                                 raw_better_area=cells.loc[cells.raw_gain > 0, "pixels"].sum() / pixels,
                                 jpeg_gain=values.weight_jpeg.mean(), lo=lo, hi=hi))
            if False in by_image and True in by_image:
                difference = (by_image[True] - by_image[False]).dropna()
                lo, hi = interval(difference)
                rows.append(dict(target_bpp=rate, fallback=name, subset=subset, odtsr_worse="difference",
                                 n_images=len(difference), jpeg_gain=difference.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def draw_curves(summary, folder):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    baseline = summary[summary.method == "odtsr_resshift"]
    ax.plot(baseline.target_bpp, baseline.baseline_lpips, "o-", color="black", label="ODTSR + bicubic (CNN II)")
    ax.plot(baseline.target_bpp, baseline.cnn_i_lpips, ":", color="0.5", label="ODTSR + bicubic (CNN I)")
    for name, label, style, color in (
        ("odtsr_resshift", "ODTSR + ResShift", "s-", "tab:blue"),
        ("resshift_direct", "ResShift direct JPEG", "s--", "tab:blue"),
        ("odtsr_vosr2", "ODTSR + VOSR 2.0", "^-", "tab:orange"),
        ("vosr2_direct", "VOSR 2.0 direct JPEG", "^--", "tab:orange"),
    ):
        group = summary[summary.method == name]
        ax.plot(group.target_bpp, group.lpips, style, color=color, label=label)
    ax.set(xlabel="Target bpp", ylabel="JPEG LPIPS ↓")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(folder / "bpp_lpips.png", dpi=180)
    plt.close(fig)


def draw_examples(folder):
    strips = sorted((folder / "examples").glob("*.png"))
    strips = [path for path in strips if path.stem.isdigit()]
    if not strips:
        return
    fig, axes = plt.subplots(len(strips), 6, figsize=(14, 2.5 * len(strips)), squeeze=False,
                             layout="constrained")
    for index, (row, path) in enumerate(zip(axes, strips)):
        with Image.open(path) as image:
            for column, (ax, title) in enumerate(zip(row, ("HR", "Bicubic", "ODTSR", "ResShift",
                                                           "ODTSR + Bicubic JPEG", "ODTSR + ResShift JPEG"))):
                ax.imshow(image.crop((column * 256, 0, (column + 1) * 256, 256)))
                ax.set_xticks([])
                ax.set_yticks([])
                if index == 0:
                    ax.set_title(title)
                if column == 0:
                    ax.set_ylabel(path.stem)
    fig.savefig(folder / "examples/overview.png", dpi=180)
    plt.close(fig)


def write_report(folder, summary, regional, raw):
    count = raw.source_id.nunique()
    resshift = summary[summary.method == "odtsr_resshift"]
    vosr = summary[summary.method == "odtsr_vosr2"]
    region_focus = regional[(regional.subset == "strict") & (regional.target_bpp == 0.65)
                            & (regional.fallback == "resshift")]
    worse = region_focus[region_focus.odtsr_worse == True].iloc[0]
    other = region_focus[region_focus.odtsr_worse == False].iloc[0]
    difference = region_focus[region_focus.odtsr_worse == "difference"].iloc[0]
    lines = ["# 用保真扩散输出替换 ODTSR 的 bicubic 融合端点", "",
             f"同一批 DIV2K bicubic ×4 的 {count} 张开发图。用 ResShift 四步和 VOSR 2.0 单步的既有输出替换融合公式中的 bicubic 端点。"
             "保留 CNN(II) 第 12 轮的区域 α、bicubic JPEG 量化代理和完整 ODTSR 输出。"
             "全程使用 CPU 复算融合与评估，未重新生成扩散图像。", "",
             f"八档码率等权，ODTSR+ResShift 的平均 LPIPS 收益为 **{resshift.gain.mean():+.6f}**，"
             f"{(resshift.gain > 0).sum()} 档平均改善。ODTSR+VOSR 2.0 的平均收益为 **{vosr.gain.mean():+.6f}**，"
             f"{(vosr.gain > 0).sum()} 档平均改善。"
             f"相对各扩散模型直接编码，两种融合的平均收益分别为 **{resshift.direct_gain.mean():+.6f}** 和 "
             f"**{vosr.direct_gain.mean():+.6f}**。", "",
             "## 同码率整图 JPEG LPIPS", "",
             "逐图对 QF 1–100 的真实 JPEG 字节码率取包围端点，插值到同一目标 bpp；图像等权。"
             "收益为原 ODTSR+bicubic（CNN II）减新链路，正值更好。区间按图配对 bootstrap 10,000 次。"
             f"原链路按同一 α 复核，{resshift.baseline_rescanned.sum()} 个图–码率点重扫 QF，"
             f"与存档 LPIPS 的最大绝对差为 {resshift.baseline_archive_max_abs_drift.max():.2g}。", "",
             "| bpp | ODTSR+bicubic CNN II | CNN I | ODTSR+ResShift | ODTSR+VOSR 2.0 | ResShift 直接 | VOSR 2.0 直接 |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for rate, group in summary.groupby("target_bpp"):
        scores = group.set_index("method").lpips
        base = group.iloc[0]
        lines.append(f"| {rate:.4f} | {base.baseline_lpips:.6f} | {base.cnn_i_lpips:.6f} | "
                     f"{scores.odtsr_resshift:.6f} | {scores.odtsr_vosr2:.6f} | "
                     f"{scores.resshift_direct:.6f} | {scores.vosr2_direct:.6f} |")
    lines.extend(["", "![bpp–LPIPS 曲线](bpp_lpips.png)", "",
                  "| bpp | 融合端点 | 平均收益 [95% CI] | 改善图数 | 严格配对平均收益（图数） | 相对扩散直接编码收益 |",
                  "|---:|---|---:|---:|---:|---:|"])
    for row in summary[summary.method.isin(("odtsr_resshift", "odtsr_vosr2"))].itertuples():
        lines.append(f"| {row.target_bpp:.4f} | {NAMES[row.method]} | {row.gain:+.6f} "
                     f"[{row.lo:+.6f}, {row.hi:+.6f}] | {row.wins}/{row.n} | "
                     f"{row.strict_gain:+.6f}（{row.strict_n}） | {row.direct_gain:+.6f} |")
    lines.extend(["", "严格配对要求两个整数 QF JPEG 的实际码率各自距离目标不超过 2%，且彼此差距也不超过目标的 2%。", "",
                  "## 区域诊断", "",
                  "在完整 HR 图上计算空间 LPIPS 图，并在 256×256 格内求均值。按未压缩 ODTSR 的局部 LPIPS 是否高于 bicubic 分两组。"
                  "JPEG 部分采用最近 QF 的实际码率严格配对子集，格内按有效像素加权、图间等权。"
                  "区域类别使用 HR，仅用于诊断。局部 LPIPS 可以度量参考不一致，单凭这项指标无法确认内容是否虚构。", "",
                  f"在 0.65 bpp，ODTSR+ResShift 在问题区域的平均局部 JPEG 收益为 {worse.jpeg_gain:+.6f}，"
                  f"其余区域为 {other.jpeg_gain:+.6f}。在同时包含两组区域的 {difference.n_images} 张图上，"
                  f"问题区域相对其余区域的收益差为 {difference.jpeg_gain:+.6f}"
                  f"（95% 区间 [{difference.lo:+.6f}, {difference.hi:+.6f}]）。", "",
                  "| bpp | 融合端点 | ODTSR 局部劣于 bicubic | 匹配图数 | 平均 α | 扩散端点原图收益 | JPEG 局部收益 |",
                  "|---:|---|---|---:|---:|---:|---:|"])
    strict = regional[(regional.subset == "strict") & (regional.odtsr_worse != "difference")]
    for row in strict.itertuples():
        label = "是" if row.odtsr_worse else "否"
        lines.append(f"| {row.target_bpp:.4f} | {row.fallback} | {label} | {row.n_images} | "
                     f"{row.alpha:.3f} | {row.raw_gain:+.6f} | {row.jpeg_gain:+.6f} |")
    lines.extend(["", "在两个分组都出现的配对图上，分别算区域收益再相减，区间见 [区域汇总](region_summary.csv) 的 difference 行。",
                  "0.4541、0.65、1.1334 bpp 的 ResShift 统一 α 消融使用同图同码率的区域 α 均值，结果见 [整图汇总](summary.csv)。", "",
                  "## 未压缩输出", "",
                  "| 模型 | 图均 LPIPS | 图均 RGB PSNR (dB) | 相对 bicubic 的平均绝对像素残差（0–255） |",
                  "|---|---:|---:|---:|"])
    for method, subset in raw.groupby("method"):
        lines.append(f"| {method} | {subset.lpips.mean():.6f} | {subset.rgb_psnr.mean():.3f} | "
                     f"{subset.mean_abs_residual_from_bicubic.mean():.3f} |")
    if (folder / "examples/overview.png").exists():
        lines.extend(["", "![0152、0496、0517 在 0.65 bpp 的局部放大](examples/overview.png)", "",
                      "三张图均选取未压缩 ODTSR 相对 bicubic 局部 LPIPS 差值最大的格。两路 JPEG 分别选最近 QF。"])
    lines.extend(["", "开发集参与了原 CNN(II) 的检查点选择。本轮复用该开发集，未使用独立测试集，也未测量新增扩散分支的推理时延。", "",
                  "[逐图码率与 LPIPS](per_source.csv) · [逐区域数据](per_region.csv) · "
                  "[未压缩逐图数据](raw_sr.csv) · [实验配置](protocol.json)", ""])
    (folder / "report.md").write_text("\n".join(lines))


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    whole = whole_summary(pd.read_csv(folder / "per_source.csv", dtype={"source_id": str}))
    regions = region_summary(pd.read_csv(folder / "per_region.csv", dtype={"source_id": str}))
    raw = pd.read_csv(folder / "raw_sr.csv", dtype={"source_id": str})
    whole.to_csv(folder / "summary.csv", index=False)
    regions.to_csv(folder / "region_summary.csv", index=False)
    draw_curves(whole, folder)
    draw_examples(folder)
    write_report(folder, whole, regions, raw)
    print(f"Report written to {folder / 'report.md'}")


if __name__ == "__main__":
    main()
