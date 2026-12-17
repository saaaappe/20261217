#!/usr/bin/env python3
"""Create uncompressed subjective TIFF figures and a data-backed Step1 report."""
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from step1_jpeg import ROOT, bicubic, rows, sr

RUN = ROOT / "runs/main"
FIG = RUN / "figures"
REPORT = ROOT / "reports/Step1_40图_SR_JPEG诊断报告.md"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def f(row, key):
    return float(row[key])


def file_link(path):
    # Both reports/ and configs/ are one directory below the project root.
    return "../" + str(path.relative_to(ROOT))


def make_tiff(source, box, roi_id, rate_row, local_row):
    image_id = source["image_id"]
    rate = f(rate_row, "target_bpp")
    rate_id = f"{rate:.4f}"
    with Image.open(ROOT / source["hr_path"]) as im:
        gt = im.convert("RGB")
    b = bicubic(source)
    s = sr(source)
    with Image.open(RUN / "jpeg/target" / rate_id / "S" / f"{image_id}.jpg") as im:
        js = im.convert("RGB")
    with Image.open(RUN / "jpeg/target" / rate_id / "B" / f"{image_id}.jpg") as im:
        jb = im.convert("RGB")
    images = (gt, b, s, js, jb)
    labels = ("GT", "B: Bicubic x4", "S: ODTSR", "J(S): ODTSR + JPEG", "J(B): Bicubic + JPEG")
    box = tuple(box)
    w, h = box[2]-box[0], box[3]-box[1]
    margin, gap, title_h, label_h, bottom_h = 20, 14, 76, 55, 48
    cw = 5*w + 4*gap + 2*margin
    ch = title_h + label_h + h + bottom_h
    canvas = Image.new("RGB", (cw, ch), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(FONT_PATH, 24)
    label_font = ImageFont.truetype(FONT_PATH, 19)
    draw.text((margin, 10), f"{image_id} / {roi_id} / HR box {box}", fill="black", font=title_font)
    draw.text((margin, 43), f"target {rate:.4f} bpp | J(S) {f(rate_row,'bpp_s'):.4f} bpp Q{rate_row['q_s']} | J(B) {f(rate_row,'bpp_b'):.4f} bpp Q{rate_row['q_b']}",
              fill="black", font=label_font)
    for index, (im, label) in enumerate(zip(images, labels)):
        x = margin + index*(w+gap)
        draw.text((x, title_h+12), label, fill="black", font=label_font)
        canvas.paste(im.crop(box), (x, title_h+label_h))
        draw.rectangle((x, title_h+label_h, x+w-1, title_h+label_h+h-1), outline="#444444", width=2)
    draw.text((margin, ch-bottom_h+7),
              f"ROI LPIPS J(S) {f(local_row,'lpips_s_post'):.4f} | J(B) {f(local_row,'lpips_b_post'):.4f} | U_post {f(local_row,'u_post'):+.4f}",
              fill="black", font=label_font)
    out = FIG / "subjective_tiff" / f"{image_id}_{roi_id}_{rate_id}bpp.tiff"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="TIFF", compression="raw")
    with Image.open(out) as im:
        assert im.tag_v2[259] == 1, (out, im.tag_v2[259])
    # Separate marked overview preserves the five-column panel at native HR crop scale.
    overview = gt.copy()
    odraw = ImageDraw.Draw(overview)
    odraw.rectangle(box, outline="#ff0033", width=8)
    overview_out = FIG / "subjective_tiff" / f"{image_id}_{roi_id}_overview.tiff"
    overview.save(overview_out, format="TIFF", compression="raw")
    return out, overview_out


def draw_rd(obs, targets):
    pilot = set(targets["pilot_ids"])
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True)
    for ax, image_id in zip(axs.flat, sorted(pilot)):
        source = [r for r in rows() if r["image_id"] == image_id][0]
        for method, label, color in (("B", "Bicubic + JPEG", "#4c78a8"),
                                     ("S", "ODTSR + JPEG", "#e45756")):
            rr = sorted((r for r in obs if r["image_id"] == image_id and r["method"] == method),
                        key=lambda r: f(r,"bpp"))
            ax.plot([f(r,"bpp") for r in rr], [f(r,"lpips") for r in rr],
                    marker="o", markersize=3, label=label, color=color)
        for t in targets["targets_bpp"]:
            ax.axvline(t, color="#888888", linewidth=.6, linestyle="--")
        ax.set_title(f"{image_id} · {source['category']}")
        ax.grid(alpha=.25)
    axs.flat[5].axis("off")
    axs.flat[0].legend(fontsize=8)
    fig.supxlabel("actual JPEG bpp (file bytes incl. header / HR pixels)")
    fig.supylabel("LPIPS-Alex v0.1 ↓")
    fig.suptitle("Step1 pilot rate-distortion observations (fixed Q=10,20,30,50,70)")
    fig.tight_layout()
    dest = FIG / "rd_pilot.pdf"
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return dest


def draw_benefit(matched):
    rates = sorted({f(r,"target_bpp") for r in matched})
    categories = sorted({r["category"] for r in matched})
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, rate in zip(axs, rates):
        data = [[f(r,"u_post") for r in matched if f(r,"target_bpp") == rate
                 and r["status"] == "matched" and r["category"] == category]
                for category in categories]
        ax.boxplot(data, tick_labels=categories, showfliers=True)
        ax.axhline(0, color="black", lw=.8)
        ax.set_title(f"target {rate:.4f} bpp · N={sum(len(x) for x in data)}")
        ax.tick_params(axis="x", rotation=50)
        ax.grid(axis="y", alpha=.2)
    axs[0].set_ylabel("U_post = LPIPS(J(B),GT) - LPIPS(J(S),GT) ↑")
    fig.suptitle("Strictly matched whole-image benefit by content category")
    fig.tight_layout()
    dest = FIG / "benefit_by_category.pdf"
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return dest


def ci(values, seed=20261022):
    if not values:
        return (float('nan'),float('nan'))
    rng=np.random.default_rng(seed)
    a=np.asarray(values,dtype=float)
    sample=rng.choice(a,size=(3000,len(a)),replace=True).mean(axis=1)
    return tuple(np.quantile(sample,[.025,.975]))


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    targets=json.loads((ROOT/"configs/jpeg_targets.json").read_text())
    pre=csv_rows(RUN/"pre_metrics.csv")
    jpeg=csv_rows(RUN/"jpeg_metrics.csv")
    matched=csv_rows(RUN/"matched_pairs_metrics.csv")
    patch=csv_rows(RUN/"patch_metrics.csv")
    roi=csv_rows(RUN/"roi_metrics.csv")
    assert len(pre)==40 and len(matched)==120 and len(jpeg)==40*(10+6)
    assert all(r["roi_type"]=="grid" for r in patch)
    src={r["image_id"]:r for r in rows()}
    primary=targets["targets_bpp"][0]
    low=[r for r in matched if f(r,"target_bpp")==primary and r["status"]=="matched"]
    explore=sorted([r for r in low if r["split"]=="explore"],key=lambda r:f(r,"u_post"))
    cases={"negative":explore[0], "neutral":min(explore,key=lambda r:abs(f(r,"u_post"))),
           "positive":explore[-1]}
    selections=[]
    showcase=json.loads((ROOT/"configs/rois.json").read_text())["showcase"]
    fixed_ids=set(targets["pilot_ids"])
    for r in showcase:
        if r["image_id"] in fixed_ids and (
            r["roi_id"] in ("0830_water","0806_sky") or
            r == next(x for x in showcase if x["image_id"]==r["image_id"])):
            rate=next(x for x in low if x["image_id"]==r["image_id"])
            local=next(x for x in roi if x["image_id"]==r["image_id"] and x["roi_id"]==r["roi_id"] and f(x,"target_bpp")==primary)
            selections.append((r["image_id"],r["roi_id"],r["box"],rate,local,"fixed_GT_ROI"))
    for role,rate in cases.items():
        iid=rate["image_id"]
        pp=[r for r in patch if r["image_id"]==iid and f(r,"target_bpp")==primary]
        if role=="negative": chosen=min(pp,key=lambda r:f(r,"u_post"))
        elif role=="positive": chosen=max(pp,key=lambda r:f(r,"u_post"))
        else: chosen=min(pp,key=lambda r:abs(f(r,"u_post")))
        box=[int(chosen[k]) for k in ("x0","y0","x1","y1")]
        selections.append((iid,f"{role}_{chosen['roi_id']}",box,rate,chosen,"metric_selected_explore_grid"))
    figure_paths=[]
    for iid,roi_id,box,rate,local,reason in selections:
        panel,overview=make_tiff(src[iid],box,roi_id,rate,local)
        figure_paths.append(dict(image_id=iid,roi_id=roi_id,box=box,
                                 reason=reason,whole_image_u_post=f(rate,"u_post"),
                                 roi_u_post=f(local,"u_post"),
                                 panel=file_link(panel),overview=file_link(overview)))
    (ROOT/"configs/subjective_selection.json").write_text(json.dumps(figure_paths,ensure_ascii=False,indent=2)+"\n")
    rd=draw_rd([r for r in jpeg if r["layer"]=="observation"],targets)
    benefit=draw_benefit(matched)
    rates=targets["targets_bpp"]
    report=[]
    report.append("# Step1：40 图 ODTSR → JPEG 受控诊断\n")
    report.append("日期：2026-10-26。状态：40 张 SR、JPEG 扫描、同码率匹配、LPIPS 和局部对照图已完成。\n")
    report.append("## 问题与协议\n")
    report.append("DIV2K validation 官方 bicubic ×4 LR/HR 共 40 对，25 张探索、15 张留出；ODTSR ×4、单步、CFG=1、fidelity=1、空 prompt、seed=42、wavelet 色彩校正。超分使用 CPU offload，权重存储路径包含官方 FP8 处理。每张图先保存 SR PNG，再从这张 PNG 编码 JPEG。\n")
    report.append("B 为 LR bicubic 放大，S 为 ODTSR；JPEG 采用 Pillow 12.3.0 / libjpeg 6.2，RGB、4:4:4、optimize=False、progressive=False。bpp=8×实际 JPEG 字节数/(HR 宽×高)，包含文件头。LPIPS-Alex v0.1：RGB 映射到 [-1,1]、eval、无梯度、原尺寸。展示图为无压缩 RGB TIFF（TIFF Compression tag=1）。\n")
    report.append("五张 pilot 仅按共同可达码率冻结低/中/高目标：" + "、".join(f"{x:.4f}" for x in rates) + " bpp。匹配门槛：B 和 S 各自偏离目标≤2%，两者实际 bpp 差/目标≤2%。目标选择未使用 LPIPS。\n")
    report.append("## 图级结果\n")
    report.append("U_pre=LPIPS(B,GT)−LPIPS(S,GT)；U_post=LPIPS(J(B),GT)−LPIPS(J(S),GT)；D_comp=LPIPS(J(S),GT)−LPIPS(S,GT)。正 U_post 表示同码率下 S 链路的 LPIPS 更低。\n")
    report.append("| 目标 bpp | 严格匹配 N/40 | 探索/留出 | 均值 U_post [95% 图级 bootstrap CI] | 中位数 | U_post>0 | 均值 D_comp | 实际 B/S bpp 均值 |\n|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rate in rates:
        rr=[r for r in matched if f(r,"target_bpp")==rate and r["status"]=="matched"]
        uu=[f(r,"u_post") for r in rr]
        lo,hi=ci(uu)
        report.append(f"| {rate:.4f} | {len(rr)}/40 | {sum(r['split']=='explore' for r in rr)}/{sum(r['split']=='holdout' for r in rr)} | {statistics.mean(uu):+.4f} [{lo:+.4f}, {hi:+.4f}] | {statistics.median(uu):+.4f} | {sum(x>0 for x in uu)}/{len(uu)} | {statistics.mean(f(r,'d_comp') for r in rr):+.4f} | {statistics.mean(f(r,'bpp_b') for r in rr):.4f}/{statistics.mean(f(r,'bpp_s') for r in rr):.4f} |")
    report.append("\n未匹配样本仍保留质量系数、实际码率和原因，不能计入严格同码率 U_post 汇总。高码率档有效 N 较小，解读需更谨慎。\n")
    report.append("| 目标 bpp | 已匹配的 B 误差中位/最大 | S 误差中位/最大 | 两链路 bpp 差中位/最大 | 未匹配 N / 最常见原因 |\n|---:|---:|---:|---:|---|")
    for rate in rates:
        good=[r for r in matched if f(r,"target_bpp")==rate and r["status"]=="matched"]
        bad=[r for r in matched if f(r,"target_bpp")==rate and r["status"]!="matched"]
        def spread(key):
            values=[100*f(r,key) for r in good]
            return f"{statistics.median(values):.2f}%/{max(values):.2f}%"
        reason,count=Counter(r["reason"] for r in bad).most_common(1)[0]
        report.append(f"| {rate:.4f} | {spread('error_b')} | {spread('error_s')} | {spread('pair_gap')} | {len(bad)} / `{reason}` ({count}) |")
    report.append("\n误差和双边码率差均以目标 bpp 为分母。全部未匹配图的最近整数 Q 点与拒绝原因在 `matched_pairs_metrics.csv`；高档主要受 bicubic 端离散 Q 的可达性限制，不能把这些近邻点算成严格匹配。\n")
    report.append("| 内容类别 | 低码率有效 N | 低码率平均 U_post | 中码率有效 N | 中码率平均 U_post |\n|---|---:|---:|---:|---:|")
    for category in sorted({r["category"] for r in pre}):
        cells=[]
        for rate in rates[:2]:
            rr=[r for r in matched if r["category"]==category and f(r,"target_bpp")==rate and r["status"]=="matched"]
            cells.extend((str(len(rr)),f"{statistics.mean(f(r,'u_post') for r in rr):+.4f}" if rr else "—"))
        report.append(f"| {category} | {' | '.join(cells)} |")
    report.append("\n"+f"[Pilot 实际 RD 曲线]({file_link(rd)})；[类别收益分布]({file_link(benefit)})。固定 Q=10/20/30/50/70 的结果用于观察压缩趋势，不能直接视为同码率比较。\n")
    report.append("## 局部收益与主观图\n")
    report.append("局部指标来自先对整图编码解码、再裁同坐标 256×256 HR 网格；右/下不足整块的边缘未纳入网格。单个 patch 的 bpp 沿用整图条件，不代表 patch 独立码率。\n")
    report.append("| 目标 bpp | 有效源图 N | 网格 patch 数 | U_post>0 的 patch | patch U_post 中位数 | 压缩使 S 相对 GT 更差的 patch |\n|---:|---:|---:|---:|---:|---:|")
    for rate in rates:
        pp=[r for r in patch if f(r,"target_bpp")==rate]
        report.append(f"| {rate:.4f} | {len({r['image_id'] for r in pp})} | {len(pp)} | {sum(f(r,'u_post')>0 for r in pp)}/{len(pp)} | {statistics.median(f(r,'u_post') for r in pp):+.4f} | {sum(f(r,'d_comp')>0 for r in pp)}/{len(pp)} |")
    report.append("\n下表前七张使用预先按 GT 内容固定的 ROI；末三张从探索集按图级低码率 U_post 的最差、最接近零、最好选图，再在图内按对应网格 U_post 选区域，属于结果展示，不参与总体估计。TIFF 主观图均为五列同坐标原像素裁剪；同名 overview 中红框标出位置。\n")
    report.append("| 图 / ROI | 选取依据 | 图级 U_post | ROI U_post | 无压缩五列 TIFF | GT 框选图 |\n|---|---|---:|---:|---|---|")
    for item in figure_paths:
        report.append(f"| {item['image_id']} / {item['roi_id']} | {item['reason']} | {item['whole_image_u_post']:+.4f} | {item['roi_u_post']:+.4f} | [对照图]({item['panel']}) | [位置]({item['overview']}) |")
    report.append("\n## 解读与边界\n")
    report.append("主观观察：0830 城堡、0845 规则网格和 0807 树枝在 S 中比 bicubic 保留更多可辨的边缘；但约 0.45 bpp 时，J(S) 也出现明显的色块、振铃或斑驳纹理，尤其在 0807 的树枝与水面、0806 的云层附近。0801 选中的局部是反例：S/J(S) 的突兀锐化和色块偏离 GT，局部 U_post=-0.4530。0805 毛发的局部 U_post 为正，但整图为负，说明不能用一块图代替整图结论。这里的视觉判断针对这些展示 ROI，仍需读者按无压缩 TIFF 原像素查看。\n")
    report.append("表中的 U_post 是整个 SR 处理链路相对 bicubic 链路的净收益代理量；它不能单独证明某条生成纹理的因果价值。局部和整图 LPIPS 分开计算，未将局部值平均后冒充整图值。内容类别按主导特征人工分层，每类仅八张，多数图片实际上同时含有多个结构。\n")
    report.append("此数据为干净、配准的 DIV2K bicubic ×4，与 ODTSR 的真实退化目标分布不同；这不是论文协议复现。高码率匹配率低，且只用整数 Q，因此所有趋势必须同时看有效 N、码率误差和 RD 曲线。当前仅完成 Step1；LR 特征预测属于 Step2。\n")
    report.append("## 可复核文件\n")
    report.append("`configs/manifest.csv`、`configs/protocol.yaml`、`configs/rois.json`、`configs/jpeg_targets.json`、`configs/subjective_selection.json`；`runs/main/jpeg_scan.csv`（8000 行）、`runs/main/jpeg_observation.csv`、`runs/main/pre_metrics.csv`、`runs/main/jpeg_metrics.csv`、`runs/main/matched_pairs.csv`、`runs/main/matched_pairs_metrics.csv`、`runs/main/patch_metrics.csv`、`runs/main/roi_metrics.csv`。重现需使用 `/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python`，依次执行 `scripts/step1_jpeg.py all`、`CUDA_VISIBLE_DEVICES=1 scripts/step1_metrics.py`、`scripts/step1_report.py`（每条命令前加上述 Python 路径）。\n")
    REPORT.write_text("\n".join(report),encoding="utf-8")
    print(f"report {REPORT}; {len(figure_paths)} uncompressed subjective panels",flush=True)


if __name__=="__main__":
    main()
