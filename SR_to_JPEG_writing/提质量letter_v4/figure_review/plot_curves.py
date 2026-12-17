"""Draw matched LPIPS and RGB PSNR plots from the per-image replay table."""
import argparse
import csv
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator
import numpy as np

from replay_psnr import MODELS, RATES, records

COLORS = ["#245d94", "#388353", "#008187", "#ad512a", "#9c6a06", "#a34276"]
MARKERS = ["o", "s", "D", "^", "v", "P"]
LABELS = ["Raw SR", "Direct JPEG", "Ours + JPEG"]
XTICKS = [.4541,.65,.85,1.05,1.1334]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titleweight":"bold",
                     "axes.labelcolor":"#223549", "text.color":"#223549",
                     "svg.fonttype":"none", "savefig.facecolor":"white"})


def style(ax, ylabel):
    ax.set(xlabel="Target rate (bpp)", ylabel=ylabel)
    ax.xaxis.set_major_locator(FixedLocator(XTICKS))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="y", color="#e0e6eb", lw=.8)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#aab5bf")


def save(fig, directory, name):
    paths = [directory / f"{name}.{suffix}" for suffix in ("png","svg")]
    for path in paths:
        fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)
    return paths


def plot_combined(means, metric, directory):
    unit = "LPIPS" if metric == "lpips" else "PSNR (dB)"
    sign = -1 if metric == "lpips" else 1
    fig, axes = plt.subplots(1, 3, figsize=(14.1,4.3), layout="constrained")
    for model, color, mark in zip(MODELS, COLORS, MARKERS):
        raw, direct, ours = means[model, metric].T
        fmt = dict(marker=mark, markersize=4.6, color=color, lw=1.45)
        axes[0].plot(RATES, ours, **fmt)
        axes[0].plot(RATES, raw, "--", color=color, lw=1.05, alpha=.82)
        axes[1].plot(RATES, sign*(ours-raw), **fmt)
        axes[2].plot(RATES, sign*(ours-direct), **fmt)
    direction = "lower is better" if metric=="lpips" else "higher is better"
    for ax, title, label in zip(axes, ["Coded output and raw SR", "Gain over raw SR", "Gain over direct JPEG"],
                                [f"Mean {unit}", f"Mean {unit} gain", f"Mean {unit} gain"]):
        ax.set_title(title)
        style(ax,label)
        if ax is not axes[0]:
            ax.axhline(0, color="#596776", lw=.85, ls=":")
    models = [Line2D([0],[0],color=color, marker=mark, lw=1.45, label=label)
              for label, color, mark in zip(MODELS.values(),COLORS,MARKERS)]
    fig.legend(handles=models, loc="outside lower center", ncols=6, frameon=False)
    axes[0].legend(handles=[Line2D([0],[0], color="#4a5764", ls=s, label=n)
                           for s,n in [("-","Ours + JPEG"),("--","Raw SR")]], loc="best",frameon=False,fontsize=8)
    fig.suptitle(f"{unit} on 80 DIV2K development images ({direction})", fontsize=13)
    return save(fig,directory,"bpp_"+metric+"_six_backbones")


def plot_single(model, means, metric, directory):
    unit = "LPIPS" if metric == "lpips" else "PSNR (dB)"
    fig, ax = plt.subplots(figsize=(6.1,3.65), layout="constrained")
    for vals, fmt, color, label in zip(means[model,metric].T, ["--","o-","s-"],
                                       ["#687988","#245d94","#ae4022"], LABELS):
        ax.plot(RATES, vals, fmt, color=color, lw=1.6, ms=4, label=label)
    style(ax,f"Mean {unit}")
    ax.set_title(f"{MODELS[model]} on 80 DIV2K development images", loc="left", fontsize=11)
    ax.legend(frameon=False,fontsize=9)
    return save(fig,directory,f"{model}_bpp_{metric}")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    args.directory.mkdir(exist_ok=True)
    data=records(args.input)
    assert len(data)==6*80*8
    means={}
    summary=[]
    for model,label in MODELS.items():
        for metric in ("lpips","psnr"):
            avg=[]
            for rate in RATES:
                group=[r for r in data if r["model"]==model and float(r["target_bpp"])==rate]
                assert len(group)==80 and len({r["source_id"] for r in group})==80
                m=[fmean(float(r[f"{metric}_{field}"]) for r in group) for field in ("sr","jpeg_wo_cnn","jpeg_w_cnn")]
                avg.append(m)
                sign=1 if metric=="psnr" else -1
                summary.append([label,rate,metric,80,*m,sign*(m[2]-m[0]),sign*(m[2]-m[1])])
            means[model,metric]=np.asarray(avg)
    files=[]
    for metric in ("lpips","psnr"):
        files.extend(plot_combined(means,metric,args.directory))
        for model in MODELS:
            files.extend(plot_single(model,means,metric,args.directory))
    with (args.directory.parent/"curve_summary.csv").open("w",newline="") as csv_file:
        writer=csv.writer(csv_file)
        writer.writerow(["backbone","target_bpp","metric","n","raw_sr","direct_jpeg","ours_jpeg",
                         "gain_vs_raw","gain_vs_direct_jpeg"])
        writer.writerows(summary)
    with ZipFile(args.directory.parent/"LPIPS_PSNR_bpp_curves.zip","w",ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, f"{'LPIPS' if 'lpips' in path.stem else 'PSNR'}/{path.name}")
