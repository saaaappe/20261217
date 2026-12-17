"""Compare frozen CNN(I) and CNN(II) on the same eight development budgets."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import io
import multiprocessing

import numpy as np
import torch
from PIL import Image, features

from collect_regional_stability_step2 import CKPT, SCALER, FrozenController, measure
from collect_regional_transfer_teacher import OUT, pixel_weights, previous, read
from common import ROOT, RUN, alpha_map, assets, blend, encode, manifest, save_json, sha, tensor
import diagnose_teacher as jpeg
from evaluate_quant_rd import OUT as CNN_I_RD, PROTOCOL, TARGETS, write_csv
from train_regional_transfer_cnn import load_model, standardize


RESULTS = OUT / "bpp_curve"
CONTROLLER = None
MODEL = None


def init_worker():
    global CONTROLLER, MODEL
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    jpeg.METRIC = jpeg.CachedLPIPS()
    CONTROLLER = FrozenController()
    MODEL = load_model(OUT / "best.pt")


@torch.inference_mode()
def regional_outputs(row, targets):
    ident = row["id"]
    prior = previous(ident)
    for kind in ("lr", "hr", "sr"):
        if sha(ROOT / row[kind]) != prior["asset_sha256"][kind]:
            raise ValueError(f"Changed {kind} for {ident}")
    lr, gt, base, sr = assets(row)
    metadata = read(RUN / "labels" / f"{ident}.json")
    base_rates = next(item["rates"] for item in metadata["encodes"] if item["alpha"] == 0)
    base_rates = {int(q): value for q, value in base_rates.items()}
    reference = CONTROLLER.features_and_alpha(lr, base, targets, base_rates)
    standardized = torch.from_numpy(standardize(lr, [q for _, _, q in reference]))
    weights = torch.tensor(pixel_weights(*base.size), dtype=torch.float32)[None]
    lr_tensor = tensor(lr)[None]
    for index, (rate, (_, full_i, proxy_q)) in enumerate(zip(targets, reference)):
        mean = torch.tensor(float(full_i.mean()), dtype=torch.float32).view(1, 1, 1)
        grid = MODEL(lr_tensor, rate, standardized[index:index + 1], weights, mean)
        full_ii = alpha_map(grid[0].numpy(), *base.size)
        drift = float(full_ii.mean(dtype=np.float64)) - mean.item()
        if not (-2e-7 <= full_ii.min() <= full_ii.max() <= 1.0000002 and abs(drift) <= 5e-7):
            raise ValueError(f"Invalid regional alpha for {ident} at {rate} bpp")
        yield rate, gt, sr, blend(base, sr, full_ii), proxy_q, drift


def evaluate_source(row, anchors, curve_i):
    ident = row["id"]
    prior_pre = read(RUN / "compression_loss_supplement" / "sources" / f"{ident}.json")
    if prior_pre["sr_sha256"] != sha(ROOT / row["sr"]):
        raise ValueError(f"Uncompressed ODTSR reference changed for {ident}")
    pre_jpeg = next(r["pre_lpips"] for r in prior_pre["records"] if r["method"] == "S")
    new_rates = [rate for rate in TARGETS if rate not in anchors]
    measured = {}
    for rate, gt, _, output, proxy_q, drift in regional_outputs(row, new_rates):
        if not measured:
            jpeg.METRIC.set_gt(gt)
        measured[rate] = dict(proxy_q=proxy_q, alpha_mean_drift=drift, **measure(output, rate))
    prior_rates = {r["target_bpp"]: r for r in previous(ident)["rates"]}
    for rate, anchor in anchors.items():
        measured[rate] = dict(proxy_q=prior_rates[rate]["proxy_q"], **{
            key: value for key, value in anchor.items() if key not in ("source_id", "target_bpp", "strict_pair", "actual_gain")
        })
    records = []
    for rate in TARGETS:
        result = measured[rate]
        baseline, cnn_i = curve_i[rate]
        records.append(dict(source_id=ident, target_bpp=rate, replayed=rate in anchors,
                            odtsr_jpeg_interp_lpips=baseline, cnn_i_interp_lpips=cnn_i,
                            odtsr_uncompressed_lpips=pre_jpeg,
                            gain_vs_odtsr_uncompressed=pre_jpeg - result["lpips"], **result))
    return records


def summarize(records):
    summary = []
    for rate in TARGETS:
        group = [r for r in records if r["target_bpp"] == rate]
        scores = np.array([[r[k] for k in ("odtsr_jpeg_interp_lpips", "cnn_i_interp_lpips", "interp_lpips")]
                           for r in group], dtype=float)
        if len(group) != 80 or not np.isfinite(scores).all():
            raise ValueError(f"Incomplete curve data for {rate} bpp")
        baseline, cnn_i, cnn_ii = scores.T
        summary.append(dict(target_bpp=rate, n=len(group), odtsr_jpeg_lpips=baseline.mean(),
                            cnn_i_jpeg_lpips=cnn_i.mean(), cnn_ii_jpeg_lpips=cnn_ii.mean(),
                            cnn_ii_gain_vs_odtsr_jpeg=(baseline - cnn_ii).mean(),
                            cnn_ii_gain_vs_cnn_i=(cnn_i - cnn_ii).mean(),
                            cnn_ii_wins_vs_odtsr_jpeg=int((cnn_ii < baseline).sum()),
                            wins_vs_odtsr_uncompressed=sum(r["gain_vs_odtsr_uncompressed"] > 0 for r in group),
                            wins_vs_odtsr_uncompressed_within_2pct=sum(
                                r["gain_vs_odtsr_uncompressed"] > 0 and r["relative_error"] <= 0.02 for r in group)))
    return summary


def plot_curve(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    rates = [r["target_bpp"] for r in summary]
    ax.plot(rates, [r["odtsr_jpeg_lpips"] for r in summary], "o-", color="#245d94",
            label="ODTSR + JPEG", lw=2, ms=5)
    ax.plot(rates, [r["cnn_i_jpeg_lpips"] for r in summary], "^--", color="#777777",
            label="ODTSR + CNN(I) + JPEG", lw=1.5, ms=5)
    ax.plot(rates, [r["cnn_ii_jpeg_lpips"] for r in summary], "s-", color="#b7353e",
            label="ODTSR + CNN(II) + JPEG", lw=2, ms=5)
    ax.set(xlabel="Target bpp", ylabel="LPIPS ↓", xticks=[.4541, .65, .85, 1.05, 1.1334])
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(RESULTS / f"bpp_lpips.{suffix}", dpi=220)
    plt.close(fig)


def export_example(row, case):
    import matplotlib.pyplot as plt

    _, gt, sr, output, _, _ = next(regional_outputs(row, [case["target_bpp"]]))
    payload = encode(output, case["quality"])
    with Image.open(io.BytesIO(payload)) as image:
        decoded = image.convert("RGB")
    jpeg.METRIC.set_gt(gt)
    sr_lpips = jpeg.METRIC.check(sr)["standard"]
    jpeg_lpips = jpeg.METRIC.check(decoded)["standard"]
    bpp = 8 * len(payload) / (gt.width * gt.height)
    if not (bpp == case["bpp"] and abs(jpeg_lpips - case["lpips"]) <= 2e-7
            and abs(sr_lpips - case["odtsr_uncompressed_lpips"]) <= 2e-7):
        raise ValueError("Exported example did not match the study metrics")
    (RESULTS / "example.jpg").write_bytes(payload)
    save_json(RESULTS / "example.json", dict(**case, jpeg_bytes=len(payload), width=gt.width,
             height=gt.height, cnn_ii_uncompressed_lpips=jpeg.METRIC.check(output)["standard"],
             jpeg_lpips_direct=jpeg_lpips, odtsr_uncompressed_lpips_direct=sr_lpips))

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), layout="constrained")
    titles = ("Ground truth", f"ODTSR, no JPEG\nLPIPS {sr_lpips:.6f}", "ODTSR + CNN(II), no JPEG",
              f"ODTSR + CNN(II) + JPEG\nQF {case['quality']} · {bpp:.6f} bpp\nLPIPS {jpeg_lpips:.6f}")
    for ax, image, title in zip(axes, (gt, sr, output, decoded), titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    fig.savefig(RESULTS / "example.png", dpi=160)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()


def run():
    spec = read(PROTOCOL)
    validation = read(OUT / "validation_status.json")
    rows = [row for row in manifest() if row["split"] == "dev"]
    ids = [r["id"] for r in rows]
    if (spec["source_ids"] != ids or ids != read(OUT / "validation_protocol.json")["sources"]
            or len(set(ids)) != 80 or spec["targets_bpp"] != TARGETS):
        raise ValueError("CNN(I) and CNN(II) comparison protocols differ")
    if (sha(OUT / "best.pt") != validation["best_sha256"] or validation["best_epoch"] != 12
            or sha(CKPT) != spec["protected_sha256"][str(CKPT.relative_to(ROOT))]
            or sha(SCALER) != spec["protected_sha256"][str(SCALER.relative_to(ROOT))]
            or (Image.__version__, features.version("jpg")) != (spec["jpeg"]["pillow"], spec["jpeg"]["libjpeg"])):
        raise ValueError("Checkpoint, scaler, or JPEG backend differs from the frozen runs")
    prior_metrics = CNN_I_RD / "metrics.json"
    inputs = [OUT / "best.pt", CKPT, SCALER, PROTOCOL, prior_metrics, ROOT / "scripts" / "evaluate_regional_transfer_rd.py"]
    for ident in ids:
        inputs.extend((OUT / "validation" / "epoch_012" / f"{ident}.json",
                       RUN / "compression_loss_supplement" / "sources" / f"{ident}.json"))
    protocol = dict(targets=TARGETS, source_ids=ids, sha256={str(path.relative_to(ROOT)): sha(path) for path in inputs})
    protocol_path = RESULTS / "protocol.json"
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError("Curve inputs changed since the previous run")
    save_json(protocol_path, protocol)
    prior = {(r["id"], r["target"], r["method"]): r["interp_lpips"] for r in read(prior_metrics)}
    source_dir = RESULTS / "sources"
    source_dir.mkdir(exist_ok=True)
    ordered_results = {}
    with ProcessPoolExecutor(max_workers=20, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker) as pool:
        jobs = {}
        for row in rows:
            ident = row["id"]
            source_path = source_dir / f"{ident}.json"
            if source_path.exists():
                ordered_results[ident] = read(source_path)
                continue
            anchors = {r["target_bpp"]: r for r in read(OUT / "validation" / "epoch_012" / f"{ident}.json")
                       if r["target_bpp"] in TARGETS}
            scores = {rate: (prior[ident, rate, "ODTSR"], prior[ident, rate, "ODTSR+CNN+Quant"]) for rate in TARGETS}
            jobs[pool.submit(evaluate_source, row, anchors, scores)] = ident
        for job in as_completed(jobs):
            ident = jobs[job]
            try:
                ordered_results[ident] = job.result()
            except Exception as exc:
                print(f"Evaluation failed for {ident}: {exc}", flush=True)
                for pending in jobs:
                    pending.cancel()
                raise
            save_json(source_dir / f"{ident}.json", ordered_results[ident])
            if len(ordered_results) % 5 == 0:
                print(f"Development sources evaluated: {len(ordered_results)}/{len(rows)}", flush=True)
    records = [record for ident in ids for record in ordered_results[ident]]
    summary = summarize(records)
    write_csv(RESULTS / "per_source.csv", records)
    write_csv(RESULTS / "summary.csv", summary)
    plot_curve(summary)
    wins = [r for r in records if r["relative_error"] <= .02 and r["gain_vs_odtsr_uncompressed"] > 0]
    if wins:
        case = min(wins, key=lambda r: (r["target_bpp"], -r["gain_vs_odtsr_uncompressed"], r["source_id"]))
        init_worker()
        export_example(next(row for row in rows if row["id"] == case["source_id"]), case)
    print(f"Completed {len(records)} source-budget pairs", flush=True)


if __name__ == "__main__":
    main()
