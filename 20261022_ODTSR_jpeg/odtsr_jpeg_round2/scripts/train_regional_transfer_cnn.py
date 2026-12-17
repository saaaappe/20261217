"""Train and evaluate a mean-preserving residual CNN on the real JPEG teachers."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from collect_regional_stability_step2 import CKPT, SCALER, FrozenController, measure
from collect_regional_transfer_teacher import OUT, PRIOR, RATES, SEED, init_worker, label_path, pixel_weights, previous, read
from common import ROOT, RATES as ORIGINAL_RATES, alpha_map, assets, blend, manifest, now, rgb, save_json, sha, tensor
import diagnose_teacher as jpeg
import quant_input_ablation as quant
from train_regional_stability_step2 import paired_ci, write_csv

EPOCHS = 16
HEAD_EPOCHS = 4
SNAPSHOTS = (2, 4, 8, 12, 16)
SMOKE_SNAPSHOTS = (1, 2)
ACCUMULATE = 8
VALID_MODELS = {}


class ResidualCNN(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, lr, rate, quant_features, weights, mean):
        n, _, h, w = lr.shape
        budget = math.log(rate / ORIGINAL_RATES[0]) / math.log(ORIGINAL_RATES[1] / ORIGINAL_RATES[0])
        q = quant_features.repeat_interleave(64, -2).repeat_interleave(64, -1)[..., :h, :w]
        channels = torch.cat([lr * 2 - 1, lr.new_full((n, 1, h, w), budget), q], dim=1)
        channels = F.pad(channels, (0, (-w) % 64, 0, (-h) % 64), mode="replicate")
        residual = self.head(self.encoder(channels))[:, 0]
        residual = residual - (residual * weights).sum((-2, -1), keepdim=True)
        positive = residual.amax((-2, -1), keepdim=True).clamp_min(1e-8)
        negative = (-residual).amax((-2, -1), keepdim=True).clamp_min(1e-8)
        scale = torch.minimum((1 - mean) / positive, mean / negative).clamp(max=1)
        return mean + residual * scale


def make_model():
    return ResidualCNN(FrozenController().model.base.encoder)


def locations(folder, smoke):
    spec = read(folder / "teacher_protocol.json")
    train = spec["pilot_ids"][:1] if smoke else spec["splits"]["train"]
    dev = spec["splits"]["dev"][:1] if smoke else spec["splits"]["dev"]
    all_rows = {row["id"]: row for row in manifest()}
    return [all_rows[i] for i in train], [all_rows[i] for i in dev]


def standardize(lr, qualities):
    center, spread = quant.load_scaler()
    raw = quant.quant_features(lr, qualities)
    return np.clip((raw - center) / spread, -5, 5)


def cache_path(folder, ident):
    return folder / "inputs" / f"{ident}.npz"


def prepare_source(row, folder):
    ident = row["id"]
    old = previous(ident)
    if sha(ROOT / row["lr"]) != old["asset_sha256"]["lr"]:
        raise ValueError(f"LR input changed for {ident}")
    lr = rgb(ROOT / row["lr"])
    quantized = standardize(lr, [r["proxy_q"] for r in old["rates"]])
    dest = cache_path(folder, ident)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, quant_features=quantized, lr=np.asarray(lr),
                            means=[r["alpha_mean"] for r in old["rates"]])
    tmp.replace(dest)


def prepare(folder, smoke, workers):
    train, dev = locations(folder, smoke)
    (folder / "inputs").mkdir(exist_ok=True)
    pending = [r for r in train + dev if not cache_path(folder, r["id"]).is_file()]
    if pending:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = [pool.submit(prepare_source, row, folder) for row in pending]
            for i, task in enumerate(as_completed(tasks), 1):
                task.result()
                if i % 40 == 0 or i == len(tasks):
                    print(f"LR features {i}/{len(tasks)}", flush=True)


def read_input(folder, ident):
    with np.load(cache_path(folder, ident)) as data:
        lr = torch.from_numpy(data["lr"]).permute(2, 0, 1)[None]
        features = torch.from_numpy(data["quant_features"])
        means = torch.tensor(data["means"], dtype=torch.float32).view(-1, 1, 1, 1)
    return lr, features, means


def supervision_weights(record, weights):
    """Downweight cells where two transfer directions scored nearly alike."""
    quality = np.zeros(weights.numel())
    counts = np.zeros_like(quality)
    for trial in record["trace"]:
        accepted = trial["accepted"]
        if accepted is None:
            continue
        exact = next(m["exact"] for m in trial["proposals"] if m["direction"] == accepted)
        alternatives = [trial["incumbent_lpips"]]
        for move in trial["proposals"]:
            if move["direction"] != accepted:
                metric = move["exact"] or move["shortlist"]
                if metric is not None:
                    alternatives.append(metric["interp_lpips"])
        margin = max(0., min(alternatives) - exact["interp_lpips"])
        cells = trial["cells"]
        quality[cells] += 0.25 + 0.75 * min(margin / 0.0002, 1.)
        counts[cells] += 1
    reliability = np.full_like(quality, 0.5)
    np.divide(quality, counts, out=reliability, where=counts > 0)
    combined = weights * torch.as_tensor(reliability.reshape(weights.shape), dtype=weights.dtype)
    return combined / combined.sum()


def read_train(folder, rows):
    examples = []
    for row in rows:
        ident = row["id"]
        lr, quant_maps, means = read_input(folder, ident)
        weights = None
        for ri, rate in enumerate(RATES):
            record = read(label_path(folder, ident, rate))
            if record["source_id"] != ident or record["target_bpp"] != rate:
                raise ValueError(f"Wrong teacher label for {ident} at {rate}")
            if weights is None:
                weights = torch.tensor(record["pixel_weights"], dtype=torch.float32)[None]
            target = torch.tensor(record["teacher_grid"], dtype=torch.float32)[None]
            score = record["uniform"]["interp_lpips"] - record["teacher"]["interp_lpips"]
            weight = 0.5 + min(max(score, 0) / 0.001, 3.0)
            examples.append((lr, quant_maps[ri:ri + 1], weights, means[ri], target,
                             supervision_weights(record, weights), weight, rate))
    return examples


def save_checkpoint(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def train(folder, device, smoke):
    rows, _ = locations(folder, smoke)
    status = folder / "train_status.json"
    snapshots = SMOKE_SNAPSHOTS if smoke else SNAPSHOTS
    protocol_path = folder / "train_protocol.json"
    label_hash = hashlib.sha256()
    for row in rows:
        for rate in RATES:
            label_hash.update(bytes.fromhex(sha(label_path(folder, row["id"], rate))))
    spec = dict(seed=SEED, teacher_labels_sha256=label_hash.hexdigest(), teacher_protocol_sha256=sha(folder / "teacher_protocol.json"),
                script_sha256=sha(Path(__file__)), checkpoint_sha256=sha(CKPT), scaler_sha256=sha(SCALER),
                source_count=len(rows), rates=list(RATES), snapshots=list(snapshots),
                head_epochs=1 if smoke else HEAD_EPOCHS, grad_accumulate=ACCUMULATE,
                optimizer="AdamW 1e-4 weight decay; head 3e-4 then 1e-4, last two encoder blocks 2e-5",
                loss="Huber beta=0.05 on alpha; fixed pixel areas weighted by transfer confidence; "
                "source weight 0.5+clip(gain/0.001,0,3)",
                criterion="Maximize minimum four-budget dev mean gain, tie break on mean absolute interpolated JPEG LPIPS")
    if protocol_path.exists() and read(protocol_path) != spec:
        raise ValueError("CNN training protocol changed")
    if not protocol_path.exists():
        save_json(protocol_path, spec)
    (folder / "snapshots").mkdir(exist_ok=True)
    latest = folder / "latest.pt"
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = device == "cuda"
    if gpu:
        torch.cuda.set_per_process_memory_fraction(0.20)
    model = make_model().to(device)
    late = list(model.encoder.children())[-6:]
    late_parameters = [p for module in late for p in module.parameters()]
    optimizer = torch.optim.AdamW([{"params": model.head.parameters(), "lr": 3e-4},
                                  {"params": late_parameters, "lr": 2e-5}], weight_decay=1e-4)
    start, history = 1, []
    if latest.exists():
        old = torch.load(latest, map_location=device, weights_only=True)
        if old["protocol_sha256"] != sha(protocol_path):
            raise ValueError("Checkpoint training protocol changed")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        history = old["history"]
        start = old["epoch"] + 1
        if old["epoch"] in snapshots and not (folder / "snapshots" / f"epoch_{old['epoch']:03d}.pt").exists():
            save_checkpoint(folder / "snapshots" / f"epoch_{old['epoch']:03d}.pt",
                            {k: old[k] for k in ("model", "epoch", "protocol_sha256")})
    samples = read_train(folder, rows) if start <= snapshots[-1] else []
    for epoch in range(start, snapshots[-1] + 1):
        thaw = epoch > spec["head_epochs"]
        model.train()
        model.encoder.requires_grad_(False)
        for param in late_parameters:
            param.requires_grad_(thaw)
        optimizer.param_groups[0]["lr"] = 1e-4 if thaw else 3e-4
        order = np.random.default_rng(SEED + epoch).permutation(len(samples))
        save_json(status, dict(time=now(), stage="training", epoch=epoch, total_epochs=snapshots[-1],
                               device=device, encoder_thawed=thaw, completed_samples=0, total_samples=len(samples)))
        loss_sum = 0.
        for pos in range(0, len(order), ACCUMULATE):
            pack = order[pos:pos + ACCUMULATE]
            optimizer.zero_grad(set_to_none=True)
            for i in pack:
                lr, features, weights, mean, target, loss_weights, confidence, rate = samples[i]
                image = lr.to(device, dtype=torch.float32) / 255.
                features, weights, mean, target = (item.to(device) for item in (features, weights, mean, target))
                loss_weights = loss_weights.to(device)
                pred = model(image, rate, features, weights, mean)
                error = F.smooth_l1_loss(pred, target, reduction="none", beta=0.05)
                loss = (error * loss_weights).sum() * confidence
                (loss / len(pack)).backward()
                loss_sum += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if pos and pos % 480 == 0:
                save_json(status, dict(time=now(), stage="training", epoch=epoch, total_epochs=snapshots[-1],
                                       device=device, encoder_thawed=thaw, completed_samples=pos,
                                       total_samples=len(samples)))
        history.append(dict(epoch=epoch, loss=loss_sum / len(samples), encoder_thawed=thaw))
        state = dict(model=model.state_dict(), epoch=epoch, protocol_sha256=sha(protocol_path))
        save_checkpoint(latest, dict(**state, optimizer=optimizer.state_dict(), history=history))
        if epoch in snapshots:
            save_checkpoint(folder / "snapshots" / f"epoch_{epoch:03d}.pt", state)
        print(f"Epoch {epoch}/{snapshots[-1]}, loss={history[-1]['loss']:.6f}", flush=True)
    save_json(folder / "train_history.json", history)
    save_json(status, dict(time=now(), stage="complete", epoch=snapshots[-1], device=device))


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model().eval()
    model.load_state_dict(state["model"])
    return model


def init_validation(threads, checkpoints):
    init_worker(threads)
    for epoch, path in checkpoints.items():
        VALID_MODELS[epoch] = load_model(path)


def strict_pair(first, second, rate):
    return (max(first["relative_error"], second["relative_error"]) <= 0.02
            and abs(first["bpp"] - second["bpp"]) <= 0.02 * rate)


@torch.inference_mode()
def validate_source(folder, row, todo, prior):
    ident = row["id"]
    for kind in ("lr", "hr", "sr"):
        if sha(ROOT / row[kind]) != prior["asset_sha256"][kind]:
            raise ValueError(f"Validation {kind} changed for {ident}")
    lr, gt, base, sr = assets(row)
    jpeg.METRIC.set_gt(gt)
    weights = torch.tensor(pixel_weights(*base.size), dtype=torch.float32)[None]
    cached_lr, features, means = read_input(folder, ident)
    if not torch.equal(tensor(lr)[None], cached_lr.float() / 255.):
        raise ValueError(f"Validation LR cache differs for {ident}")
    for epoch in todo:
        model = VALID_MODELS[epoch]
        results = []
        for ri, rate in enumerate(RATES):
            uniform = prior["rates"][ri]["candidates"][0]
            grid = model(cached_lr.float() / 255., rate, features[ri:ri + 1], weights, means[ri])
            full = alpha_map(grid[0].numpy(), *base.size)
            drift = float(full.mean(dtype=np.float64)) - float(means[ri].item())
            if not (-2e-7 <= full.min() <= full.max() <= 1.0000002 and abs(drift) <= 5e-7):
                raise ValueError(f"Student alpha constraint failed for {ident}: {drift}")
            metric = measure(blend(base, sr, full), rate)
            strict = strict_pair(uniform, metric, rate)
            results.append(dict(source_id=ident, target_bpp=rate,
                                alpha_mean_drift=drift, strict_pair=strict,
                                actual_gain=uniform["lpips"] - metric["lpips"], **metric))
        save_json(validation_path(folder, epoch, ident), results)
    return ident, len(todo)


def validation_path(folder, epoch, ident):
    return folder / "validation" / f"epoch_{epoch:03d}" / f"{ident}.json"


def summary(folder, ids, epoch):
    rows = [r for ident in ids for r in read(validation_path(folder, epoch, ident))]
    prior = {}
    with (PRIOR / "per_source.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            prior[row["source_id"], float(row["target_bpp"]), row["method"]] = float(row["lpips"])
    output = []
    for row in rows:
        key = row["source_id"], row["target_bpp"]
        values = {method: prior[key + (method,)] for method in ("uniform", "fixed_lambda", "predicted_lambda")}
        row.update({f"{m}_lpips": v for m, v in values.items()})
        row.update({f"gain_vs_{m}": v - row["interp_lpips"] if row["interp_lpips"] is not None else None
                    for m, v in values.items()})
    for ri, rate in enumerate(RATES):
        group = [r for r in rows if r["target_bpp"] == rate]
        common = [r for r in group if r["interp_lpips"] is not None]
        values = [r["interp_lpips"] if r["interp_lpips"] is not None else 1.0 for r in group]
        gains = [r["uniform_lpips"] - v for r, v in zip(group, values)]
        info = dict(epoch=epoch, target_bpp=rate, n=len(common), total=len(group), dev_lpips=float(np.mean(values)),
                    selection_gain=float(np.mean(gains)), strict_n=sum(r["strict_pair"] for r in group),
                    strict_mean_gain=float(np.mean([r["actual_gain"] for r in group if r["strict_pair"]]))
                    if any(r["strict_pair"] for r in group) else None)
        draws = np.random.default_rng(SEED + ri).integers(len(common), size=(10000, len(common))) if common else None
        for method in ("uniform", "fixed_lambda", "predicted_lambda"):
            g = np.array([r[f"gain_vs_{method}"] for r in common])
            lo, hi = paired_ci(g, draws)
            info.update({f"gain_vs_{method}": float(g.mean()) if len(g) else None,
                         f"ci95_low_vs_{method}": lo, f"ci95_high_vs_{method}": hi})
        output.append(info)
    return output, rows


def write_report(folder, best_epoch, best_summary):
    pilot = list(csv.DictReader((folder / "pilot_summary.csv").open()))[0]
    result = ["# 区域控制器稳定性-第三步", "", "## 真实 JPEG 教师和空间残差 CNN", "",
              f"64 张训练图的 0.4541 bpp 教师试验平均收益 {float(pilot['mean_gain']):+.6f}，"
              f"改善 {pilot['wins']}/64 张，相对固定 λ 的收益 {float(pilot['mean_gain_vs_fixed']):+.6f}。"
              "教师搜索使用 GT，收益为训练标签诊断。每个候选先使用真实 JPEG 搜索码率端点，"
              "接受的转移和教师终点均由完整 Q=1–100 扫描确认。", "",
              f"720 张图 × 四档码率用于训练。第 {best_epoch} 轮在 80 张开发图上取得最高的"
              "最差码率平均收益。下表区间按图配对重采样，独立保留集仍待评估。", "",
              "| bpp | 成对图数 | 残差 CNN LPIPS | 相对统一 α 收益（95% CI） | 相对固定 λ 收益 | 相对逐图 λ 收益 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for row in best_summary:
        f = lambda key: f"{row[key]:+.6f}" if row[key] is not None else "—"
        result.append(f"| {row['target_bpp']:g} | {row['n']} | {row['dev_lpips']:.6f} | "
                      f"{f('gain_vs_uniform')} [{f('ci95_low_vs_uniform')}, {f('ci95_high_vs_uniform')}] | "
                      f"{f('gain_vs_fixed_lambda')} | {f('gain_vs_predicted_lambda')} |")
    tmp = folder / "report.tmp"
    tmp.write_text("\n".join(result) + "\n")
    tmp.replace(folder / "report.md")


def validate(folder, smoke, workers):
    _, dev = locations(folder, smoke)
    epochs = SMOKE_SNAPSHOTS if smoke else SNAPSHOTS
    ids = [r["id"] for r in dev]
    checkpoints = {epoch: folder / "snapshots" / f"epoch_{epoch:03d}.pt" for epoch in epochs}
    protocol = dict(snapshots={str(e): sha(p) for e, p in checkpoints.items()}, sources=ids,
                    evaluated_script_sha256=sha(Path(__file__)))
    frozen = folder / "validation_protocol.json"
    if frozen.exists() and read(frozen) != protocol:
        raise ValueError("Validation checkpoints or protocol changed")
    save_json(frozen, protocol)
    waiting = [(row, [e for e in epochs if not validation_path(folder, e, row["id"]).exists()]) for row in dev]
    waiting = [(row, missing) for row, missing in waiting if missing]
    done = len(ids) * len(epochs) - sum(len(missing) for _, missing in waiting)
    status = folder / "validation_status.json"
    total = len(ids) * len(epochs)
    save_json(status, dict(time=now(), stage="running", complete=done, total=total))
    if waiting:
        fingerprints = read(PRIOR / "training_protocol.json")["labels_sha256"]
        with ProcessPoolExecutor(max_workers=min(workers, len(waiting)),
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=init_validation, initargs=(4, checkpoints)) as pool:
            all_tasks = []
            for row, todo in waiting:
                path = PRIOR / "sources" / f"{row['id']}.json"
                if sha(path) != fingerprints[row["id"]]:
                    raise ValueError(f"Prior development references changed for {row['id']}")
                all_tasks.append(pool.submit(validate_source, folder, row, todo, read(path)))
            for task in as_completed(all_tasks):
                ident, n = task.result()
                done += n
                save_json(status, dict(time=now(), stage="running", complete=done, total=total, latest=ident))
                print(f"Validation {done}/{total} {ident}", flush=True)
    all_summary, best_key, best_epoch, best_rows, best_summary = [], None, None, None, None
    for epoch in epochs:
        scores, rows = summary(folder, ids, epoch)
        key = (min(row["selection_gain"] for row in scores), -np.mean([row["dev_lpips"] for row in scores]))
        if best_key is None or key > best_key:
            best_key, best_epoch, best_rows, best_summary = key, epoch, rows, scores
        all_summary.extend(scores)
    write_csv(folder / "dev_checkpoint_summary.csv", all_summary)
    write_csv(folder / "summary.csv", best_summary)
    write_csv(folder / "per_source.csv", best_rows)
    selected = torch.load(checkpoints[best_epoch], map_location="cpu", weights_only=True)
    save_checkpoint(folder / "best.pt", selected)
    if not smoke:
        write_report(folder, best_epoch, best_summary)
    save_json(status, dict(time=now(), stage="complete", complete=total, total=total, best_epoch=best_epoch,
                           best_sha256=sha(folder / "best.pt"), reserve_test_used=False))
    print(f"Selected epoch {best_epoch}, worst mean gain {best_key[0]:+.6f}", flush=True)


@torch.inference_mode()
def infer(image, rate, checkpoint, alpha_path):
    lr = rgb(image)
    base = lr.resize((lr.width * 4, lr.height * 4), Image.Resampling.BICUBIC)
    _, full, quality = FrozenController().features_and_alpha(lr, base, (rate,))[0]
    mean = torch.tensor(float(full.mean()), dtype=torch.float32).view(1, 1, 1)
    weights = torch.tensor(pixel_weights(*base.size), dtype=torch.float32)[None]
    features = torch.from_numpy(standardize(lr, [quality]))
    model = load_model(checkpoint)
    grid = model(tensor(lr)[None], rate, features, weights, mean)
    alpha = alpha_map(grid[0].numpy(), *base.size)
    np.save(alpha_path, alpha)
    print(json.dumps(dict(target_bpp=rate, alpha_mean=float(alpha.mean(dtype=np.float64)),
                          uniform_alpha=float(mean.item()), alpha_std=float(alpha.std(dtype=np.float64)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("prepare", "train", "validate"):
        command = stages.add_parser(stage)
        command.add_argument("--smoke", action="store_true")
        if stage != "train":
            command.add_argument("--workers", type=int, default=16)
        else:
            command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    deployment = stages.add_parser("infer")
    deployment.add_argument("lr", type=Path)
    deployment.add_argument("bpp", type=float, choices=RATES)
    deployment.add_argument("alpha_map", type=Path)
    deployment.add_argument("--checkpoint", type=Path, default=OUT / "best.pt")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "infer":
        infer(args.lr, args.bpp, args.checkpoint, args.alpha_map)
        return
    folder = OUT / "smoke" if args.smoke else OUT
    status = folder / f"{args.stage}_status.json"
    try:
        if args.stage == "prepare":
            prepare(folder, args.smoke, args.workers)
        elif args.stage == "train":
            train(folder, args.device, args.smoke)
        else:
            validate(folder, args.smoke, args.workers)
    except torch.cuda.OutOfMemoryError as exc:
        save_json(status, dict(time=now(), stage="waiting_gpu", error=str(exc)))
        sys.exit(75)
    except BaseException as exc:
        save_json(status, dict(time=now(), stage="failed", error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
