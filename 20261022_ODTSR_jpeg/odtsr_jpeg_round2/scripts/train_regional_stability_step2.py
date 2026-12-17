"""Fit and use a small per-image lambda head over the frozen quantization CNN."""

import argparse
import csv
import fcntl
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from collect_regional_stability_step2 import (
    FIXED, LAMBDAS, NAME, OUT, RATES, ROOT, FrozenController, alpha_for_lambda,
)
from common import now, rgb, save_json, sha


SEED = 20261130
FEATURE_COUNT = 130
HIDDEN = 32
GAIN_SCALE = 0.001
MISSING_SCORE = 1.0
EPOCHS = 80
PATIENCE = 15
METHODS = ("uniform", "fixed_lambda", "predicted_lambda", "oracle")


class LambdaHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURE_COUNT, HIDDEN), nn.SiLU(),
                                 nn.Linear(HIDDEN, len(LAMBDAS) - 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        positive = self.net(features)
        return torch.cat((torch.zeros_like(positive[..., :1]), positive * GAIN_SCALE), dim=-1)


def read_labels(folder, source_ids, split):
    vectors, measures, records = [], [], []
    for ident in source_ids:
        record = json.loads((folder / "sources" / f"{ident}.json").read_text())
        if record["source_id"] != ident or record["split"] != split:
            raise ValueError(f"Bad label source or split for {ident}")
        if tuple(rate["target_bpp"] for rate in record["rates"]) != RATES:
            raise ValueError(f"Bad budget coverage for {ident}")
        for rate in record["rates"]:
            candidates = rate["candidates"]
            if tuple(row["lambda_value"] for row in candidates) != LAMBDAS:
                raise ValueError(f"Bad lambda coverage for {ident} at {rate['target_bpp']}")
            if any(not item["exhaustive"] for item in candidates):
                raise ValueError(f"Non-exhaustive label for {ident} at {rate['target_bpp']}")
            vectors.append(rate["features"])
            measures.append([r["interp_lpips"] for r in candidates])
            records.append((ident, rate))
    features = torch.tensor(vectors, dtype=torch.float32)
    lpips = torch.from_numpy(np.asarray(measures, dtype=np.float64))
    if features.shape != (len(records), FEATURE_COUNT) or not features.isfinite().all() or lpips.isinf().any():
        raise ValueError(f"Invalid {split} features or labels")
    return features, lpips, records


def validation(model, features, scores):
    with torch.inference_mode():
        predictions = model(features)
        chosen = predictions.argmax(dim=-1)
        lpips = scores.gather(1, chosen[:, None])[:, 0]
        criterion = lpips.nan_to_num(nan=MISSING_SCORE).reshape(-1, len(RATES)).mean(0)
    return chosen, predictions, lpips, criterion


def fit(train_features, train_scores, dev_features, dev_scores):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    mean = train_features.mean(0)
    std = train_features.std(0, correction=0).clamp_min(1e-6)
    train_x, dev_x = (train_features - mean) / std, (dev_features - mean) / std
    targets = (train_scores[:, :1] - train_scores[:, 1:]).float()
    mask = targets.isfinite()
    active = torch.where(mask.any(1))[0]
    if not len(active):
        raise ValueError("Training labels contain no bracketed regional vs uniform pairs")
    targets = targets.nan_to_num()
    model = LambdaHead()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best_score = float("inf")
    history = []
    for epoch in range(EPOCHS + 1):
        error_sum, n = 0.0, 0
        if epoch:
            model.train()
            for ids in active[torch.randperm(len(active), generator=rng)].split(128):
                valid = mask[ids]
                predicted = model(train_x[ids])[:, 1:]
                loss = F.smooth_l1_loss(predicted[valid] / GAIN_SCALE, targets[ids][valid] / GAIN_SCALE)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                error_sum += float(loss.detach()) * int(valid.sum())
                n += int(valid.sum())
        model.eval()
        _, _, selected, dev = validation(model, dev_x, dev_scores)
        score = float(dev.mean())
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        history.append(dict(epoch=epoch, train_huber=error_sum / n if n else None,
                            dev_mean_lpips=score, dev_budget_lpips=dev.tolist(),
                            dev_unbracketed=int(selected.isnan().sum()), best_epoch=best_epoch))
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, mean, std, best_epoch, history, mask


def paired_ci(values, draws):
    if not len(values):
        return None, None
    return tuple(float(v) for v in np.quantile(values[draws].mean(axis=1), (0.025, 0.975)))


def summarize(dev_scores, dev_records, choices, predictions):
    per_image, summary = [], []
    fixed_ids = [LAMBDAS.index(x) for x in FIXED]
    for idx, (ident, rate) in enumerate(dev_records):
        rate_index = idx % len(RATES)
        candidates = rate["candidates"]
        uniform = candidates[0]
        fixed = candidates[fixed_ids[rate_index]]
        oracle_id = int(dev_scores[idx].nan_to_num(nan=float("inf")).argmin())
        for method, action in zip(METHODS, (0, fixed_ids[rate_index], int(choices[idx]), oracle_id)):
            result = candidates[action]
            bpp = rate["target_bpp"]
            strict = (max(uniform["relative_error"], result["relative_error"]) <= 0.02
                      and abs(uniform["bpp"] - result["bpp"]) <= 0.02 * bpp)
            per_image.append(dict(source_id=ident, target_bpp=bpp, method=method,
                                  lambda_value=LAMBDAS[action], common_all_candidates=bool(dev_scores[idx].isfinite().all()),
                                  lpips=result["interp_lpips"], uniform_lpips=uniform["interp_lpips"],
                                  fixed_lpips=fixed["interp_lpips"], actual_lpips=result["lpips"],
                                  actual_bpp=result["bpp"], quality=result["quality"], strict_pair=strict,
                                  actual_gain_vs_uniform=uniform["lpips"] - result["lpips"],
                                  predicted_gains=predictions[idx].tolist() if method == "predicted_lambda" else None))
    rng = np.random.default_rng(SEED)
    for rate in RATES:
        matching = [r for r in per_image if r["target_bpp"] == rate]
        common_n = sum(r["common_all_candidates"] for r in matching if r["method"] == "uniform")
        draws = rng.integers(common_n, size=(10000, common_n)) if common_n else None
        for method in METHODS:
            all_rows = [r for r in matching if r["method"] == method]
            rows = [r for r in all_rows if r["common_all_candidates"]]
            gain = np.array([r["uniform_lpips"] - r["lpips"] for r in rows])
            fixed_gain = np.array([r["fixed_lpips"] - r["lpips"] for r in rows])
            lo, hi = paired_ci(gain, draws)
            fixed_lo, fixed_hi = paired_ci(fixed_gain, draws)
            strict = [r["actual_gain_vs_uniform"] for r in all_rows if r["strict_pair"]]
            summary.append(dict(target_bpp=rate, method=method, total=len(all_rows), n=common_n,
                                lpips=float(np.mean([r["lpips"] for r in rows])) if rows else None,
                                unbracketed=sum(r["lpips"] is None for r in all_rows),
                                mean_gain=float(gain.mean()) if common_n else None, ci95_low=lo, ci95_high=hi,
                                mean_gain_vs_fixed=float(fixed_gain.mean()) if common_n else None,
                                ci95_vs_fixed_low=fixed_lo, ci95_vs_fixed_high=fixed_hi,
                                wins=int((gain > 1e-5).sum()), losses=int((gain < -1e-5).sum()),
                                strict_n=len(strict), strict_mean_gain=float(np.mean(strict)) if strict else None,
                                lambda_counts={str(lam): sum(r["lambda_value"] == lam for r in all_rows)
                                               for lam in LAMBDAS}))
    return summary, per_image


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in rows)
    tmp.replace(path)


def write_report(folder, best_epoch, summary, mask, parameters):
    def signed(value):
        return f"{value:+.6f}" if value is not None else "—"

    report = [f"# {NAME}", "", "## 冻结 CNN，逐图选择 λ", "",
              f"720 张训练图、80 张开发图。预测头共有 {parameters} 个可训练参数。"
              f"输入为预算、冻结 CNN 末层各通道的空间均值和标准差、平滑后 α 图的空间标准差。"
              f"Huber 损失的阈值为 0.001 LPIPS；训练输入标准化仅用训练集。开发集选中第 {best_epoch} 轮。",
              "", "同码率 LPIPS 由真实 JPEG 的上下码率端点插值得到。每档主表使用五个 λ 均能匹配码率的共同样本，"
              "置信区间按图配对 bootstrap。固定 λ 沿用第一步开发集择优值，逐图 λ 的预测头也用本批开发图选模。"
              "独立保留测试集仍待评估。", "",
              "| bpp | 共同图数 | 统一 α LPIPS | 逐图 λ LPIPS | 逐图 λ 收益（95% CI） | 固定 λ 收益 | 逐图相对固定收益（95% CI） | 逐图 GT 择优收益 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for index, rate in enumerate(RATES):
        uniform, fixed, selected, oracle = summary[index * len(METHODS):(index + 1) * len(METHODS)]
        report.append(f"| {rate:g} | {selected['n']} | {signed(uniform['lpips']).lstrip('+')} | "
                      f"{signed(selected['lpips']).lstrip('+')} | {signed(selected['mean_gain'])} "
                      f"[{signed(selected['ci95_low'])}, {signed(selected['ci95_high'])}] | "
                      f"{signed(fixed['mean_gain'])} | {signed(selected['mean_gain_vs_fixed'])} "
                      f"[{signed(selected['ci95_vs_fixed_low'])}, {signed(selected['ci95_vs_fixed_high'])}] | "
                      f"{signed(oracle['mean_gain'])} |")
    low_row = summary[2]
    all_positive = all(row['ci95_low'] is not None and row['ci95_low'] > 0
                       for row in summary if row['method'] == 'predicted_lambda')
    report += ["", f"0.4541 bpp 上选择 λ=0 的图数为 {low_row['lambda_counts']['0.0']}/{low_row['total']}。",
               "四档开发集的 95% 区间下界均为正。" if all_positive else "开发集还有码率的 95% 区间下界未超过 0。",
               "", "各档有效训练标签数（四个非零候选对统一 α）为 "
               + "、".join(f"{rate:g} bpp {int(mask[i::len(RATES)].sum())}/2880" for i, rate in enumerate(RATES)) + "。",
               "", "逐图选择、实际码率和严格码率配对另见 `per_source.csv` 与 `summary.csv`。"]
    tmp = folder / "report.tmp"
    tmp.write_text("\n".join(report) + "\n")
    tmp.replace(folder / "report.md")


def train(folder, smoke):
    label_protocol = folder / "label_protocol.json"
    checkpoint = folder / "lambda_head.pt"
    spec = json.loads(label_protocol.read_text())
    train_ids, dev_ids = spec["splits"]["train"], spec["splits"]["dev"]
    if smoke:
        train_ids, dev_ids = train_ids[:1], dev_ids[:1]
    label_status = json.loads((folder / "label_status.json").read_text())
    if label_status["stage"] != "complete" or label_status["complete"] != len(train_ids) + len(dev_ids):
        raise ValueError("Finish collecting the prescribed labels first")
    for relative, digest in spec["protected_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Frozen label dependency changed: {relative}")
    spec_hash = sha(label_protocol)
    schedule = dict(seed=SEED, features=FEATURE_COUNT, hidden=HIDDEN, gain_scale=GAIN_SCALE,
                    huber_delta=GAIN_SCALE, optimizer="AdamW", learning_rate=1e-3, weight_decay=1e-2,
                    batch_size=128, max_epochs=EPOCHS, patience=PATIENCE, missing_score=MISSING_SCORE,
                    selection="Minimize mean matched-rate development LPIPS, equal image/rate weighting",
                    script_sha256=sha(Path(__file__)), label_protocol_sha256=spec_hash, smoke=smoke)
    label_fingerprints = {ident: sha(folder / "sources" / f"{ident}.json") for ident in train_ids + dev_ids}
    protocol_path = folder / "training_protocol.json"
    training_spec = dict(**schedule, labels_sha256=label_fingerprints)
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != training_spec:
        raise ValueError("Training protocol or completed labels changed")
    save_json(protocol_path, training_spec)
    train_x, train_y, _ = read_labels(folder, train_ids, "train")
    dev_x, dev_y, records = read_labels(folder, dev_ids, "dev")
    model, mean, std, epoch, history, mask = fit(train_x, train_y, dev_x, dev_y)
    chosen, preds, _, _ = validation(model, (dev_x - mean) / std, dev_y)
    summary, per_image = summarize(dev_y, records, chosen, preds)
    save_json(folder / "history.json", history)
    write_csv(folder / "per_source.csv", per_image)
    write_csv(folder / "summary.csv", summary)
    if not smoke:
        write_report(folder, epoch, summary, mask, sum(p.numel() for p in model.parameters()))
    temp = checkpoint.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), mean=mean, std=std, epoch=epoch,
                    training_protocol_sha256=sha(protocol_path), label_protocol_sha256=spec_hash,
                    lambdas=LAMBDAS, rates=RATES, smoke=smoke), temp)
    temp.replace(checkpoint)
    save_json(folder / "status.json", dict(time=now(), stage="complete", smoke=smoke, best_epoch=epoch,
              trained_sources=len(train_ids), dev_sources=len(dev_ids), checkpoint_sha256=sha(checkpoint),
              available_train_targets=int(mask.sum()), possible_train_targets=mask.numel(),
              reserve_test_used=False))
    print(f"Training complete: {len(train_ids)} train, {len(dev_ids)} dev, best epoch {epoch}", flush=True)


def load_head(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["lambdas"] != LAMBDAS or state["rates"] != RATES:
        raise ValueError("Checkpoint budget or lambda candidates are unsupported")
    model = LambdaHead().eval()
    model.load_state_dict(state["model"])
    return model, state["mean"], state["std"]


@torch.inference_mode()
def infer(lr, rate, checkpoint):
    base = lr.resize((lr.width * 4, lr.height * 4), Image.Resampling.BICUBIC)
    vector, full_alpha, _ = FrozenController().features_and_alpha(lr, base, (rate,))[0]
    head, mean, std = load_head(checkpoint)
    scores = head((torch.tensor(vector, dtype=mean.dtype) - mean) / std)
    selected = LAMBDAS[int(scores.argmax())]
    alpha = alpha_for_lambda(full_alpha, float(full_alpha.mean()), selected)
    return selected, scores.tolist(), np.broadcast_to(alpha, full_alpha.shape).astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    fit_parser = stages.add_parser("train")
    fit_parser.add_argument("--smoke", action="store_true")
    infer_parser = stages.add_parser("infer")
    infer_parser.add_argument("lr", type=Path)
    infer_parser.add_argument("target_bpp", type=float, choices=RATES)
    infer_parser.add_argument("--checkpoint", type=Path, default=OUT / "lambda_head.pt")
    infer_parser.add_argument("--alpha-map", type=Path)
    args = parser.parse_args()
    if args.stage == "infer":
        torch.set_num_threads(4)
        selected, scores, alpha = infer(rgb(args.lr), args.target_bpp, args.checkpoint)
        if args.alpha_map:
            np.save(args.alpha_map, alpha)
        print(json.dumps(dict(target_bpp=args.target_bpp, lambda_value=selected,
                              predicted_gains=dict(zip(LAMBDAS, scores))), indent=2))
        return
    torch.set_num_threads(2)
    folder = OUT / "smoke" if args.smoke else OUT
    with (folder / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_json(folder / "status.json", dict(time=now(), stage="training", smoke=args.smoke))
        try:
            train(folder, args.smoke)
        except BaseException as exc:
            save_json(folder / "status.json", dict(time=now(), stage="failed", error=repr(exc)))
            raise


if __name__ == "__main__":
    main()
