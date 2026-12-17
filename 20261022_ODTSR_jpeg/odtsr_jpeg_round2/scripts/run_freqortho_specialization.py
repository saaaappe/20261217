"""Train CNN-FreqOrtho-SR and compare it with the transferred CNN(II)."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
import csv
import fcntl
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Event
import time

import numpy as np
import torch

import collect_regional_transfer_teacher as teacher
import evaluate_backbone_quality as benchmark
import train_regional_transfer_cnn as training
from collect_regional_stability_step2 import ExactRates
from common import ROOT, blend, manifest, now, rgb, save_json, sha
from generate_freqortho_training import BACKBONE, GENERATION, RESULTS, RUN, padded_size, raw_path
from train_regional_stability_step2 import paired_ci, write_csv


ORIGINAL = RESULTS / BACKBONE
ARCHIVE = ORIGINAL / "evaluation"
CHECKPOINT = RUN / "CNN-FreqOrtho-SR.pt"
EPOCH = 12
POLL = 20


def lock_file(path):
    lock = path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def on_gpu(stage, command, stop=None):
    """Use an idle GPU now or wait, retaining completed files on CUDA OOM."""
    queue = RESULTS / "gpu_queue"
    queue.mkdir(exist_ok=True)
    cooldown = {}
    log = RUN / f"{stage}.log"
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if stage == "generation":
        env.update(PYTHONPATH=str(RESULTS / "deps_pisa"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    while stop is None or not stop.is_set():
        complete = GENERATION / "complete.json"
        if stage == "generation":
            if complete.exists():
                if teacher.read(complete)["protocol_sha256"] != sha(GENERATION / "protocol.json"):
                    raise ValueError("Training SR generation marker differs from its protocol")
                return
            GENERATION.mkdir(parents=True, exist_ok=True)
            external = lock_file(GENERATION / "run.lock")
            if external is None:
                stop.wait(POLL)
                continue
            external.close()
        snapshot = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15, check=True,
        )
        for index, uuid, used, free, util in csv.reader(snapshot.stdout.splitlines(), skipinitialspace=True):
            if int(used) > 512 or int(free) < 18432 or int(util) > 10 or time.monotonic() < cooldown.get(uuid, 0):
                continue
            lock = lock_file(queue / f"{uuid}.lock")
            if lock is None:
                continue
            with lock, log.open("ab") as stream:
                offset = stream.tell()
                print(f"{now()} {stage}: GPU {index}", flush=True)
                save_json(RUN / f"{stage}_gpu.json", dict(time=now(), stage="running", gpu=int(index), uuid=uuid))
                with subprocess.Popen([sys.executable, "-B", "-u", *command], cwd=ROOT,
                                      env=dict(env, CUDA_VISIBLE_DEVICES=uuid),
                                      stdout=stream, stderr=subprocess.STDOUT,
                                      start_new_session=True) as process:
                    if stop is not None:
                        while process.poll() is None and not stop.wait(2):
                            pass
                        if process.poll() is None:
                            os.killpg(process.pid, 15)
                    result = process.wait()
            if stop is not None and stop.is_set():
                return
            if result == 0:
                if stage == "generation" and not complete.exists():
                    raise RuntimeError("Generation finished without verifying the training outputs")
                save_json(RUN / f"{stage}_gpu.json", dict(time=now(), stage="complete", gpu=int(index), uuid=uuid))
                return
            with log.open("rb") as stream:
                stream.seek(offset)
                retries = re.search(br"CUDA out of memory|no CUDA GPUs are available", stream.read(), re.I)
            if result != 75 and not retries:
                raise RuntimeError(f"{stage} exited {result}; see {log}")
            cooldown[uuid] = time.monotonic() + 120
        save_json(RUN / f"{stage}_gpu.json", dict(time=now(), stage="waiting_gpu"))
        if stop is None:
            time.sleep(POLL)
        else:
            stop.wait(POLL)


def freeze_teacher():
    old = teacher.read(teacher.OUT / "teacher_protocol.json")
    current = {split: [r["id"] for r in manifest() if r["split"] == split] for split in ("train", "dev")}
    if current != old["splits"] or tuple(old["rates"]) != teacher.RATES:
        raise ValueError("Source split or budgets changed")
    backend = (teacher.Image.__version__, teacher.features.version("jpg"))
    if backend != (old["jpeg"]["pillow"], old["jpeg"]["libjpeg"]):
        raise ValueError("Pillow/libjpeg differs from CNN(II)")
    files = [teacher.OUT / "teacher_protocol.json", GENERATION / "protocol.json",
             teacher.PRIOR / "training_protocol.json", training.CKPT, training.SCALER,
             ROOT / "scripts/common.py", ROOT / "scripts/diagnose_teacher.py",
             ROOT / "scripts/collect_regional_stability_step2.py",
             ROOT / "scripts/collect_regional_transfer_teacher.py", Path(__file__)]
    protocol = dict(**old, backbone="FreqOrtho-SR", selection="Fixed epoch 12 before evaluation",
                    input_cache="CNN(II) training LR, quantization features and frozen CNN(I) means",
                    specialization_sha256={str(p.relative_to(ROOT)): sha(p) for p in files})
    path = RUN / "teacher_protocol.json"
    if path.exists() and teacher.read(path) != protocol:
        raise ValueError("Specialized teacher protocol changed")
    save_json(path, protocol)
    return protocol


def label_source(row, indices, fingerprint, sr_sha, input_sha):
    ident = row["id"]
    prior_path = teacher.PRIOR / "sources" / f"{ident}.json"
    prior = teacher.read(prior_path)
    if sha(prior_path) != fingerprint or row["split"] != "train" or prior["split"] != "train":
        raise ValueError(f"Training split or reference changed for {ident}")
    for kind in ("lr", "hr"):
        if sha(ROOT / row[kind]) != prior["asset_sha256"][kind]:
            raise ValueError(f"{ident}: {kind} changed")
    lr, gt = (rgb(ROOT / row[kind]) for kind in ("lr", "hr"))
    if gt.size != (lr.width * 4, lr.height * 4):
        raise ValueError(f"{ident}: LR and HR dimensions differ")
    sr = rgb(raw_path(row))
    if sr.size != padded_size(row):
        raise ValueError(f"{ident}: invalid FreqOrtho-SR dimensions {sr.size}")
    sr = sr.crop((0, 0, *gt.size))
    base = lr.resize(gt.size, teacher.Image.Resampling.BICUBIC)
    teacher.METRIC.set_gt(gt)
    weights = teacher.pixel_weights(*gt.size)
    _, _, means = training.read_input(RUN, ident)
    for ri in indices:
        rate = teacher.RATES[ri]
        mean = prior["rates"][ri]["alpha_mean"]
        if means[ri].item() != float(np.float32(mean)):
            raise ValueError(f"{ident}: cached alpha mean differs at {rate}")
        uniform = ExactRates(blend(base, sr, mean)).result(rate)
        if uniform is None:
            raise ValueError(f"{ident}: missing JPEG bracket at {rate} bpp")
        rng = np.random.default_rng(np.random.SeedSequence([teacher.SEED, int(ident), ri]))
        grid, result, trace = teacher.search(base, sr, mean, rate, uniform, weights, rng, False)
        save_json(teacher.label_path(RUN, ident, rate),
                  dict(source_id=ident, target_bpp=rate, alpha_mean=mean, teacher_grid=grid.tolist(),
                       pixel_weights=weights.tolist(), uniform=uniform, teacher=result, trace=trace,
                       accepted=sum(trial["accepted"] is not None for trial in trace),
                       sr_sha256=sr_sha, input_sha256=input_sha))
    return ident, len(indices)


def collect_labels(rows, workers, generation):
    while not (GENERATION / "protocol.json").exists():
        if generation.done():
            generation.result()
        time.sleep(POLL)
    freeze_teacher()
    input_dir = RUN / "inputs"
    if not input_dir.is_symlink():
        input_dir.symlink_to(teacher.OUT / "inputs", target_is_directory=True)
    if input_dir.resolve() != (teacher.OUT / "inputs").resolve():
        raise ValueError("Expected the frozen CNN(II) feature and mean cache")
    fingerprints = teacher.read(teacher.PRIOR / "training_protocol.json")["labels_sha256"]
    pending = {row["id"]: row for row in rows}
    total = len(rows) * len(teacher.RATES)
    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=teacher.init_worker, initargs=(2,)) as pool:
        jobs = set()
        while pending or jobs:
            if generation.done():
                generation.result()
            for ident, row in list(pending.items()):
                if len(jobs) >= 2 * workers:
                    break
                path = raw_path(row)
                if not path.is_file():
                    if generation.done():
                        raise FileNotFoundError(path)
                    continue
                sr_sha, input_sha = sha(path), sha(training.cache_path(RUN, ident))
                missing = []
                for ri, rate in enumerate(teacher.RATES):
                    label = teacher.label_path(RUN, ident, rate)
                    if label.is_file():
                        saved = teacher.read(label)
                        if (saved["sr_sha256"], saved["input_sha256"]) != (sr_sha, input_sha):
                            raise ValueError(f"{ident}: training label input changed")
                        done += 1
                    else:
                        missing.append(ri)
                if missing:
                    jobs.add(pool.submit(label_source, row, missing, fingerprints[ident], sr_sha, input_sha))
                del pending[ident]
            save_json(RUN / "teacher_status.json", dict(time=now(), stage="running", complete=done, total=total))
            if jobs:
                finished, jobs = wait(jobs, timeout=POLL, return_when=FIRST_COMPLETED)
                for job in finished:
                    ident, count = job.result()
                    done += count
                    print(f"{now()} Teacher labels {done}/{total}, latest {ident}", flush=True)
            elif pending:
                time.sleep(POLL)
    save_json(RUN / "teacher_status.json", dict(time=now(), stage="complete", complete=done, total=total))


def init_evaluation(checkpoint):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    benchmark.jpeg.METRIC = benchmark.jpeg.CachedLPIPS()
    benchmark.CONTROLLER = benchmark.FrozenController()
    benchmark.MODEL = training.load_model(checkpoint)


def evaluate_source(row):
    ident = row["id"]
    old = teacher.read(ARCHIVE / "sources" / f"{ident}.json")
    prior = teacher.previous(ident)
    for kind in ("lr", "hr"):
        if sha(ROOT / row[kind]) != prior["asset_sha256"][kind]:
            raise ValueError(f"{ident}: {kind} changed")
    sr = ORIGINAL / "generation/raw" / raw_path(row).name
    if sha(sr) != old["sr_sha256"]:
        raise ValueError(f"{ident}: SR differs from the archived backbone evaluation")
    new = benchmark.evaluate_source(row, sr, benchmark.INPUT_MULTIPLE[BACKBONE])
    pairs = []
    for before, after in zip(old["records"], new, strict=True):
        rate = before["target_bpp"]
        if (before["source_id"], rate, before["proxy_q"]) != (ident, after["target_bpp"], after["proxy_q"]):
            raise ValueError(f"{ident}: baseline identity, bitrate or JPEG proxy changed")
        for key in ("lpips_sr", "lpips_jpeg_wo_cnn", "alpha_mean"):
            if abs(before[key] - after[key]) > 2e-6:
                raise ValueError(f"{ident}: archived {key} could not be replayed")
        ref, score = before["lpips_jpeg_w_cnn"], after["lpips_jpeg_w_cnn"]
        strict = (max(abs(r["w_cnn_bpp"] - rate) for r in (before, after)) <= 0.02 * rate
                  and abs(before["w_cnn_bpp"] - after["w_cnn_bpp"]) <= 0.02 * rate)
        pairs.append(dict(source_id=ident, target_bpp=rate, direct_jpeg_lpips=before["lpips_jpeg_wo_cnn"],
                          cnn_ii_lpips=ref, cnn_freqortho_sr_lpips=score, gain=ref - score,
                          cnn_ii_nearest_bpp=before["w_cnn_bpp"], cnn_freqortho_sr_nearest_bpp=after["w_cnn_bpp"],
                          cnn_ii_nearest_lpips=before["w_cnn_lpips"],
                          cnn_freqortho_sr_nearest_lpips=after["w_cnn_lpips"], strict_pair=strict))
    return pairs


def summarize(records):
    summary = []
    for ri, rate in enumerate(benchmark.TARGETS):
        group = [r for r in records if r["target_bpp"] == rate]
        gains = np.array([r["gain"] for r in group])
        draws = np.random.default_rng(teacher.SEED + ri).integers(len(group), size=(10000, len(group)))
        low, high = paired_ci(gains, draws)
        strict = [r["cnn_ii_nearest_lpips"] - r["cnn_freqortho_sr_nearest_lpips"]
                  for r in group if r["strict_pair"]]
        summary.append(dict(target_bpp=rate, n=len(group), **{
            key: float(np.mean([r[key] for r in group]))
            for key in ("direct_jpeg_lpips", "cnn_ii_lpips", "cnn_freqortho_sr_lpips", "gain")
        }, ci95_low=low, ci95_high=high, wins=int((gains > 0).sum()), strict_n=len(strict),
                            strict_gain=float(np.mean(strict)) if strict else None))
    return summary


def evaluate(rows, workers):
    baseline = teacher.read(ARCHIVE / "protocol.json")
    ids = [r["id"] for r in rows]
    if ids != baseline["source_ids"] or benchmark.TARGETS != baseline["targets_bpp"]:
        raise ValueError("Development images or rates differ from the original comparison")
    backend = [teacher.Image.__version__, teacher.features.version("jpg")]
    if backend != baseline["jpeg_backend"] or any(
        sha(ROOT / path) != digest for path, digest in baseline["checkpoints_and_manifest"].items()
    ):
        raise ValueError("Baseline checkpoints, JPEG backend, or manifest differ")
    protocol = dict(**baseline, archived_protocol_sha256=sha(ARCHIVE / "protocol.json"),
                    comparison_script_sha256=sha(Path(__file__)),
                    specialized_checkpoint_sha256=sha(CHECKPOINT), specialized_epoch=EPOCH)
    protocol_path = RUN / "comparison_protocol.json"
    if protocol_path.exists() and teacher.read(protocol_path) != protocol:
        raise ValueError("Comparison protocol changed")
    save_json(protocol_path, protocol)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_evaluation, initargs=(CHECKPOINT,)) as pool:
        tasks, records = {}, {}
        for row in rows:
            ident = row["id"]
            path = RUN / "evaluation" / f"{ident}.json"
            if path.is_file():
                records[ident] = teacher.read(path)
            else:
                tasks[pool.submit(evaluate_source, row)] = (ident, path)
        for task in as_completed(tasks):
            ident, path = tasks[task]
            records[ident] = task.result()
            save_json(path, records[ident])
            print(f"{now()} Evaluation {len(records)}/{len(ids)}, latest {ident}", flush=True)
    paired = [entry for ident in ids for entry in records[ident]]
    summary = summarize(paired)
    write_csv(RUN / "per_source.csv", paired)
    write_csv(RUN / "summary.csv", summary)
    report = [
        "# FreqOrtho-SR 专属 CNN 的 LPIPS 对照", "",
        "以同一冻结 FreqOrtho-SR 生成 720 张训练图，使用四档真实 JPEG 教师标签训练 CNN-FreqOrtho-SR。"
        "沿用 CNN(II) 的 CNN(I) 初始化、LR 输入、量化特征和平均 α 约束。预先固定第 12 轮权重。", "",
        "在原 80 张开发图上，以同一 SR 输出及 HR 参考做配对。LPIPS 是 CPU FP32 整图 RGB AlexNet v0.1。"
        "真实 JPEG 4:4:4 逐图扫 QF 1–100，按字节 bpp 插值到八档目标。"
        "收益为原 CNN(II) 的 LPIPS 减去专属 CNN 的 LPIPS，正值表示改善。"
        "95% 区间以图为单位配对 bootstrap 10,000 次。", "",
        "| bpp | 直接 JPEG | + CNN(II) | + CNN-FreqOrtho-SR | 收益 | 95% 区间 | 改善图数 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        report.append(f"| {r['target_bpp']:.4f} | {r['direct_jpeg_lpips']:.6f} | {r['cnn_ii_lpips']:.6f} | "
                      f"{r['cnn_freqortho_sr_lpips']:.6f} | {r['gain']:+.6f} | "
                      f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | {r['wins']}/{r['n']} |")
    avg = {key: np.mean([r[key] for r in summary]) for key in ("cnn_ii_lpips", "cnn_freqortho_sr_lpips", "gain")}
    report += ["", f"八档等权平均为 {avg['cnn_ii_lpips']:.6f} 对 {avg['cnn_freqortho_sr_lpips']:.6f}，"
               f"收益 {avg['gain']:+.6f}。开发图曾用于原 CNN(II) 的选模。", "",
               "另见 [权重](CNN-FreqOrtho-SR.pt)、[逐图结果](per_source.csv) 和 [分档汇总](summary.csv)。", ""]
    (RUN / "report.md").write_text("\n".join(report))


def pipeline(workers):
    train, dev = ([row for row in manifest() if row["split"] == split] for split in ("train", "dev"))
    status = RUN / "pipeline_status.json"
    try:
        save_json(status, dict(time=now(), stage="training_sr_and_teacher", train_images=len(train), dev_images=len(dev)))
        stop = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            generation = pool.submit(on_gpu, "generation", ["scripts/generate_freqortho_training.py"], stop)
            try:
                collect_labels(train, workers, generation)
                generation.result()
            finally:
                stop.set()
        save_json(status, dict(time=now(), stage="training_cnn"))
        if not (RUN / "train_status.json").exists() or teacher.read(RUN / "train_status.json")["stage"] != "complete":
            on_gpu("train", ["scripts/run_freqortho_specialization.py", "--train"])
        checkpoint = RUN / "snapshots" / f"epoch_{EPOCH:03d}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["epoch"] != EPOCH or state["protocol_sha256"] != sha(RUN / "train_protocol.json"):
            raise ValueError("Unexpected specialized CNN checkpoint")
        if not CHECKPOINT.exists():
            training.save_checkpoint(CHECKPOINT, state)
        elif any(not torch.equal(value, state["model"][key]) for key, value in
                 torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"].items()):
            raise ValueError("Exported CNN differs from its training snapshot")
        save_json(status, dict(time=now(), stage="evaluation"))
        evaluate(dev, workers)
        save_json(status, dict(time=now(), stage="complete", report=str(RUN / "report.md")))
    except BaseException as exc:
        save_json(status, dict(time=now(), stage="failed", error=repr(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--train", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.train:
        torch.set_num_threads(4)
        try:
            training.train(RUN, "cuda", False)
        except torch.cuda.OutOfMemoryError as exc:
            print(exc, file=sys.stderr)
            sys.exit(75)
    else:
        RUN.mkdir(parents=True, exist_ok=True)
        lock = lock_file(RUN / "pipeline.lock")
        if lock is None:
            parser.exit(1, "The specialization pipeline is already running.\n")
        with lock:
            pipeline(args.workers)
