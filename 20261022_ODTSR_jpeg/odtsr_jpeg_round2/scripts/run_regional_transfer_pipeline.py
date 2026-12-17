"""Resume real-JPEG teacher search, queue the CNN training, and score on dev."""

import argparse
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from collect_regional_transfer_teacher import OUT, read
from common import ROOT, now, save_json

TEACHER = "scripts/collect_regional_transfer_teacher.py"
TRAINER = "scripts/train_regional_transfer_cnn.py"
POLL = 30
MIN_FREE_MIB = 9 * 1024
MAX_UTIL = 15
COOLDOWN = 300


def status(stage, **details):
    save_json(OUT / "pipeline_status.json", dict(time=now(), stage=stage, **details))


def stage_done(path):
    return path.is_file() and read(path).get("stage") == "complete"


def launch(script, *args, gpu=""):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", "-u", script, *args], cwd=ROOT, env=env).returncode


def run_stage(script, *args):
    result = launch(script, *args)
    if result:
        raise RuntimeError(f"{script} {' '.join(args)} ended with exit code {result}")


def wait_for_pilot():
    marker = OUT / "pilot_status.json"
    while not stage_done(marker):
        with (OUT / "teacher.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                status("teacher_pilot", progress=str(marker))
            else:
                return False
        time.sleep(POLL)
    return True


def router_gpu():
    path = ROOT / "runs/step2_router_v1/status.json"
    if not path.is_file():
        return None
    task = read(path)
    pid, gpu = task.get("pid"), task.get("gpu")
    if pid is None or gpu is None:
        return None
    try:
        command = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None
    return str(gpu) if b"run_step2_router.py" in command else None


def candidates(cooldown):
    command = ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
               "--format=csv,noheader,nounits"]
    snapshot = subprocess.run(command, check=True, capture_output=True, text=True, timeout=20)
    reserved = router_gpu()
    result = []
    for index, uuid, used, free, util in csv.reader(snapshot.stdout.splitlines(), skipinitialspace=True):
        if index == reserved or time.monotonic() < cooldown.get(uuid, 0):
            continue
        if int(free) >= MIN_FREE_MIB and int(util) <= MAX_UTIL:
            result.append((int(used), int(util), index, uuid))
    return sorted(result)


def queue_train():
    cooldown, observed = {}, set()
    while True:
        try:
            choices = candidates(cooldown)
        except (subprocess.SubprocessError, FileNotFoundError, ValueError) as exc:
            status("waiting_gpu", min_free_mib=MIN_FREE_MIB, max_gpu_util=MAX_UTIL, query_error=str(exc))
            time.sleep(POLL)
            continue
        eligible = {item[3] for item in choices}
        ready = [item for item in choices if item[3] in observed]
        if not ready:
            status("waiting_gpu", min_free_mib=MIN_FREE_MIB, max_gpu_util=MAX_UTIL,
                   available_last_poll=sorted(eligible))
        for _, _, index, uuid in ready:
            status("training", gpu_index=index, gpu_uuid=uuid)
            print(f"{now()} Starting CNN training on GPU {index}", flush=True)
            result = launch(TRAINER, "train", gpu=uuid)
            if result == 0:
                return
            if result != 75:
                raise RuntimeError(f"CNN training ended with exit code {result} on GPU {index}")
            cooldown[uuid] = time.monotonic() + COOLDOWN
            status("waiting_gpu", retry_after_oom=index, cooldown_seconds=COOLDOWN)
            print(f"{now()} GPU {index} reported OOM; requeueing from latest complete epoch", flush=True)
        observed = eligible
        time.sleep(POLL)


def pipeline(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if not wait_for_pilot():
                status("teacher_pilot", progress=str(OUT / "pilot_status.json"))
                run_stage(TEACHER, "pilot", "--workers", str(workers))
            if not stage_done(OUT / "full_status.json"):
                status("teacher_full", progress=str(OUT / "full_status.json"))
                run_stage(TEACHER, "full", "--workers", str(workers))
            if not stage_done(OUT / "train_status.json"):
                status("prepare_lr")
                run_stage(TRAINER, "prepare", "--workers", str(min(workers, 12)))
                queue_train()
            if not stage_done(OUT / "validation_status.json"):
                status("validation", progress=str(OUT / "validation_status.json"))
                run_stage(TRAINER, "validate", "--workers", str(workers))
            status("complete", report=str(OUT / "report.md"))
        except BaseException as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    pipeline(args.workers)
