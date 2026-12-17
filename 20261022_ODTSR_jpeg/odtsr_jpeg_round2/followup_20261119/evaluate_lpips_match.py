"""Measure fresh rate points for the original Step1 ODTSR+CNN checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
import sys
from pathlib import Path


ROOT = Path("/mnt/hdd0/xjy/odtsr_jpeg_round2")
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from PIL import Image, features
import torch

import diagnose_teacher as jpeg_lpips
from common import Controller, RUN, alpha_map, assets, blend, manifest, save_json, sha, tensor


BUDGETS = (0.90, 0.91, 0.915, 0.92, 0.925, 0.93, 0.94)
CHECKPOINT = RUN / "checkpoints/best.pt"
CHECKPOINT_SHA = "968d1ac7ac3d288c1e278f04c230b0163a4b76b83e73ba1471c248391fd2f1da"
MODEL = None


def load_model():
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    assert state["epoch"] == 10
    model = Controller().eval()
    model.load_state_dict(state["model"])
    return model.requires_grad_(False)


def init_worker():
    global MODEL
    jpeg_lpips.init_worker()
    MODEL = load_model()


@torch.inference_mode()
def predict_image(model, lr_tensor, base, sr, budget):
    _, alpha = model(lr_tensor, budget)
    grid = alpha[0].numpy()
    assert np.isfinite(grid).all() and 0 <= grid.min() <= grid.max() <= 1
    return blend(base, sr, alpha_map(grid, sr.width, sr.height))


def evaluate_source(row, source_dir):
    ident = row["id"]
    destination = source_dir / f"{ident}.json"
    if destination.exists():
        return json.loads(destination.read_text())

    lr, gt, base, sr = assets(row)
    jpeg_lpips.METRIC.set_gt(gt)
    reference = jpeg_lpips.METRIC.score(sr)
    lr_tensor = tensor(lr)[None]
    records = []
    for budget in BUDGETS:
        controlled = predict_image(MODEL, lr_tensor, base, sr, budget)
        curve = jpeg_lpips.Encodes(controlled)
        result = curve.result(budget)
        assert result is not None
        records.append(dict(id=ident, target=budget, reference_lpips=reference, **result))

    save_json(destination, records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert not torch.cuda.is_initialized()
    assert sha(CHECKPOINT) == CHECKPOINT_SHA
    assert Image.__version__ == "12.3.0" and features.version("jpg") == "6.2"
    rows = [row for row in manifest() if row["split"] == "dev"]
    original = json.loads((ROOT / "configs/step1_rd_v1.json").read_text())
    assert len(rows) == 80 and [row["id"] for row in rows] == original["source_ids"]
    source_dir = args.output / "sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "source_ids": original["source_ids"],
        "targets": list(BUDGETS),
        "checkpoint_sha256": CHECKPOINT_SHA,
        "script_sha256": sha(Path(__file__)),
        "pillow": Image.__version__,
        "libjpeg": features.version("jpg"),
    }
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_path = args.output / "protocol.json"
        if protocol_path.exists():
            assert json.loads(protocol_path.read_text()) == protocol
        else:
            save_json(protocol_path, protocol)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
        ) as pool:
            results = pool.map(evaluate_source, rows, [source_dir] * len(rows))
            records = []
            for count, group in enumerate(results, 1):
                records.extend(group)
                print(f"{count:02d}/80 {group[0]['id']}", flush=True)
        assert len(records) == len(rows) * len(BUDGETS)
        save_json(args.output / "metrics.json", records)


if __name__ == "__main__":
    main()
