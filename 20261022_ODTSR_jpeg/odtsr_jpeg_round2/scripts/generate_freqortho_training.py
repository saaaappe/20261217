"""Cache FreqOrtho-SR outputs for the original CNN(II) training split."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

from PIL import Image
import torch

from common import ROOT, manifest, save_json, sha
from generate_quality_backbone import INPUT_MULTIPLE, SD21, inference_args, prepare_inputs
from collect_regional_transfer_teacher import read


BACKBONE = "freqortho_sr"
REPO = ROOT / "backbone_optionals/FreqOrtho-SR"
RESULTS = ROOT / "runs/backbone_quality"
RUN = RESULTS / "cnn_freqortho_sr"
GENERATION = RUN / "generation"
SHARED_SD21 = Path("/mnt/hdd0/xjy/odtsr_jpeg_round2") / SD21.relative_to(ROOT)


def raw_path(row):
    return GENERATION / "raw" / Path(row["lr"]).name


def padded_size(row):
    multiple = INPUT_MULTIPLE[BACKBONE]
    return tuple(size + 4 * (-(size // 4) % multiple) for size in (row["width"], row["height"]))


def generate(sd21):
    rows = [row for row in manifest() if row["split"] == "train"]
    inputs, raw = GENERATION / "inputs", GENERATION / "raw"
    command = inference_args(BACKBONE, inputs, raw)
    command[command.index("--pretrained_model_path") + 1] = str(sd21)
    checkpoint = REPO / command[command.index("--pretrained_path") + 1]
    script = REPO / command[0]
    weights = [sd21 / name for name in (
        "text_encoder/model.safetensors", "unet/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    )]
    protocol = dict(command=command, source_ids=[r["id"] for r in rows], seed=42,
                    image_seed="42 plus sorted training input index, including cached images",
                    lr_alignment=INPUT_MULTIPLE[BACKBONE], torch=torch.__version__, pillow=Image.__version__,
                    checkpoint_sha256=sha(checkpoint), inference_script_sha256=sha(script),
                    manifest_sha256=sha(ROOT / "configs/manifest.json"),
                    sd21_weight_sha256={str(path.relative_to(sd21)): sha(path) for path in weights})
    path = GENERATION / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Training SR generation protocol changed")
    save_json(path, protocol)
    prepare_inputs(rows, inputs, INPUT_MULTIPLE[BACKBONE])
    subprocess.run([sys.executable, "-B", "-u", *command], cwd=REPO, check=True)
    for row in rows:
        with Image.open(raw_path(row)) as image:
            if image.size != padded_size(row):
                raise ValueError(f"Unexpected SR dimensions for {row['id']}: {image.size}")
            image.verify()
    save_json(GENERATION / "complete.json", dict(images=len(rows), protocol_sha256=sha(path)))
    print(f"Verified {len(rows)} training outputs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_sd21 = SD21 if (SD21 / "unet/diffusion_pytorch_model.safetensors").is_file() else SHARED_SD21
    parser.add_argument("--sd21", type=Path, default=default_sd21)
    args = parser.parse_args()
    GENERATION.mkdir(parents=True, exist_ok=True)
    with (GENERATION / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(args.sd21.resolve())
