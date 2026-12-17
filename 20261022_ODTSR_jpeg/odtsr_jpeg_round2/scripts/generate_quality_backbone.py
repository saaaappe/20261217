"""Generate x4 SR images for the frozen Round 2 development split."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs/backbone_quality"
REPOS = {"resshift": "ResShift", "pisa_sr": "PiSA-SR", "tsd_sr": "TSD-SR", "vosr2": "VOSR",
         "freqortho_sr": "FreqOrtho-SR", "codsr": "CODSR", "fidesr": "FiDeSR"}
INPUT_MULTIPLE = {"resshift": 1, "pisa_sr": 2, "tsd_sr": 4, "vosr2": 2,
                  "freqortho_sr": 2, "codsr": 2, "fidesr": 2}
NEW_BACKBONES = ("freqortho_sr", "codsr", "fidesr")
SD21 = ROOT / "backbone_optionals/PiSA-SR/preset/models/stable-diffusion-2-1-base"
SEED = 42


def prepare_inputs(rows, folder, multiple):
    folder.mkdir(exist_ok=True)
    if {path.name for path in folder.glob("*.png")} - {Path(row["lr"]).name for row in rows}:
        raise ValueError(f"Unexpected staged inputs in {folder}")
    for row in rows:
        path = ROOT / row["lr"]
        dest = folder / path.name
        if dest.exists():
            continue
        with Image.open(path) as image:
            pad_w, pad_h = (-image.width) % multiple, (-image.height) % multiple
            if pad_w or pad_h:
                pixels = np.pad(np.asarray(image.convert("RGB")), ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
                temp = dest.with_suffix(".tmp")
                Image.fromarray(pixels).save(temp, format="PNG")
                temp.replace(dest)
            else:
                dest.symlink_to(path)


def inference_args(backbone, input_dir, output_dir):
    io = ["-i", str(input_dir), "-o", str(output_dir)]
    if backbone == "resshift":
        return ["inference_resshift.py", *io, "--task", "bicsr", "--scale", "4",
                "--seed", str(SEED), "--chop_size", "64"]
    if backbone == "pisa_sr":
        return ["test_pisasr.py", *io, "--default", "--upscale", "4", "--align_method", "adain"]
    if backbone == "vosr2":
        return ["inference_vosr_onestep.py", *io, "-c", "preset/ckpts/VOSR2", "-u", "4",
                "--infer_steps", "1", "--align_method", "wavelet", "--seed", str(SEED),
                "--tile_size", "512", "--tile_overlap", "64",
                "--vae_tile_size", "768", "--vae_tile_overlap", "128", "--resume_per_image"]
    if backbone in NEW_BACKBONES:
        shared = [*io, "--upscale", "4", "--align_method", "adain", "--resume_existing"]
        if backbone == "codsr":
            return ["test_codsr.py", *shared, "--pretrained_model_name_or_path", str(SD21),
                    "--codsr_path", "preset/models/codsr.pkl",
                    "--ram_path", "preset/models/ram_swin_large_14m.pth",
                    "--ram_ft_path", "preset/models/DAPE.pth"]
        shared += ["--pretrained_model_path", str(SD21)]
        if backbone == "freqortho_sr":
            return ["test_pisasr.py", *shared, "--pretrained_path", "preset/models/freqortho_sr.pkl",
                    "--default"]
        return ["test_fidesr.py", *shared, "--pretrained_path", "preset/models/fidesr.pkl",
                "--hf_scale", "0.2", "--lf_scale", "0.2"]
    return ["test/test_tsdsr.py", *io, "--pretrained_model_name_or_path", "checkpoint/sd3-medium",
            "--lora_dir", "checkpoint/tsdsr-mse", "--embedding_dir", "dataset/default",
            "--upscale", "4", "--align_method", "adain", "--is_use_tile", "True",
            "--vae_encoder_tiled_size", "512"]


def generate(backbone, rows, folder, dest, resume):
    inputs = folder / "inputs"
    raw = folder / "raw"
    dest.mkdir(parents=True, exist_ok=True)
    multiple = INPUT_MULTIPLE[backbone]
    prepare_inputs(rows, inputs, multiple)
    os.chdir(ROOT / "backbone_optionals" / REPOS[backbone])
    sys.path.insert(0, str(Path.cwd()))
    command = inference_args(backbone, inputs, raw)
    protocol = dict(command=command, seed=SEED, torch=torch.__version__, pillow=Image.__version__,
                    sources=[row["id"] for row in rows], lr_alignment=multiple)
    if backbone in NEW_BACKBONES:
        protocol["image_seed"] = "42 plus sorted input index, including cached images"
    spec = folder / "generation.json"
    if spec.exists() and json.loads(spec.read_text()) != protocol:
        raise ValueError(f"Generation protocol changed in {folder}")
    if not spec.exists() and resume:
        raise ValueError(f"No generation protocol to resume in {folder}")
    if not resume and (backbone not in (*NEW_BACKBONES, "vosr2") or not spec.exists()):
        spec.write_text(json.dumps(protocol, indent=2) + "\n")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    sys.argv = [*command, "--resume_existing"] if resume else command
    runpy.run_path(command[0], run_name="__main__")

    for row in rows:
        name = Path(row["lr"]).name
        width, height = row["width"], row["height"]
        padded = (width + 4 * (-(width // 4) % multiple), height + 4 * (-(height // 4) % multiple))
        with Image.open(raw / name) as sr:
            if sr.size != padded:
                raise ValueError(f"{name}: unexpected SR dimensions {sr.size}, wanted {padded}")
            image = sr.convert("RGB").crop((0, 0, width, height))
        path = dest / name
        temp = path.with_suffix(".tmp")
        image.save(temp, format="PNG")
        temp.replace(path)
    print(f"{backbone}: verified {len(rows)} aligned SR images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=REPOS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    rows = [row for row in json.loads((ROOT / "configs/manifest.json").read_text()) if row["split"] == "dev"]
    if args.limit is not None and not 1 <= args.limit <= len(rows):
        parser.error("Expected a source limit from 1 to 80")
    if args.resume and args.backbone != "pisa_sr":
        parser.error("Resume is implemented for PiSA-SR")
    backbone_folder = RESULTS / args.backbone
    folder = backbone_folder / (f"generation_smoke_{args.limit}" if args.limit is not None else "generation")
    dest = folder / "sr" if args.limit is not None else backbone_folder / "sr"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(args.backbone, rows[:args.limit], folder, dest, args.resume)


if __name__ == "__main__":
    main()
