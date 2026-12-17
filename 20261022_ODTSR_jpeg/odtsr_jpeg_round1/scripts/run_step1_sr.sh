#!/usr/bin/env bash
set -euo pipefail

WORK=/mnt/hdd0/xjy/odtsr_jpeg_round1
PYTHON=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python
REPO="$WORK/repos/ODTSR"

export CUDA_VISIBLE_DEVICES=1
export qwen_path="$WORK/models/Qwen-Image"
export PYTHONUNBUFFERED=1

cd "$REPO"
exec "$PYTHON" examples/qwen_image/test_sr.py \
  --input_path "$WORK/runs/main/lr" \
  --output_path "$WORK/runs/main/sr/png" \
  --trained_ckpt "$WORK/models/ODTSR/weight.pth" \
  --scale 4 \
  --cfg 1 \
  --align_method wavelet \
  --prompt '' \
  --device cuda \
  --vram_management \
  --vram_limit 0 \
  --skip_existing
