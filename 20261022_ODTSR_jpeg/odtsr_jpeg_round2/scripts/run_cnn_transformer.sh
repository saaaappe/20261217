#!/usr/bin/env bash
set -euo pipefail
cd /mnt/hdd0/xjy/odtsr_jpeg_round2
task_python=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python
export CUDA_VISIBLE_DEVICES=GPU-72baac86-34d3-96b7-0611-88786de9af0b
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
exec "$task_python" -u scripts/cnn_transformer.py pipeline >> runs/cnn_transformer_v1/run.log 2>&1
