#!/usr/bin/env bash
set -euo pipefail
cd /mnt/hdd0/xjy/odtsr_jpeg_round2
task_python=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONUNBUFFERED=1
trap 'printf "BACKGROUND_FAILED exit=%s time=%s\n" "$?" "$(date -Is)" >> runs/quant_input_ablation_v1/run.log' ERR
"$task_python" -u scripts/quant_input_ablation.py pipeline >> runs/quant_input_ablation_v1/run.log 2>&1
"$task_python" -u scripts/report_quant_input_ablation.py > runs/quant_input_ablation_v1/report.log 2>&1
