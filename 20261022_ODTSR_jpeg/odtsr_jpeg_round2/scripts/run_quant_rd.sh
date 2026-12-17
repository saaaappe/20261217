#!/usr/bin/env bash
set -euo pipefail
cd /mnt/hdd0/xjy/odtsr_jpeg_round2
task_python=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
"$task_python" -u scripts/evaluate_quant_rd.py >> runs/quant_rd_v1/run.log 2>&1
"$task_python" -u scripts/report_quant_rd.py > runs/quant_rd_v1/report.log 2>&1
