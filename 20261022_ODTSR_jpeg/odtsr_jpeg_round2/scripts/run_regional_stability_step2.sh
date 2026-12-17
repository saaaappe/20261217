#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
run_dir='runs/区域控制器稳定性-第二步'
mkdir -p -- "$run_dir"
exec 9>>"$run_dir/pipeline.lock"
flock -n 9
exec >>"$run_dir/run.log" 2>&1

export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
python='/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python'
collector='scripts/collect_regional_stability_step2.py'
trainer='scripts/train_regional_stability_step2.py'

"$python" -u "$collector" --workers "${1:-24}" --threads 4
"$python" -u "$trainer" train
