#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
run_dir="$PWD/runs/backbone_quality/vosr2"
python=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python
min_free_mib=18432
poll_seconds=30
retry_seconds=120
declare -A retry_after=()

mkdir -p "$run_dir"
exec 9>>"$run_dir/pipeline.lock"
flock -n 9
printf '%s\n' "$$" >"$run_dir/pipeline.pid"
export TZ=Asia/Shanghai
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHDYNAMO_DISABLE=1

status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*"
}

generate() {
    local gpu="$1"
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 PYTHONPATH="$run_dir/deps:$run_dir/deps_fairscale" \
        "$python" -u scripts/generate_quality_backbone.py vosr2
}

wait_and_generate() {
    local snapshot index uuid free util offset
    local log="$run_dir/generation.log"
    touch "$log"
    status "Checking for an idle GPU with at least $min_free_mib MiB free."
    while true; do
        if ! snapshot=$(timeout 15 nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu \
                                               --format=csv,noheader,nounits); then
            sleep "$poll_seconds"
            continue
        fi
        while read -r index uuid free util; do
            if [[ -z "$uuid" ]] || (( free < min_free_mib || util > 15 || SECONDS < ${retry_after[$uuid]:-0} )); then
                continue
            fi
            offset=$(stat -c %s "$log")
            status "Starting VOSR 2.0 on GPU $index ($free MiB free)."
            if generate "$uuid" >>"$log" 2>&1; then
                return 0
            fi
            if tail -c "+$((offset + 1))" "$log" | rg -i 'out of memory|no CUDA GPUs are available' >/dev/null; then
                retry_after["$uuid"]=$((SECONDS + retry_seconds))
                status "GPU $index ran out of memory or became unavailable. Requeuing from saved images."
                break
            fi
            status "Generation failed. See $log."
            return 1
        done < <(tr -d ',' <<<"$snapshot")
        sleep "$poll_seconds"
    done
}

if [[ ! -s "$run_dir/evaluation/summary.csv" ]]; then
    wait_and_generate
    status "SR generation complete. Starting matched-bpp JPEG evaluation."
    if ! CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$python" -u \
        scripts/evaluate_backbone_quality.py vosr2 --workers 12 >>"$run_dir/evaluation.log" 2>&1; then
        status "JPEG evaluation failed. See $run_dir/evaluation.log."
        exit 1
    fi
fi
status "VOSR 2.0 evaluation complete. Results in $run_dir/evaluation/summary.csv."
