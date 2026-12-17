#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
run_dir="$PWD/runs/backbone_quality"
log="$run_dir/pisa_generate.log"
min_free_mib=22528
poll_seconds=30
retry_seconds=120
declare -A retry_after=()

exec 9>>"$run_dir/pisa_queue.lock"
flock -n 9
printf '%s\n' "$$" >"$run_dir/pisa_queue.pid"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$run_dir/deps_pisa"
export TZ=Asia/Shanghai
printf '%s waiting for an idle GPU with %s MiB free\n' "$(date --iso-8601=seconds)" "$min_free_mib"

while true; do
    if ! snapshot=$(timeout 15 nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu --format=csv,noheader,nounits); then
        sleep "$poll_seconds"
        continue
    fi
    while read -r index uuid free util; do
        if (( free < min_free_mib || util > 15 || SECONDS < ${retry_after[$uuid]:-0} )); then
            continue
        fi
        offset=$(stat -c %s "$log")
        printf '%s starting PiSA-SR on GPU %s with %s MiB free\n' "$(date --iso-8601=seconds)" "$index" "$free"
        if CUDA_VISIBLE_DEVICES="$uuid" /mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python -u \
            scripts/generate_quality_backbone.py pisa_sr --resume >>"$log" 2>&1; then
            printf '%s PiSA-SR generation complete\n' "$(date --iso-8601=seconds)"
            exit 0
        fi
        if tail -c "+$((offset + 1))" "$log" | rg -i 'out of memory|no CUDA GPUs are available' >/dev/null; then
            retry_after["$uuid"]=$((SECONDS + retry_seconds))
            printf '%s GPU %s unavailable during generation, returning to queue\n' "$(date --iso-8601=seconds)" "$index"
            break
        fi
        printf '%s PiSA-SR generation failed, see %s\n' "$(date --iso-8601=seconds)" "$log" >&2
        exit 1
    done < <(tr -d ',' <<<"$snapshot")
    sleep "$poll_seconds"
done
