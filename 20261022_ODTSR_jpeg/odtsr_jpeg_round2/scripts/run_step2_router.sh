#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
study_python=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
out=runs/step2_router_v1
mkdir -p "$out"
exec 9>"$out/launch.lock"
flock -n 9 || { echo "Step2 router launcher already running"; exit 1; }
was_waiting=0
selected_uuid=""
# Keep resumed timing trials on the same physical device as the first trial.
if [[ -f "$out/timing_gpu.uuid" ]]; then
    read -r selected_uuid < "$out/timing_gpu.uuid"
fi
while true; do
    snapshot="$(nvidia-smi --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)"
    active="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)"
    choice="$(awk -F ', *' -v selected="$selected_uuid" '($2 == selected || selected == "") && $3 == 0 && $4 >= 23000 && $5 == 0 {print $1, $2}' <<< "$snapshot" |
        while read -r index uuid; do
            if ! awk -F ', *' -v id="$uuid" '$1 == id {found=1} END {exit !found}' <<< "$active"; then
                echo "$index $uuid"
            fi
        done)"
    if [[ -z "$choice" ]]; then
        if (( was_waiting == 0 )); then
            printf '%s Waiting for an idle RTX 4090\n' "$(date -Is)"
        fi
        was_waiting=1
        sleep 2
        continue
    fi
    was_waiting=0
    read -r STEP2_GPU_INDEX CUDA_VISIBLE_DEVICES <<< "$choice"
    selected_uuid="$CUDA_VISIBLE_DEVICES"
    printf '%s\n' "$selected_uuid" > "$out/timing_gpu.uuid"
    export STEP2_GPU_INDEX CUDA_VISIBLE_DEVICES
    printf '%s Starting Step2 router pilot on GPU %s (%s)\n' "$(date -Is)" "$STEP2_GPU_INDEX" "$CUDA_VISIBLE_DEVICES"
    result=0
    "$study_python" -B -u scripts/run_step2_router.py || result=$?
    if (( result != 75 )); then
        exit "$result"
    fi
    sleep 2
done
