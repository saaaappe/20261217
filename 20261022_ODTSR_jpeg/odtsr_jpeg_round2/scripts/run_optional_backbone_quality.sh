#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$PWD/runs/backbone_quality"
python=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python
model="${1:?Specify freqortho_sr, codsr or fidesr.}"
deps="$root/deps_pisa"
case "$model" in
    freqortho_sr|fidesr) ;;
    codsr) deps="$root/deps_codsr:$deps:$root/deps_resshift:$root/vosr2/deps_fairscale" ;;
    *) exit 2 ;;
esac

run_dir="$root/$model"
mkdir -p "$run_dir" "$root/gpu_queue"
exec 9>>"$run_dir/pipeline.lock"
flock -n 9
printf '%s\n' "$$" > "$run_dir/pipeline.pid"
export TZ=Asia/Shanghai HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
declare -A retry_after=()

status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*"
}

wait_and_generate() {
    local snapshot index uuid free util offset result
    local generation_log="$run_dir/generation.log"
    touch "$generation_log"
    status "$model waiting for an idle GPU with at least 18432 MiB free."
    while true; do
        if ! snapshot=$(timeout 15 nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu \
                                               --format=csv,noheader,nounits); then
            sleep 30
            continue
        fi
        while read -r index uuid free util; do
            if [[ -z "$uuid" ]] || (( free < 18432 || util > 10 || SECONDS < ${retry_after[$uuid]:-0} )); then
                continue
            fi
            exec 8>>"$root/gpu_queue/$uuid.lock"
            if ! flock -n 8; then
                exec 8>&-
                continue
            fi
            if ! free=$(timeout 10 nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits) ||
               (( free < 18432 )); then
                exec 8>&-
                continue
            fi
            offset=$(stat -c %s "$generation_log")
            status "$model running SR generation on GPU $index ($free MiB free)."
            result=0
            CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$deps" OMP_NUM_THREADS=2 "$python" -u \
                scripts/generate_quality_backbone.py "$model" >>"$generation_log" 2>&1 || result=$?
            exec 8>&-
            if (( result == 0 )); then
                return 0
            fi
            if tail -c "+$((offset + 1))" "$generation_log" | rg -i 'out of memory|no CUDA GPUs are available' >/dev/null; then
                retry_after["$uuid"]=$((SECONDS + 120))
                status "$model requeued after a CUDA resource error. Completed PNGs are kept."
                continue
            fi
            status "$model generation failed. See $generation_log."
            return "$result"
        done < <(tr -d ',' <<<"$snapshot")
        sleep 30
    done
}

if [[ ! -s "$run_dir/evaluation/summary.csv" ]]; then
    if [[ ! -f "$run_dir/generation_complete" ]]; then
        wait_and_generate
        touch "$run_dir/generation_complete"
    fi
    status "$model SR generation verified. Starting matched-bpp JPEG evaluation."
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "$python" -u \
        scripts/evaluate_backbone_quality.py "$model" --workers 12 >>"$run_dir/evaluation.log" 2>&1
fi
status "$model finished. Results in $run_dir/evaluation/summary.csv."
