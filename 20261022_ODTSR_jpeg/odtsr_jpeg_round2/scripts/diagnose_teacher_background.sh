#!/usr/bin/env bash
set -euo pipefail
cd /mnt/hdd0/xjy/odtsr_jpeg_round2
task_python=/mnt/hdd0/xjy/conda_envs/odtsr_jpeg_round1/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONUNBUFFERED=1
"$task_python" -u scripts/diagnose_teacher.py --workers 4 >> runs/teacher_diagnostic_v1/run.log 2>&1
"$task_python" -u scripts/report_teacher_diagnostic.py > runs/teacher_diagnostic_v1/report.log 2>&1
"$task_python" - <<'PY'
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path('/mnt/hdd0/xjy/odtsr_jpeg_round2')
stamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
path=root/'runs/teacher_diagnostic_v1/background_complete.json'
path.write_text(json.dumps(dict(time=stamp,status='complete',report='reports/Step1_教师标签诊断报告.md'),ensure_ascii=False,indent=2)+'\n')
PY
