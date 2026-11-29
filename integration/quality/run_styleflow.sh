#!/usr/bin/env bash
set -euo pipefail
repo="$1"
run="$2"
cd "$repo"
exec >> "$run/worker.log" 2>&1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export FACE_AGE_REPO="$repo" FACE_AGE_EXPERIMENT_ALLOCATION=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -m venv --system-site-packages /tmp/face-age-styleflow
py=/tmp/face-age-styleflow/bin/python
"$py" -m pip install --no-index --no-deps "$repo"/deployment/wheels/torchdiffeq-0.2.5-*.whl "$repo"/deployment/wheels/scipy-1.15.3-*.whl
"$py" "$run/source/styleflow_pilot.py" worker "$run"
