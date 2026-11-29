#!/usr/bin/env bash
set -euo pipefail
repo="$1"
run="$2"
cd "$repo"
exec >> "$run/worker.log" 2>&1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export FACE_AGE_REPO="$repo" FACE_AGE_EXPERIMENT_ALLOCATION=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -m venv --system-site-packages /tmp/face-age-e4e-feature-guard
py=/tmp/face-age-e4e-feature-guard/bin/python
"$py" -m pip install --no-index --no-deps "$repo"/deployment/wheels/{numpy-1.26.4-*,opencv_python_headless-4.11.0.86-*,timm-1.0.22-*,safetensors-0.6.2-*,huggingface_hub-0.36.0-*}.whl
"$py" "$run/source/e4e_feature_guard_study.py" worker "$run"
