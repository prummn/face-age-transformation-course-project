"""Verify staged CUDA runtime imports and hashes without loading model tensors.

Run only after restore_current_demo.py --profile live --verify-only succeeds.
This does not certify GPU inference or publish a model-ready health status.
"""
import json
import os
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[3]
STAGE = Path('/root/sj-tmp/face-age-bootstrap')
os.environ.update(
    OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
    FACE_AGE_SKIP_INIT='1', FACE_AGE_ENGINE='e4e_target_age',
    FACE_AGE_BASE=str(ROOT / 'deployment/model-files/face-age'),
    HF_HUB_OFFLINE='1',
)
sys.path.insert(0, str(ROOT / 'integration'))

from e4e_live import RUNTIME, verify_assets
from e4e_target_live import verify_target_assets

checks = verify_assets()
checks.update(verify_target_assets())
print('Canonical runtime/target assets verified:', len(checks), flush=True)

import torch
import torchvision
import cv2
import numpy
import fastapi
import timm
import backend

# Resolve the real generator/encoder modules and adapted operators, without
# instantiating InferenceOnly or loading its multi-gigabyte checkpoints.
sys.path.insert(0, str(RUNTIME))
sys.path.insert(0, str(ROOT / 'deployment/model-files/face-age/src'))
import inference_only
import stylespace
import faceattr

report = dict(
    passed=True, python=sys.version, torch=torch.__version__,
    torchvision=torchvision.__version__, cuda_build=torch.version.cuda,
    cuda_available=torch.cuda.is_available(), gpu_count=torch.cuda.device_count(),
    backend_imported=True, backend_ready=backend.health()['ready'],
    runtime_modules_imported=['inference_only', 'stylespace', 'faceattr'],
    initialization_skipped=True, weights_and_runtime_hashes=len(checks),
    torch_threads=torch.get_num_threads(),
    peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    actual_model_inference_performed=False,
    reason='No-GPU staging instance; full model load requires an assigned card and more RAM',
)
assert report['cuda_build'] == '12.4', report
assert report['gpu_count'] == 0, report
assert not report['backend_ready'], report
STAGE.joinpath('verification.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)
