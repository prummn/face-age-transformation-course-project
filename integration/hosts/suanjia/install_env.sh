#!/usr/bin/env bash
set -euo pipefail
stage=/root/sj-tmp/face-age-bootstrap
env_python=/root/sj-tmp/face-age-env/bin/python
repo_dir=/root/sj-tmp/face-age-transformation-course-project
mkdir -p "$stage" /root/sj-tmp/face-age-cache/pip
exec >> "$stage/environment.log" 2>&1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CACHE_DIR=/root/sj-tmp/face-age-cache/pip
export TMPDIR=/root/sj-tmp/face-age-cache/tmp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'Preparing isolated PyTorch CUDA12.4 environment. No shared packages changed.\n'
"$env_python" -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://pypi.tuna.tsinghua.edu.cn/simple
for attempt in $(seq 1 120); do
    if test -f "$repo_dir/integration/e4e_demo_requirements.txt"; then break; fi
    sleep 2
done
test -f "$repo_dir/integration/e4e_demo_requirements.txt"
"$env_python" -m pip install --no-cache-dir -r "$repo_dir/integration/e4e_demo_requirements.txt" --index-url https://pypi.tuna.tsinghua.edu.cn/simple
"$env_python" -m pip check
"$env_python" -m pip freeze > "$stage/pip-freeze.txt"
"$env_python" - <<'PY'
import json,sys
from importlib.metadata import version
from pathlib import Path
packages=['torch','torchvision','numpy','Pillow','opencv-python-headless','timm','pyarrow','fastapi','uvicorn']
result={'python':sys.version,'packages':{name:version(name) for name in packages},'shared_environment_modified':False}
Path('/root/sj-tmp/face-age-bootstrap/environment-ready.json').write_text(json.dumps(result,indent=2)+'\n')
print('Environment dependency check passed; full-model verification awaits sufficient memory/GPU.')
PY
