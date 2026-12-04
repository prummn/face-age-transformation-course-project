"""Low-memory staging check. No tensors or GPU allocation are created."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
repo=Path('/root/sj-tmp/face-age-transformation-course-project')
stage=Path('/root/sj-tmp/face-age-bootstrap')
p=argparse.ArgumentParser();p.add_argument('--require-gpu',action='store_true');a=p.parse_args()
checks={}
for name in ['torch','torchvision','numpy','Pillow','opencv-python-headless','timm','pyarrow','fastapi','uvicorn']:
 try:checks[name]=version(name)
 except PackageNotFoundError:checks[name]=None
limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
ram_bytes=None if limit=='max' else int(limit)
try:
 gpu=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
 gpus=[line.strip() for line in gpu.stdout.splitlines() if line.strip() and 'No devices' not in line] if gpu.returncode==0 else []
except (OSError,subprocess.TimeoutExpired):gpus=[]
weights=stage/'weights-ready.json'
source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
report=dict(source_commit=source,python=sys.version,packages=checks,cgroup_memory_bytes=ram_bytes,
            gpu_devices=gpus,weights_sha256_verified=weights.exists(),mode='gpu' if gpus else 'cpu-staging',
            paid_gpu_requested=False)
print(json.dumps(report,ensure_ascii=False,indent=2))
if not all(checks.values()) or not weights.exists():raise SystemExit('Dependencies or weight verification are not finished; inspect preparation logs.')
if a.require_gpu:
 if not gpus:raise SystemExit('No assigned GPU. Enable one card in the platform console first; this script does not rent a card.')
 if len(gpus)!=1:raise SystemExit('This launcher requires exactly one assigned GPU; it does not select among other tasks.')
 if ram_bytes and ram_bytes<8*1024**3:raise SystemExit('Insufficient instance RAM for model loading. Configure at least 8GiB, preferably 16GiB.')
 fields=[field.strip() for field in gpus[0].split(',')]
 if float(fields[-2])>1024 or float(fields[-1])>10:raise SystemExit('Assigned GPU is occupied. Leave existing work running and inspect before starting this demo.')
 print('Assigned device and memory preflight passed.')
else:print('Prepared environment check only. Full model inference requires an assigned GPU and sufficient RAM.')
