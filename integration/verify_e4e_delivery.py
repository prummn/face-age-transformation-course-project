"""Replay published fixtures from restored files; no training or private photos."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    p.add_argument('--output',type=Path,default=ROOT/'deployment/delivery-verification.json')
    a=p.parse_args()
    os.environ['FACE_AGE_BASE']=str(ROOT/'deployment/model-files/face-age')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import numpy as np
    from PIL import Image
    import torch
    from e4e_live import RUNTIME,WEIGHTS,verify_assets
    from e4e_target_live import E4ETargetLiveMixin,RESEARCH,verify_target_assets
    from e4e_front_editor import FrontStructureEditor
    from e4e_target_adapters import LowRankTargetAdapter
    verify_assets();verify_target_assets()
    if a.device=='cuda:0' and torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated GPU is required')
    torch.set_num_threads(4);torch.manual_seed(20261127)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    sys.path.insert(0,str(RUNTIME))
    from inference_only import InferenceOnly
    from stylespace import get_stylespace_from_w
    sys.path.insert(0,str(ROOT/'deployment/model-files/face-age/src'))
    from faceattr import Net
    class Probe(E4ETargetLiveMixin):
        def tensor(self,rgb):
            return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).float().div(127.5).sub(1)[None].to(self.dev)
    q=Probe();q.torch=torch;q.dev=a.device;tick=time.monotonic()
    q.model=InferenceOnly(WEIGHTS/'sfe_editor_light.pt',WEIGHTS/'e4e_ffhq_encode.pt',WEIGHTS/'stylegan2-ffhq-config-f.pt',device=a.device)
    age=torch.load(RUNTIME/'age.pt',map_location=a.device,weights_only=False).reshape(1,1,512).expand(1,18,512).clone()
    q.glasses=torch.from_numpy(np.load(RUNTIME/'eyeglasses.npy',allow_pickle=False)).reshape(1,18,512).to(a.device)
    direction=age-(age*q.glasses).sum()/q.glasses.square().sum()*q.glasses
    q.direction=direction*(age.norm()/direction.norm());q.styles_from_w=get_stylespace_from_w
    q.attr=Net().to(a.device).eval().requires_grad_(False)
    q.attr.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt',map_location='cpu',weights_only=True))
    q.age_editor=FrontStructureEditor(8,16).to(a.device).eval().requires_grad_(False)
    q.age_adapter=LowRankTargetAdapter().to(a.device).eval().requires_grad_(False)
    for model,name in [(q.age_editor,'front_layer16.pt'),(q.age_adapter,'lowrank_adapter.pt')]:
        model.load_state_dict(torch.load(RESEARCH/name,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    checks=[]
    def compare(actual,file,**tags):
        expected=np.asarray(Image.open(file).convert('RGB'));diff=np.abs(actual.astype(float)-expected.astype(float))
        row=dict(**tags,maximum=float(diff.max()),mean=float(diff.mean()),size=list(actual.shape))
        if diff.max()>8 or diff.mean()>.1:raise ValueError('Model parity failed: '+str(row))
        checks.append(row);print(json.dumps(row),flush=True)
    with torch.inference_mode():
        folder=ROOT/'deployment/training-runs/e4e-schedule-cpu-20261128-094856/evaluation/ffhq_64376'
        rgb=np.array(Image.open(folder/'reference.png').convert('RGB'));w=q.invert_reference(rgb)
        for scale in [0,7.5]:compare(q.decode_strength(w,scale),folder/f'smooth_minus12_scale_{scale:g}.png',control='strength',value=scale)
        folder=RESEARCH/'evaluation/ffhq_64376';rgb=np.array(Image.open(folder/'reference.png').convert('RGB'));state=q.target_inversion(rgb)
        for target in [40,75]:compare(q.target_pixels(state,target),folder/f'lowrank_adapter_{target}.png',control='target_age',value=target)
    report=dict(passed=True,root=str(ROOT),device=a.device,checks=checks,seconds=time.monotonic()-tick,training=False,source='FFHQ64376 / KRWonders / CC BY2.0',age_accuracy_claim=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print('VERIFIED: exact recipe within the declared CPU/CUDA tolerance',flush=True)


if __name__=='__main__':main()
