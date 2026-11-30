"""Frozen inference only: complete all19 demo curves at identical5..75 targets."""
import argparse
from argparse import Namespace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from e4e_controller_study import ROOT, sha256, write_json, validate, submit

ADAPTER = ROOT/'deployment/training-runs/e4e-p0-adapter-20261130-014754'
HYBRID = ROOT/'deployment/training-runs/e4e-p0-hybrid-20261130-014825'
TARGETS = [5, 10, 15, 20, 30, 40, 50, 60, 75]
ADULT = [20, 30, 40, 50, 60, 75]
ROUTES = ['controller', 'lowrank_adapter', 'hybrid_gate']
CHANNELS = [[1,97], [1,175], [2,120], [2,288], [6,421], [8,237]]


def read(path):
    return json.loads(path.read_text())


def link(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha256(source) != sha256(dest):
            raise ValueError('Preserve different existing file: '+str(dest))
    else:
        try: os.link(source, dest)
        except OSError: shutil.copyfile(source, dest)


def prepare():
    evidence = read(ROOT/'integration/quality/evidence/e4e-p0-age-control-20261130.json')
    run = ROOT/'deployment/training-runs'/('e4e-demo-complete-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True)
    for name in ['complete_target_age_demo.py', 'e4e_controller_study.py', 'run_complete_target_age_demo.sh']:
        shutil.copy2(Path(__file__).with_name(name), run/'source'/name)
    for name in ['e4e_age_controller.py', 'e4e_conditional_editor.py', 'e4e_front_editor.py', 'e4e_target_adapters.py']:
        shutil.copy2(ROOT/'integration'/name, run/'source'/name)
    for folder, parent in [('upstream',ADAPTER), ('sam',HYBRID)]:
        shutil.copytree(parent/folder, run/folder, ignore=shutil.ignore_patterns('__pycache__','.git','docs','notebooks'))
    for parent, name in [(ADAPTER,'front_layer16.pt'), (ADAPTER,'lowrank_adapter.pt'), (HYBRID,'hybrid_gate.pt')]:
        if name != 'front_layer16.pt':
            mode = 'adapter' if name == 'lowrank_adapter.pt' else 'hybrid'
            if sha256(parent/name) != evidence['runs'][mode]['checkpoint']['sha256']:
                raise ValueError('Previously recorded checkpoint changed')
        shutil.copy2(parent/name, run/name)
    shutil.copy2(ADAPTER/'selection.json', run/'selection.json')
    frozen = {}
    expected = read(ADAPTER/'experiment.json')['frozen_inputs']
    for spec in read(ADAPTER/'model-specs.json'):
        frozen[str(ROOT/'deployment/gan-models/stylefeatureeditor'/spec['name'])] = spec['sha256']
    release = read(ROOT/'integration/models/weights.json')
    for rel in ['face-age/models/sam/sam_ffhq_aging.pt', 'face-age/models/faceattr/convnext_t_fairface.pt']:
        spec = next(s for s in release if s['path']==rel)
        frozen[str(ROOT/'deployment/model-files'/rel)] = spec['sha256']
    if sha256(ADAPTER/'front_layer16.pt') != expected[str(ADAPTER/'front_layer16.pt')]:
        raise ValueError('Research baseline changed')
    for parent in [ADAPTER, HYBRID]:
        for name in ['evaluation/report.json','assessment.json']:
            frozen[str(parent/name)] = sha256(parent/name)
    for folder in ['source','upstream','sam']:
        for path in (run/folder).rglob('*'):
            if path.is_file(): frozen[str(path)] = sha256(path)
    for name in ['front_layer16.pt','lowrank_adapter.pt','hybrid_gate.pt','selection.json']:
        frozen[str(run/name)] = sha256(run/name)
    for row in read(run/'selection.json'):
        frozen[row['reference_path']] = row['reference_sha256']
    write_json(run/'experiment.json', dict(profile='e4e_complete_demo', source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        worker_launcher='run_complete_target_age_demo.sh',frozen_inputs=frozen,
        targets=TARGETS, routes=ROUTES, baseline_route='controller', expected_outputs=570,
        old_outputs=339, new_outputs=231, new_training=False, child_targets_outside_adapter_training=[5,10,15],
        protocol=['All19 existing cases, same frozen checkpoints and inference semantics.','Reuse339 original PNGs exactly; generate only171 child/teen and60 missing30/50 outputs.',
                  'No checkpoint selection, output retrieval, generator update or source-pixel pasteback.','Child targets are unvalidated extrapolation of adult-trained adapters; do not claim accurate childhood appearance.',
                  'Same-source inversion and18 old-route pixel comparisons before new generation.','At most one allocated GPU, no serving task started, release at job completion.']))
    cache = {}
    model_sha = None
    for parent in [ADAPTER,HYBRID]:
        old = read(parent/'metric-cache.json')
        if model_sha is not None and old['age_model_sha256'] != model_sha: raise ValueError('Independent critic mismatch')
        model_sha = old['age_model_sha256']; cache.update(old['images'])
    write_json(run/'metric-cache.json',dict(age_model_sha256=model_sha,images=cache))
    validate(run); print(run,flush=True)


def setup(torch):
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION')!='1' or torch.cuda.device_count()!=1:
        raise ValueError('One allocated GPU required')
    torch.set_num_threads(4); torch.manual_seed(20261130)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False


def sam_cache(run):
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    setup(torch); sys.path.insert(0,str(run/'sam'))
    from models.encoders.psp_encoders import GradualStyleEncoder
    ckpt = torch.load(ROOT/'deployment/model-files/face-age/models/sam/sam_ffhq_aging.pt',map_location='cpu',weights_only=False)
    encoder = GradualStyleEncoder(50,'ir_se',18,Namespace(**ckpt['opts'])).cuda().eval().requires_grad_(False)
    encoder.load_state_dict({k[8:]:v for k,v in ckpt['state_dict'].items() if k.startswith('encoder.')},strict=True)
    g = torch.load(ROOT/'deployment/gan-models/stylefeatureeditor/stylegan2-ffhq-config-f.pt',map_location='cpu',weights_only=False)['g_ema']
    sg = {k[8:]:v for k,v in ckpt['state_dict'].items() if k.startswith('decoder.')}
    if set(g)!=set(sg) or any(not torch.equal(g[k],sg[k]) for k in g):
        raise ValueError('SAM/e4e generator tensors differ')
    write_json(run/'sam-generator-compatibility.json',dict(tensors=len(g),all_exact=True))
    del ckpt,g,sg
    def fp():
        h=hashlib.sha256()
        for k,v in encoder.state_dict().items():h.update(k.encode());h.update(v.cpu().numpy().tobytes())
        return h.hexdigest()
    before=fp(); tick=time.monotonic(); result={}
    with torch.inference_mode():
        for row in read(run/'sam-sources.json'):
            x=torch.from_numpy(np.array(Image.open(row['reference_path']).convert('RGB'),copy=True)).permute(2,0,1)[None].cuda().float()/127.5-1
            x=F.interpolate(x,(256,256),mode='bilinear',align_corners=False); parts={}
            # Retain original seven-item adult batch for exact old-route parity.
            for targets in [ADULT,[5,10,15]]:
                ages=[row['anchor_age']]+targets
                inp=torch.cat([x.expand(len(ages),-1,-1,-1),x.new_tensor(ages)[:,None,None,None].expand(-1,1,256,256)/100],1)
                z=encoder(inp);delta=z[1:]-z[:1]
                for target, value in zip(targets,delta):parts[target]=value
            result[row['name']]=torch.stack([parts[t] for t in TARGETS]).cpu()
    after=fp()
    if before!=after:raise ValueError('Frozen SAM encoder changed')
    torch.save(result,run/'sam-deltas.pt')
    write_json(run/'sam-cache-report.json',dict(sources=len(result),targets=TARGETS,seconds=time.monotonic()-tick,before=before,after=after,equal=True))


def worker(run):
    exp=validate(run); started=time.monotonic()
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F
    import timm
    from e4e_front_editor import FrontStructureEditor
    from e4e_target_adapters import LowRankTargetAdapter,SAMDeltaGate
    setup(torch);sys.path.insert(0,str(run/'upstream'))
    from inference_only import InferenceOnly
    from stylespace import get_stylespace_from_w
    assets=ROOT/'deployment/gan-models/stylefeatureeditor'
    model=InferenceOnly(assets/'sfe_editor_light.pt',assets/'e4e_ffhq_encode.pt',assets/'stylegan2-ffhq-config-f.pt')
    age=torch.load(run/'upstream/age.pt',map_location='cuda',weights_only=False).reshape(1,1,512).expand(1,18,512).clone()
    glasses=torch.from_numpy(np.load(run/'upstream/eyeglasses.npy',allow_pickle=False)).reshape(1,18,512).cuda()
    direction=age-(age*glasses).sum()/glasses.square().sum()*glasses;direction*=age.norm()/direction.norm()
    class Attributes(nn.Module):
        def __init__(self):
            super().__init__();self.b=timm.create_model('convnext_tiny.fb_in22k_ft_in1k',pretrained=False,num_classes=0)
            self.race=nn.Linear(768,7);self.gender=nn.Linear(768,2);self.age=nn.Linear(768,9)
        def features(self,x):
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            return self.b((F.interpolate((x+1)/2,(224,224),mode='bilinear',align_corners=False)-mean)/std)
    attr=Attributes().cuda();attr.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt',map_location='cpu',weights_only=True),strict=True)
    base=FrontStructureEditor(8,16).cuda();low=LowRankTargetAdapter().cuda();gate=SAMDeltaGate().cuda()
    for net,name in [(base,'front_layer16.pt'),(low,'lowrank_adapter.pt'),(gate,'hybrid_gate.pt')]:
        net.load_state_dict(torch.load(run/name,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    nets=[model,attr,base,low,gate]
    for net in nets:net.eval().requires_grad_(False)
    def fp():
        h=hashlib.sha256()
        for i,net in enumerate(nets):
            for k,v in net.state_dict().items():h.update((str(i)+k).encode());h.update(v.detach().cpu().numpy().tobytes())
        for v in [model.latent_avg,direction,glasses]:h.update(v.cpu().numpy().tobytes())
        return h.hexdigest()
    frozen=fp();fair=direction.new_tensor([1,6,15,25,35,45,55,65,75.]); records=read(run/'selection.json')
    reports=[read(p/'evaluation/report.json') for p in [ADAPTER,HYBRID]]
    old={}
    for parent,report in zip([ADAPTER,HYBRID],reports):
        for row in report['outputs']:
            key=(row['name'],row['route'],row['condition'])
            if key in old:
                if old[key][1]['sha256']!=row['sha256']:raise ValueError('Common baseline differs')
            else:old[key]=(parent,row)
    if len(old)!=339:raise ValueError('Expected339 old configs')
    out=run/'evaluation';out.mkdir();report=dict(records=records,routes=ROUTES,baseline_route='controller',targets=TARGETS,outputs=[],source_ages={})
    for key,(parent,row) in old.items():
        src=parent/'evaluation'/row['native']
        if sha256(src)!=row['sha256']:raise ValueError('Old output changed')
        link(src,out/row['native']);report['outputs'].append(dict(row,reused_original=True,extrapolated=False))
    inversions={};sources=[];recon_checks=[]
    def pixels(y):
        if y.shape!=(1,3,1024,1024) or not torch.isfinite(y).all():raise ValueError('Invalid native output')
        return ((y[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()
    with torch.inference_mode():
        for row in records:
            name=row['name'];x=torch.from_numpy(np.array(Image.open(row['reference_path']).convert('RGB'),copy=True)).permute(2,0,1)[None].cuda().float()/127.5-1
            w=model.e4e_encoder(F.interpolate(x,(256,256),mode='bilinear',align_corners=False))+model.latent_avg
            recon=model.decoder([w],input_is_latent=True,randomize_noise=False)[0]
            feat=attr.features(F.interpolate(recon,(256,256),mode='area'));original=attr.features(F.interpolate(x,(256,256),mode='area'))
            inv=dict(w=w,source=float(attr.age(feat).softmax(1)@fair),original=float(attr.age(original).softmax(1)@fair),styles=get_stylespace_from_w(w,model.decoder)[0])
            before=reports[0]['source_ages'][name]
            if inv['source']!=before['source_age'] or inv['original']!=before['original_age']:raise ValueError('Source anchor changed')
            old_recon=np.asarray(Image.open(ADAPTER/'evaluation'/name/'reconstruction.png'))
            if not np.array_equal(pixels(recon),old_recon):raise ValueError('Same reconstruction changed')
            recon_checks.append(dict(name=name,pixel_exact=True));inversions[name]=inv
            for fname in ['reference.png','reconstruction.png']:link(ADAPTER/'evaluation'/name/fname,out/name/fname)
            report['source_ages'][name]=before;sources.append(dict(name=name,reference_path=row['reference_path'],anchor_age=inv['source']))
    write_json(run/'sam-sources.json',sources)
    subprocess.run([sys.executable,str(run/'source/complete_target_age_demo.py'),'sam-cache',str(run)],check=True)
    sam=torch.load(run/'sam-deltas.pt',map_location='cpu',weights_only=True)
    def generate(inv,target,route,name):
        code,info=base(inv['w'],inv['source'],inv['original'],[target],direction,glasses)
        coefficients=info['coefficients']
        if route=='lowrank_adapter':
            delta,_=low(inv['w'],inv['source'],inv['original'],[target],direction,glasses);code=code+delta
        elif route=='hybrid_gate':
            code,info=gate(inv['w'],inv['source'],inv['original'],[target],code,sam[name][TARGETS.index(target):TARGETS.index(target)+1].cuda());coefficients=info['gate']
        styles,rgb=get_stylespace_from_w(code,model.decoder)
        for layer,channel in CHANNELS:
            styles[layer]=styles[layer].clone();styles[layer][:,channel]=inv['styles'][layer][:,channel]
        return model.decoder((styles,rgb),is_stylespace=True,input_is_latent=True,randomize_noise=False)[0],coefficients
    parity=[]
    with torch.inference_mode():
        for index in [0,2,17]:
            name=records[index]['name']
            for route in ROUTES:
                for target in [40,75]:
                    y,_=generate(inversions[name],target,route,name);parent,row=old[name,route,str(target)]
                    diff=np.abs(pixels(y).astype(float)-np.asarray(Image.open(parent/'evaluation'/row['native'])).astype(float))
                    item=dict(name=name,route=route,target=target,maximum=float(diff.max()),mean=float(diff.mean()));parity.append(item)
                    if diff.max()!=0:raise ValueError('Old-route pixel parity changed: '+str(item))
        write_json(run/'preflight.json',dict(reconstructions=recon_checks,old_route_parity=parity))
        write_json(out/'report.partial.json',report)
        generated=0
        for row in records:
            name=row['name'];inv=inversions[name]
            for route in ROUTES:
                for target in TARGETS:
                    if (name,route,str(target)) in old:continue
                    torch.cuda.synchronize();tick=time.monotonic();y,coefficients=generate(inv,target,route,name);torch.cuda.synchronize();seconds=time.monotonic()-tick
                    path=out/name/(route+'_'+str(target)+'.png');Image.fromarray(pixels(y)).save(path,compress_level=3)
                    report['outputs'].append(dict(name=name,split=row['evaluation_split'],route=route,condition=str(target),target=target,
                        source_age=inv['source'],original_source_age=inv['original'],native=str(path.relative_to(out)),sha256=sha256(path),seconds=seconds,
                        coefficients=coefficients.cpu().tolist(),reused_original=False,extrapolated=target<20))
                    generated+=1
            write_json(out/'report.partial.json',report);print('EXTEND',name,generated,len(report['outputs']),flush=True)
    after=fp()
    if frozen!=after or len(report['outputs'])!=570 or generated!=231:raise ValueError('Frozen/count validation failed')
    if len({(o['name'],o['route'],o['condition']) for o in report['outputs']})!=570:raise ValueError('Duplicate output condition')
    write_json(run/'frozen-verification.json',dict(before=frozen,after=after,equal=True))
    write_json(run/'device.json',dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,device_count=1))
    report.update(total_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated(),new_outputs=generated,reused_outputs=339,new_training=False)
    write_json(out/'report.json',report);(run/'DONE').write_text('ok\n');print('COMPLETE_DEMO_DONE',report['total_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit','worker','sam-cache']);p.add_argument('run',type=Path,nargs='?');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.run is None:p.error('run required')
    elif a.action=='sam-cache':sam_cache(a.run.resolve())
    else:globals()[a.action](a.run.resolve())
