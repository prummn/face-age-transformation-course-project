"""Run target-age low-rank and e4e/SAM-gate pilots, never auto-promote."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

from e4e_controller_study import ROOT, sha256, write_json, validate, submit

CONTROL = ROOT/'deployment/training-runs/e4e-monotone-controller-20261129-043909'
PARENT = ROOT/'deployment/training-runs/e4e-front-capacity-20261129-072953'
TARGETS = [20, 30, 40, 50, 60, 75]
SEED = 20261130
CHANNELS = [[1, 97], [1, 175], [2, 120], [2, 288], [6, 421], [8, 237]]


def prepare(mode, steps):
    if not 100 <= steps <= 1600:raise ValueError('Bounded pilot:100..1600 updates')
    run = ROOT/'deployment/training-runs'/('e4e-p0-'+mode+'-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True, exist_ok=False)
    for folder in ['data', 'upstream']:
        shutil.copytree(PARENT/folder, run/folder, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['selection.json', 'model-specs.json', 'front_layer16.pt', 'continuous_age_head.pt']:
        shutil.copy2(PARENT/name, run/name)
    for name in ['e4e_p0_age_control_study.py', 'e4e_controller_study.py', 'run_e4e_p0_age_control.sh']:
        shutil.copy2(Path(__file__).with_name(name), run/'source'/name)
    for name in ['e4e_age_controller.py', 'e4e_conditional_editor.py', 'e4e_front_editor.py', 'e4e_target_adapters.py']:
        shutil.copy2(ROOT/'integration'/name, run/'source'/name)
    if mode == 'hybrid':
        # Load SAM in a separate sequential process: both upstreams use the
        # incompatible top-level name models. No global module monkeypatch.
        shutil.copytree(ROOT/'deployment/SAM', run/'sam', ignore=shutil.ignore_patterns('.git', '__pycache__', 'docs', 'notebooks'))
    train = json.loads((run/'data/train.json').read_text())
    val = json.loads((run/'data/validation.json').read_text())
    selected = json.loads((run/'selection.json').read_text())
    for key in ['name', 'identity_group', 'reference_sha256']:
        if {r[key] for r in train}&{r[key] for r in val+selected}:raise ValueError('Split overlap:'+key)
    frozen = {p: h for p, h in json.loads((CONTROL/'experiment.json').read_text())['frozen_inputs'].items()
              if '/source/' not in p and '/upstream/' not in p}
    for row in train+selected:
        if sha256(row['reference_path']) != row['reference_sha256']:raise ValueError('Changed source')
        frozen[row['reference_path']] = row['reference_sha256']
    for folder in ['source', 'upstream', 'data']+(['sam'] if mode == 'hybrid' else []):
        for p in (run/folder).rglob('*'):
            if p.is_file():frozen[str(p)] = sha256(p)
    for name in ['selection.json', 'model-specs.json', 'front_layer16.pt', 'continuous_age_head.pt']:
        frozen[str(run/name)] = sha256(run/name)
    if mode == 'hybrid':
        release = json.loads((ROOT/'integration/models/weights.json').read_text())
        spec = next(r for r in release if r['path'] == 'face-age/models/sam/sam_ffhq_aging.pt')
        path = ROOT/'deployment/model-files'/spec['path']
        if sha256(path) != spec['sha256']:raise ValueError('SAM Release SHA256 mismatch')
        frozen[str(path)] = spec['sha256']
    # Fix source/target draws before training; reuse this identical sequence
    # across both modes. Every source-age bin is sampled equally.
    bins = defaultdict(list)
    for i, row in enumerate(train):bins[row['age_interval'][0]].append(i)
    rng = random.Random(SEED)
    seq = [dict(index=rng.choice(bins[rng.choice(sorted(bins))]), targets=sorted(rng.sample(TARGETS, 2))) for _ in range(steps)]
    write_json(run/'training-sequence.json', seq)
    frozen[str(run/'training-sequence.json')] = sha256(run/'training-sequence.json')
    expected = 2*sum(7 if r['evaluation_split'] == 'known_development' else 5 for r in selected)
    write_json(run/'experiment.json', dict(profile='e4e_p0_target_age', mode=mode,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        worker_launcher='run_e4e_p0_age_control.sh', seed=SEED, steps=steps,
        routes=['controller', 'lowrank_adapter' if mode == 'adapter' else 'hybrid_gate'], baseline_route='controller',
        targets=TARGETS, expected_outputs=expected, frozen_inputs=frozen,
        training_sources=len(train), validation_sources=len(val), evaluation_sources=len(selected), reserve_images_read=0,
        training_age_bins=dict(Counter(str(r['age_interval']) for r in train)),
        architecture=(dict(rank=8, layer_groups=[[0, 4], [4, 8], [8, 18]], residual_cap=.5,
                           source_target_subtraction=True, projected_away_from_age_and_glasses=True) if mode == 'adapter' else
                      dict(gate_groups=[[0, 4], [4, 8], [8, 18]], gate_initial=.15, gate_bounds=[0, 1],
                           formula='w_e4e+(1-g)*(w_base-w_e4e)+g*(E0(x,t)-E0(x,s))',
                           sam_encoder='original models-2026-11-11 SAM only; no ft_l1', separate_sam_process=True)),
        losses=dict(continuous_age_KL=1, fairface_expectation=.15, continuous_expectation=.5,
                    identity=2, relative_identity_budget=8, lpips=.2, gender=.25, race=.125,
                    ordinal=.2, child_probability=1, added_residual=.02),
        quality_screen=dict(primary_age_mae_improvement_min=1, identity_drop_max=.02,
            all_target_age_mae_increase_max=.5, high_target_age_mae_increase_max=1,
            high_target_span_ratio_min=.9, total_span_ratio_min=.9, face_failure_increase_max=0,
            native_adult_stage_and_original_attributes_required=True, automatic_promotion=False),
        protocol=[
            'Freeze the latest front_layer16 research controller. It is a diagnostic baseline, not the accepted live strength route.',
            'Train only the new low-rank branch or SAM blend gate; frozen e4e/StyleGAN2 and all loss networks.',
            'Reuse492 eligible native references and the existing121 disjoint-source validation split. Same19 repeated development/regression cases;41 reserves unopened.',
            'The target-age training critic is the existing frozen91-bin AAF/FFHQ age head. Sigma3 goals have target means20/30/40/50/60/75, without FairFace-bin KL target bias. FairFace expectation is auxiliary.',
            'This is a two-solution pilot with shared training protocol, not a single-factor attribution of all improvements to architecture. The reused critic has known generated-domain limits.',
            'The new rank8 branch spans all18 layers; earlier group4/layer16 branches changed front8 only. No claim that this is the first low-rank experiment.',
            'Hybrid is a convex interpolation of complete e4e and original SAM displacements at the same e4e anchor; no stacking two full age edits.',
            'Source/reference pseudo ages remain the old frozen FairFace anchors. Same-age editing is checked algebraically and by explicit serving-style bypass.',
            'No new independent supervisor training, image-cycle claim, longitudinal pair or source-pixel blending in this pilot.',
            'MiVOLO/SFace post-generation diagnostics only. Same targets for all routes, native1024 full curves, no score-based output retrieval or automatic live change.']))
    print(run, flush=True)


def sam_cache(run):
    """Sequential subprocess using SAM's own modules, without e4e imports."""
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    from argparse import Namespace
    torch.set_num_threads(4);torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    sys.path.insert(0, str(run/'sam'))
    from models.encoders.psp_encoders import GradualStyleEncoder
    path = ROOT/'deployment/model-files/face-age/models/sam/sam_ffhq_aging.pt'
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    encoder = GradualStyleEncoder(50, 'ir_se', 18, Namespace(**ckpt['opts'])).cuda().eval().requires_grad_(False)
    state = {k[len('encoder.'):]:v for k,v in ckpt['state_dict'].items() if k.startswith('encoder.')}
    encoder.load_state_dict(state, strict=True)
    # Direct W+ delta transport is admissible only for the same synthesis
    # parameterization. Compare decoder tensors, not model names.
    g = torch.load(ROOT/'deployment/gan-models/stylefeatureeditor/stylegan2-ffhq-config-f.pt', map_location='cpu', weights_only=False)['g_ema']
    sg = {k[len('decoder.'):]:v for k,v in ckpt['state_dict'].items() if k.startswith('decoder.')}
    common = sorted(set(g)&set(sg))
    if set(g) != set(sg):raise ValueError('SAM/e4e decoder keys differ; direct delta transport blocked')
    unequal = [k for k in common if g[k].shape!=sg[k].shape or not torch.equal(g[k],sg[k])]
    # Fixed synthesis noise may differ between saved checkpoints; learned
    # convolution, modulation and mapping parameters must be exactly shared.
    learned_unequal = [k for k in unequal if not k.startswith('noises.')]
    write_json(run/'sam-generator-compatibility.json', dict(compared_tensors=len(common),
        unequal_tensors=unequal, learned_parameters_exact=not learned_unequal,
        note='Only differing stored synthesis noise is tolerated; no generator weight transport is learned.'))
    if learned_unequal:raise ValueError('SAM/e4e learned generator parameters differ; hybrid latent transport blocked')
    del ckpt,g,sg,state
    def fp():
        h=hashlib.sha256()
        for k,v in encoder.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    before=fp();t0=time.monotonic();results={}
    sources=json.loads((run/'sam-sources.json').read_text())
    with torch.inference_mode():
        for i,row in enumerate(sources):
            rgb=np.array(Image.open(row['reference_path']).convert('RGB'),copy=True)
            x=torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/127.5-1
            x=F.interpolate(x,(256,256),mode='bilinear',align_corners=False)
            ages=[row['anchor_age']]+TARGETS
            inputs=torch.cat([x.expand(len(ages),-1,-1,-1),x.new_tensor(ages)[:,None,None,None].expand(-1,1,256,256)/100],1)
            enc=encoder(inputs);deltas=enc[1:]-enc[:1]
            if deltas.shape!=(6,18,512) or not torch.isfinite(deltas).all():raise ValueError('Invalid SAM delta cache')
            results[row['name']]=deltas.cpu()
            if (i+1)%100==0:print('SAM_CACHE',i+1,flush=True)
    after=fp()
    if before!=after:raise ValueError('SAM encoder changed')
    torch.save(results,run/'sam-deltas.pt')
    write_json(run/'sam-cache-report.json',dict(sources=len(sources),seconds=time.monotonic()-t0,
        before=before,after=after,equal=True,sha256=sha256(run/'sam-deltas.pt'),source_age_rounding=False))


def worker(run):
    exp=validate(run);mode=exp['mode'];started=time.monotonic()
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F
    import timm
    import lpips
    from e4e_target_adapters import LowRankTargetAdapter,SAMDeltaGate
    from e4e_front_editor import FrontStructureEditor
    from e4e_conditional_editor import ContinuousAgeHead
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION')!='1' or torch.cuda.device_count()!=1:raise ValueError('One allocated GPU required')
    torch.set_num_threads(4);torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    sys.path.insert(0,str(run/'upstream'))
    from inference_only import InferenceOnly
    from stylespace import get_stylespace_from_w
    from models.psp.encoders.model_irse import Backbone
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
    identity=Backbone(input_size=112,num_layers=50,drop_ratio=.6,mode='ir_se').cuda()
    identity.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/irse50/model_ir_se50.pth',map_location='cpu',weights_only=True),strict=True)
    perceptual=lpips.LPIPS(net='alex',verbose=False).cuda()
    base=FrontStructureEditor(8,16).cuda();base.load_state_dict(torch.load(run/'front_layer16.pt',map_location='cpu',weights_only=True)['state_dict'])
    head=ContinuousAgeHead().cuda();head.load_state_dict(torch.load(run/'continuous_age_head.pt',map_location='cpu',weights_only=True)['state_dict'])
    nets=[('model',model),('attr',attr),('identity',identity),('lpips',perceptual),('base',base),('head',head)]
    for _,net in nets:net.eval().requires_grad_(False)
    def fingerprint():
        h=hashlib.sha256()
        for prefix,net in nets:
            for k,v in net.state_dict().items():h.update((prefix+k).encode());h.update(v.detach().cpu().numpy().tobytes())
        for v in [model.latent_avg,direction,glasses]:h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    frozen=fingerprint();centers=torch.arange(91,device='cuda').float();fair=centers.new_tensor([1,6,15,25,35,45,55,65,75.])
    def idfeat(x):return identity(F.adaptive_avg_pool2d(x[:,:,35:223,32:220],(112,112)))
    def pixels(y):
        if y.shape!=(1,3,1024,1024) or not torch.isfinite(y).all():raise ValueError('Invalid native PNG tensor')
        return ((y[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()
    @torch.no_grad()
    def invert(row):
        rgb=np.array(Image.open(row['reference_path']).convert('RGB'),copy=True)
        if rgb.shape!=(1024,1024,3):raise ValueError('Native1024 reference required')
        x=torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/127.5-1
        w=model.e4e_encoder(F.interpolate(x,(256,256),mode='bilinear',align_corners=False))+model.latent_avg
        recon=model.decoder([w],input_is_latent=True,randomize_noise=False)[0]
        reference=F.interpolate(x,(256,256),mode='area');small=F.interpolate(recon,(256,256),mode='area')
        original=attr.features(reference);feat=attr.features(small);rid=idfeat(reference)
        inv=dict(w=w,source=float(attr.age(feat).softmax(1)@fair),original=float(attr.age(original).softmax(1)@fair),
                 reference=reference,recon=small,id=rid,iderror=float(1-(rid*idfeat(small)).sum()),
                 gender=attr.gender(feat).softmax(1),race=attr.race(feat).softmax(1),styles=get_stylespace_from_w(w,model.decoder)[0])
        return inv,recon
    def move(v,device):
        if torch.is_tensor(v):return v.to(device)
        if isinstance(v,dict):return {k:move(x,device) for k,x in v.items()}
        if isinstance(v,list):return [move(x,device) for x in v]
        return v
    def decode(code,inv):
        styles,rgb=get_stylespace_from_w(code,model.decoder)
        for layer,channel in CHANNELS:
            styles[layer]=styles[layer].clone();styles[layer][:,channel]=inv['styles'][layer][:,channel]
        return model.decoder((styles,rgb),is_stylespace=True,input_is_latent=True,randomize_noise=False)[0]
    candidate=(LowRankTargetAdapter() if mode=='adapter' else SAMDeltaGate()).cuda()
    def codes(inv,targets,which):
        initial,info=base(inv['w'],inv['source'],inv['original'],targets,direction,glasses)
        if which=='controller':return initial,dict(coefficients=info['coefficients'],residual=torch.zeros_like(initial))
        if mode=='adapter':
            residual,extra=candidate(inv['w'],inv['source'],inv['original'],targets,direction,glasses)
            return initial+residual,dict(coefficients=info['coefficients'],residual=residual)
        indices=[TARGETS.index(int(t)) for t in torch.as_tensor(targets).tolist()]
        return candidate(inv['w'],inv['source'],inv['original'],targets,initial,inv['sam'][indices])
    train=json.loads((run/'data/train.json').read_text());records=json.loads((run/'selection.json').read_text())
    cache=[];eval_cache={};sam_sources=[];cache_tick=time.monotonic()
    for i,row in enumerate(train):
        inv,_=invert(row);cache.append(move(inv,'cpu'))
        sam_sources.append(dict(name=row['name'],reference_path=row['reference_path'],anchor_age=inv['source']))
        if (i+1)%100==0:print('CACHE',i+1,flush=True)
    for row in records:
        inv,recon=invert(row);eval_cache[row['name']]=(move(inv,'cpu'),recon.cpu())
        sam_sources.append(dict(name=row['name'],reference_path=row['reference_path'],anchor_age=inv['source']))
    write_json(run/'cache-summary.json',dict(train_sources=len(cache),evaluation_sources=len(eval_cache),seconds=time.monotonic()-cache_tick))
    if mode=='hybrid':
        write_json(run/'sam-sources.json',sam_sources)
        subprocess.run([sys.executable,str(run/'source/e4e_p0_age_control_study.py'),'sam-cache',str(run)],check=True)
        sam=torch.load(run/'sam-deltas.pt',map_location='cpu',weights_only=True)
        for row,inv in zip(train,cache):inv['sam']=sam[row['name']]
        for row in records:eval_cache[row['name']][0]['sam']=sam[row['name']]
        del sam
    route=exp['routes'][1];preflight=[];parity=[]
    # Validate actual GAN path before fitting, including zero/nonzero branch,
    # source anchor, frozen baseline parity and finite nonzero latent gradients.
    inv=move(cache[0],'cuda');tt=inv['w'].new_tensor([20,75])
    with torch.no_grad():
        baseline,_=codes(inv,tt,'controller');initial,extra=codes(inv,tt,route)
        if mode=='adapter' and not torch.equal(baseline,initial):raise ValueError('Zero branch changed initial latent')
        if mode=='adapter':
            same,_=candidate(inv['w'],inv['source'],inv['original'],[inv['source']],direction,glasses)
            if not torch.equal(same,torch.zeros_like(same)):raise ValueError('Same-anchor residual nonzero')
            saved={k:v.clone() for k,v in candidate.state_dict().items()}
            candidate.condition[-1].weight.normal_(0,.1)
            nonzero,_=candidate(inv['w'],inv['source'],inv['original'],tt,direction,glasses)
            cap=(tt-inv['source']).abs().div(30).clamp(0,1)[:,None]*direction.norm(dim=2)*.5
            violation=float((nonzero.norm(dim=2)-cap).clamp(min=0).max())
            dots=[float((nonzero*v).sum((1,2)).abs().max()) for v in [direction,glasses]]
            if nonzero.abs().max()==0 or violation>1e-6 or max(dots)>1e-4:raise ValueError('Low-rank nonzero constraints failed')
            candidate.load_state_dict(saved);preflight.append(dict(nonzero_bound_violation=violation,projection_dot_max=max(dots)))
        else:
            gate=extra['gate']
            if not torch.allclose(gate,torch.full_like(gate,.15),atol=1e-6):raise ValueError('Initial hybrid gate mismatch')
            preflight.append(dict(initial_gates=gate.cpu().tolist(),same_delta_definition='E0(s)-E0(s)=0;explicit same bypass'))
        first=records[0];ev=move(eval_cache[first['name']][0],'cuda')
        code,_=codes(ev,[40],'controller');result=pixels(decode(code,ev))
        previous=np.asarray(Image.open(PARENT/'evaluation'/first['name']/'front_layer16_40.png'))
        diff=np.abs(result.astype(float)-previous.astype(float))
        if diff.max()>8 or diff.mean()>.1:raise ValueError('Pretraining parent baseline parity failed')
        preflight.append(dict(parent_maximum=float(diff.max()),parent_mean=float(diff.mean())))
    write_json(run/'preflight.json',preflight)
    sequence=json.loads((run/'training-sequence.json').read_text())
    candidate.train();optimizer=torch.optim.Adam(candidate.parameters(),lr=2e-4,betas=(.9,.99));log=[];tfit=time.monotonic()
    def loss_for(y,inv,targets,extra):
        small=F.interpolate(y,(256,256),mode='area');feat=attr.features(small)
        logits=head(feat);prob=logits.softmax(1);pred=prob@centers
        goal=torch.softmax(-.5*((centers[None]-targets[:,None])/3)**2,1)
        age_loss=F.kl_div(logits.log_softmax(1),goal,reduction='batchmean')
        expectation=F.smooth_l1_loss(pred/20,targets/20)
        fair_loss=F.smooth_l1_loss((attr.age(feat).softmax(1)@fair)/20,targets/20)
        iderror=1-(idfeat(small)*inv['id']).sum(1);ident=iderror.mean();budget=F.relu(iderror-inv['iderror']-.08).mean()
        lp=perceptual(small,inv['recon'].expand_as(small)).mean()
        gd=F.kl_div(attr.gender(feat).log_softmax(1),inv['gender'].expand(len(targets),-1),reduction='batchmean')
        rd=F.kl_div(attr.race(feat).log_softmax(1),inv['race'].expand(len(targets),-1),reduction='batchmean')
        ordinal=F.relu(.5*(targets[1]-targets[0])-(pred[1]-pred[0]))/20
        child=prob[:,:18].sum(1).mean();regularizer=extra['residual'].square().mean()
        loss=age_loss+.5*expectation+.15*fair_loss+2*ident+8*budget+.2*lp+.25*gd+.125*rd+.2*ordinal+child+.02*regularizer
        return loss,dict(loss=float(loss.detach()),age_KL=float(age_loss.detach()),identity=float(ident.detach()),
            identity_budget=float(budget.detach()),lpips=float(lp.detach()),predicted=pred.detach().cpu().tolist(),
            residual_rms=float(regularizer.detach().sqrt()),child_probability=float(child.detach()))
    for step,item in enumerate(sequence):
        inv=move(cache[item['index']],'cuda');targets=inv['w'].new_tensor(item['targets'])
        optimizer.zero_grad(set_to_none=True);latent,extra=codes(inv,targets,route);y=decode(latent,inv)
        loss,metrics=loss_for(y,inv,targets,extra)
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        loss.backward();grads=[p.grad for p in candidate.parameters() if p.grad is not None]
        magnitude=sum(float(g.abs().sum()) for g in grads)
        if not grads or magnitude<=0 or any(not torch.isfinite(g).all() for g in grads):raise ValueError('Invalid candidate gradients')
        if any(p.grad is not None for _,net in nets for p in net.parameters()):raise ValueError('Frozen network gradients')
        if step==0:write_json(run/'backward.json',dict(gradient_abs_sum=magnitude,finite=True,frozen_gradients=False))
        torch.nn.utils.clip_grad_norm_(candidate.parameters(),5);optimizer.step()
        if step==0 or (step+1)%100==0 or step+1==len(sequence):
            row=dict(step=step+1,targets=item['targets'],index=item['index'],seconds=time.monotonic()-tfit,**metrics)
            log.append(row);write_json(run/'candidate-log.json',log);print('FIT',json.dumps(row),flush=True)
    candidate.eval().requires_grad_(False);optimizer.zero_grad(set_to_none=True)
    torch.save(dict(state_dict={k:v.cpu() for k,v in candidate.state_dict().items()},mode=mode,
        steps=exp['steps'],schema=1,base_sha256=sha256(run/'front_layer16.pt')),run/(route+'.pt'))
    write_json(run/'training.json',dict(seconds=time.monotonic()-tfit,updates=len(sequence),
        unique_sources=len({x['index'] for x in sequence}),trainable_parameters=sum(p.numel() for p in candidate.parameters())))
    out=run/'evaluation';out.mkdir();report=dict(records=records,routes=exp['routes'],baseline_route='controller',
        outputs=[],source_ages={},targets=TARGETS);protected=[];latent_checks=[]
    with torch.no_grad():
        for row in records:
            name=row['name'];inv,recon=eval_cache[name];inv=move(inv,'cuda');recon=recon.cuda()
            folder=out/name;folder.mkdir();shutil.copy2(row['reference_path'],folder/'reference.png')
            Image.fromarray(pixels(recon)).save(folder/'reconstruction.png')
            report['source_ages'][name]=dict(source_age=inv['source'],original_age=inv['original'])
            requested=TARGETS if row['evaluation_split']=='known_development' else [20,40,60,75]
            for which in exp['routes']:
                for condition,target in [('same',inv['source'])]+[(str(t),t) for t in requested]:
                    torch.cuda.synchronize();tick=time.monotonic()
                    if condition=='same':y=recon;extra=dict(coefficients=[])
                    else:
                        code,extra=codes(inv,[target],which);y=decode(code,inv)
                    torch.cuda.synchronize();seconds=time.monotonic()-tick
                    native=pixels(y);path=folder/(which+'_'+condition+'.png');Image.fromarray(native).save(path)
                    if condition=='same':
                        exact=np.array_equal(native,pixels(recon));protected.append(dict(name=name,route=which,exact=exact))
                        if not exact:raise ValueError('Same-anchor bypass changed')
                    if which=='controller':
                        old=np.asarray(Image.open(PARENT/'evaluation'/name/('front_layer16_'+condition+'.png')))
                        diff=np.abs(native.astype(float)-old.astype(float));parity.append(dict(name=name,condition=condition,maximum=float(diff.max()),mean=float(diff.mean())))
                        if diff.max()>8 or diff.mean()>.1:raise ValueError('Evaluation baseline parity failed')
                    feat=attr.features(F.interpolate(y,(256,256),mode='area'));prob=head(feat).softmax(1)
                    coef=extra.get('coefficients',extra.get('gate',[]))
                    if torch.is_tensor(coef):coef=coef.cpu().tolist()
                    report['outputs'].append(dict(name=name,split=row['evaluation_split'],route=which,condition=condition,
                        target=target,source_age=inv['source'],original_source_age=inv['original'],native=str(path.relative_to(out)),
                        sha256=sha256(path),seconds=seconds,coefficients=coef,training_head_age=float(prob@centers),
                        training_head_child_probability=float(prob[:,:18].sum()),fairface_age=float(attr.age(feat).softmax(1)@fair)))
                if which!= 'controller' and mode=='adapter':
                    delta,_=candidate(inv['w'],inv['source'],inv['original'],[inv['source']],direction,glasses)
                    if not torch.equal(delta,torch.zeros_like(delta)):raise ValueError('Trained same-age residual changed')
            write_json(out/'report.partial.json',report);print('EVAL',name,len(report['outputs']),flush=True)
    after=fingerprint()
    if frozen!=after or len(report['outputs'])!=exp['expected_outputs']:raise ValueError('Frozen/output count check failed')
    write_json(run/'frozen-verification.json',dict(before=frozen,after=after,equal=True))
    write_json(run/'protected.json',dict(checks=protected,exact=True));write_json(run/'parity.json',parity)
    write_json(run/'device.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),device_count=1))
    report.update(total_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated())
    write_json(out/'report.json',report);(run/'DONE').write_text('ok\n');print('P0_DONE',mode,report['total_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit','worker','sam-cache']);p.add_argument('run',type=Path,nargs='?')
    p.add_argument('--mode',choices=['adapter','hybrid'],default='adapter');p.add_argument('--steps',type=int,default=1200);a=p.parse_args()
    if a.action=='prepare':prepare(a.mode,a.steps)
    elif a.run is None:p.error('run required')
    elif a.action=='sam-cache':sam_cache(a.run.resolve())
    else:globals()[a.action](a.run.resolve())
