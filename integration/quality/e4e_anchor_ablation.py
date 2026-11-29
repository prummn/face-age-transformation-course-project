"""Fixed 2x2 e4e study: source-age anchor versus age-supervision package.

Reuse the completed continuous age head. Four equally initialized conditional
editors see exactly the preceding1200 source/target pairs. No image selection,
new age-head fit, generator training, or automatic gallery promotion.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from e4e_controller_study import ROOT, TARGETS, sha256, write_json, validate, submit

CONTROL = ROOT/'deployment/training-runs/e4e-monotone-controller-20261129-043909'
PREVIOUS = ROOT/'deployment/training-runs/e4e-supervised-direction-20261129-054417'
ARMS = {
    'fair_anchor_fair': ('fair', 'fair'),
    'fair_anchor_ldl': ('fair', 'ldl'),
    'ldl_anchor_fair': ('ldl', 'fair'),
    'ldl_anchor_ldl': ('ldl', 'ldl'),
}
ROUTES = ['old_layer', 'prior_direction'] + list(ARMS)
SEED = 20261129


def prepare():
    if not (PREVIOUS/'DONE').exists():
        raise ValueError('Previous study must be complete')
    run = ROOT/'deployment/training-runs'/('e4e-anchor-ablation-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True, exist_ok=False)
    shutil.copytree(PREVIOUS/'upstream', run/'upstream', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(PREVIOUS/'data', run/'data')
    names = ['selection.json', 'model-specs.json', 'layer_controller.pt',
             'continuous_age_head.pt', 'training-sequence.json']
    for name in names:
        shutil.copy2(PREVIOUS/name, run/name)
    shutil.copy2(PREVIOUS/'ldl_direction.pt', run/'prior_direction.pt')
    for name in ['e4e_anchor_ablation.py', 'e4e_controller_study.py', 'run_e4e_anchor_ablation.sh']:
        shutil.copy2(Path(__file__).with_name(name), run/'source'/name)
    for name in ['e4e_age_controller.py', 'e4e_conditional_editor.py']:
        shutil.copy2(ROOT/'integration'/name, run/'source'/name)
    frozen = {path: digest for path, digest in json.loads((CONTROL/'experiment.json').read_text())['frozen_inputs'].items()
              if '/source/' not in path and '/upstream/' not in path}
    for folder in ['source', 'upstream', 'data']:
        for path in (run/folder).rglob('*'):
            if path.is_file():
                frozen[str(path)] = sha256(path)
    for name in names + ['prior_direction.pt']:
        frozen[str(run/name)] = sha256(run/name)
    previous = json.loads((PREVIOUS/'experiment.json').read_text())
    write_json(run/'experiment.json', dict(
        profile='e4e_anchor_supervision_factorial',
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        worker_launcher='run_e4e_anchor_ablation.sh', previous=PREVIOUS.name, seed=SEED,
        steps_per_arm=1200, arms={k:dict(anchor=v[0], supervision=v[1]) for k,v in ARMS.items()},
        routes=ROUTES, baseline_route='old_layer', targets=TARGETS, expected_outputs=678,
        frozen_inputs=frozen, retained_stylespace_channels=previous['retained_stylespace_channels'],
        quality_screen=previous['quality_screen'], generator_training=False, age_head_training=False,
        unseen_reserve_photos_read=0,
        protocol=[
            'Same492 eligible GAN training references, actual407 sampled sources, same1200 source/target pairs as preceding study.',
            'All four arms start from the identical old controller and identical rank4 conditional basis; same optimizer, identity budget, attribute retention and non-age losses.',
            'Anchor factor changes reconstructed and original source ages supplied to the editor: old FairFace or fixed continuous head.',
            'Supervision factor changes age head, binning and Gaussian target width:9 FairFace centers sigma7 versus91 continuous centers sigma3. Both truncate adult target mass below18 and penalize predicted child probability.',
            'FairFace comparison is a controlled supervision-package replacement within the new recipe, not a verbatim repeat of the old training recipe.',
            'Evaluate final1200-step checkpoint only. No checkpoint selection on validation, no output retrieval, no new portraits.',
            'Old baseline and previous direction outputs must match frozen prior results; repeat LDL-anchor/LDL-loss arm checks reproducibility.',
            'Same preregistered numerical and native visual gates as previous study; no automatic promotion.'],
        limitations=previous['limitations']+[
            'Four arms identify anchor and supervision-package effects conditional on this small editor, fixed features and training schedule; not all possible age models.',
            'SFace participates in source exclusion but not training losses; MiVOLO is used only after generation.',
            'Ten evaluation portraits previously called controller validation have now been repeatedly inspected; treat them as reused development/regression evidence, not fresh confirmation.']))
    print(run, flush=True)


def worker(run):
    exp = validate(run)
    started = time.monotonic()
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F
    import timm
    import lpips
    from e4e_age_controller import MonotoneAgeController, edit_e4e_latent
    from e4e_conditional_editor import ContinuousAgeHead, ConditionalAgeEditor
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION') != '1' or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated GPU is required')
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(run/'upstream'))
    from inference_only import InferenceOnly
    from stylespace import get_stylespace_from_w
    from models.psp.encoders.model_irse import Backbone
    paths = ROOT/'deployment/gan-models/stylefeatureeditor'
    model = InferenceOnly(paths/'sfe_editor_light.pt', paths/'e4e_ffhq_encode.pt', paths/'stylegan2-ffhq-config-f.pt')
    age = torch.load(run/'upstream/age.pt', map_location='cuda', weights_only=False).reshape(1,1,512).expand(1,18,512).clone()
    glasses = torch.from_numpy(np.load(run/'upstream/eyeglasses.npy', allow_pickle=False)).reshape(1,18,512).cuda()
    direction = age-(age*glasses).sum()/glasses.square().sum()*glasses
    direction *= age.norm()/direction.norm()

    class Attributes(nn.Module):
        def __init__(self):
            super().__init__()
            self.b = timm.create_model('convnext_tiny.fb_in22k_ft_in1k', pretrained=False, num_classes=0)
            self.race = nn.Linear(self.b.num_features,7)
            self.gender = nn.Linear(self.b.num_features,2)
            self.age = nn.Linear(self.b.num_features,9)

        def features(self,x):
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
            std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            return self.b((F.interpolate((x+1)/2,(224,224),mode='bilinear',align_corners=False)-mean)/std)

    attr = Attributes().cuda()
    attr.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt', map_location='cpu', weights_only=True), strict=True)
    identity = Backbone(input_size=112,num_layers=50,drop_ratio=.6,mode='ir_se').cuda()
    identity.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/irse50/model_ir_se50.pth', map_location='cpu', weights_only=True), strict=True)
    perceptual = lpips.LPIPS(net='alex',verbose=False).cuda()
    old = MonotoneAgeController(3).cuda()
    old.load_state_dict(torch.load(run/'layer_controller.pt', map_location='cpu', weights_only=True)['state_dict'])
    head = ContinuousAgeHead().cuda()
    head.load_state_dict(torch.load(run/'continuous_age_head.pt', map_location='cpu', weights_only=True)['state_dict'])
    prior = ConditionalAgeEditor(True).cuda()
    prior.load_state_dict(torch.load(run/'prior_direction.pt', map_location='cpu', weights_only=True)['state_dict'])
    frozen_nets = [('e4e',model),('attr',attr),('id',identity),('lpips',perceptual),('old',old),('head',head),('prior',prior)]
    for _,net in frozen_nets:
        net.eval().requires_grad_(False)
    centers = torch.arange(91,device='cuda').float()
    fair_centers = centers.new_tensor([1,6,15,25,35,45,55,65,75.])

    def fingerprint():
        h=hashlib.sha256()
        for prefix,net in frozen_nets:
            for key,value in net.state_dict().items():
                h.update((prefix+key).encode())
                h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    frozen = fingerprint()
    def idfeat(x):
        return identity(F.adaptive_avg_pool2d(x[:,:,35:223,32:220],(112,112)))

    @torch.no_grad()
    def invert(row):
        rgb=np.array(Image.open(row['reference_path']).convert('RGB'),copy=True)
        if rgb.shape != (1024,1024,3):
            raise ValueError('Expected native1024 input')
        x=torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/127.5-1
        w=model.e4e_encoder(F.interpolate(x,(256,256),mode='bilinear',align_corners=False))+model.latent_avg
        y,_=model.decoder([w],input_is_latent=True,randomize_noise=False)
        reference=F.interpolate(x,(256,256),mode='area')
        small=F.interpolate(y,(256,256),mode='area')
        original=attr.features(reference)
        recon=attr.features(small)
        refid=idfeat(reference)
        return dict(w=w,ref=reference,recon=small,id=refid,
            reconstruction_id_error=float(1-(refid*idfeat(small)).sum()),
            source_age=float(head(recon).softmax(1)@centers),original_age=float(head(original).softmax(1)@centers),
            fair_source=float(attr.age(recon).softmax(1)@fair_centers),fair_original=float(attr.age(original).softmax(1)@fair_centers),
            race=attr.race(recon).softmax(1),gender=attr.gender(recon).softmax(1),styles=get_stylespace_from_w(w,model.decoder)[0])

    def move(inv,device):
        return {k:(v.to(device) if torch.is_tensor(v) else [x.to(device) for x in v] if isinstance(v,list) else v) for k,v in inv.items()}

    def anchor(inv,kind):
        return (inv['fair_source'],inv['fair_original']) if kind=='fair' else (inv['source_age'],inv['original_age'])

    channels=exp['retained_stylespace_channels']
    def decode(inv,targets,editor,kind='fair',retain=True):
        source,original=anchor(inv,kind)
        if editor is None:
            layers,controls=old(inv['w'],source,original,targets)
            latent=edit_e4e_latent(inv['w'],layers,direction,glasses)
        else:
            latent,controls=editor(inv['w'],source,original,targets,direction,glasses)
        if retain:
            styles,rgb=get_stylespace_from_w(latent,model.decoder)
            for layer,channel in channels:
                styles[layer]=styles[layer].clone()
                styles[layer][:,channel]=inv['styles'][layer][:,channel].expand(len(targets))
            y,_=model.decoder((styles,rgb),is_stylespace=True,input_is_latent=True,randomize_noise=False)
        else:
            y,_=model.decoder([latent],input_is_latent=True,randomize_noise=False)
        return y,controls

    def pixels(y):
        if y.shape!=(1,3,1024,1024) or not torch.isfinite(y).all():
            raise ValueError('Invalid1024 output')
        return ((y[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()

    # Paired initialization is checked separately for each anchor. Anchor
    # changes intentionally need not produce the same initial edited image.
    preflight=[]
    with torch.no_grad():
        inv=invert(json.loads((run/'selection.json').read_text())[0])
        base,_=model.decoder([inv['w']],input_is_latent=True,randomize_noise=False)
        name=json.loads((run/'selection.json').read_text())[0]['name']
        for label,editor,kind,previous_route in [('old_layer',None,'fair','old_layer'),('prior_direction',prior,'ldl','ldl_direction')]:
            result,_=decode(inv,[40],editor,kind,retain=editor is not None)
            diff=np.abs(pixels(result).astype(float)-np.array(Image.open(PREVIOUS/'evaluation'/name/(previous_route+'_40.png'))).astype(float))
            if diff.max()>8 or diff.mean()>.1:
                raise ValueError('Pre-training baseline parity failed')
            preflight.append(dict(route=label,baseline_maximum=float(diff.max()),baseline_mean=float(diff.mean())))
        for kind in ['fair','ldl']:
            torch.manual_seed(SEED)
            a=ConditionalAgeEditor(True).cuda()
            a.control.load_state_dict(old.state_dict())
            torch.manual_seed(SEED)
            b=ConditionalAgeEditor(True).cuda()
            b.control.load_state_dict(old.state_dict())
            first,_=decode(inv,[20,75],a,kind)
            second,_=decode(inv,[20,75],b,kind)
            same,_=decode(inv,[anchor(inv,kind)[0]],a,kind)
            exact=torch.equal(first,second)
            zero=torch.equal(same,base)
            if not exact or not zero:
                raise ValueError('Paired initialization or zero edit mismatch')
            preflight.append(dict(anchor=kind,paired_output_exact=exact,zero_anchor_exact=zero))
        del a,b,first,second,same
    write_json(run/'preflight.json',preflight)
    train=json.loads((run/'data/train.json').read_text())
    sequence=json.loads((run/'training-sequence.json').read_text())
    if len(sequence)!=1200 or any(not 0<=x['index']<len(train) for x in sequence):
        raise ValueError('Invalid fixed training sequence')
    write_json(run/'sampling-audit.json',dict(updates_per_arm=len(sequence),unique_sources_per_arm=len({x['index'] for x in sequence}),
        all_four_sequences_identical=True,sequence_sha256=sha256(run/'training-sequence.json')))
    cache=[]
    for i,row in enumerate(train):
        cache.append(move(invert(row),'cpu'))
        if (i+1)%100==0:
            print('CACHE',i+1,flush=True)
    models={};training={}
    for route,(kind,supervisor) in ARMS.items():
        torch.manual_seed(SEED)
        editor=ConditionalAgeEditor(True).cuda()
        editor.control.load_state_dict(old.state_dict())
        editor.train()
        optimizer=torch.optim.Adam(editor.parameters(),lr=2e-4,betas=(.9,.99))
        log=[];t0=time.monotonic()
        for step,item in enumerate(sequence):
            inv=move(cache[item['index']],'cuda')
            targets=inv['w'].new_tensor(item['targets'])
            optimizer.zero_grad(set_to_none=True)
            y,controls=decode(inv,item['targets'],editor,kind)
            small=F.interpolate(y,(256,256),mode='area');feat=attr.features(small)
            logits=head(feat) if supervisor=='ldl' else attr.age(feat)
            support=centers if supervisor=='ldl' else fair_centers
            sigma=3 if supervisor=='ldl' else 7
            goal=torch.softmax((-.5*((support[None]-targets[:,None])/sigma)**2).masked_fill(support[None]<18,-100),1)
            prob=logits.softmax(1);pred=prob@support
            age_loss=F.kl_div(logits.log_softmax(1),goal,reduction='batchmean')
            expectation=F.smooth_l1_loss(pred/20,targets/20)
            iderror=1-(idfeat(small)*inv['id']).sum(1)
            ident=iderror.mean();budget=F.relu(iderror-inv['reconstruction_id_error']-.08).mean()
            lp=perceptual(small,inv['recon'].expand_as(small)).mean()
            child=prob[:,support<18].sum(1).mean()
            gd=F.kl_div(attr.gender(feat).log_softmax(1),inv['gender'].expand(2,-1),reduction='batchmean')
            rd=F.kl_div(attr.race(feat).log_softmax(1),inv['race'].expand(2,-1),reduction='batchmean')
            ordinal=F.relu(.5*(targets[1]-targets[0])-(pred[1]-pred[0]))/20
            residual=controls['residual'].square().mean()
            slope=(controls['slopes']/.1).log().square().mean()
            loss=age_loss+.5*expectation+2*ident+8*budget+.2*lp+.25*gd+.125*rd+.2*ordinal+child+.02*residual+.01*slope
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite objective')
            loss.backward()
            grads=[p.grad for p in editor.parameters() if p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):
                raise ValueError('Invalid editor gradient')
            if step==0:
                if any(p.grad is not None for _,net in frozen_nets for p in net.parameters()):
                    raise ValueError('Frozen network acquired gradients')
                magnitude=sum(float(g.abs().sum()) for g in grads)
                if magnitude<=0:
                    raise ValueError('No editor gradient')
                write_json(run/(route+'-backward.json'),dict(finite=True,gradient_abs_sum=magnitude,frozen_gradients=False))
            torch.nn.utils.clip_grad_norm_(editor.parameters(),5)
            optimizer.step()
            if step==0 or (step+1)%100==0:
                row=dict(step=step+1,seconds=time.monotonic()-t0,targets=item['targets'],loss=float(loss),age=float(age_loss),identity=float(ident),
                         identity_budget=float(budget),child_probability=float(child),predicted_ages=pred.detach().cpu().tolist(),residual=float(residual))
                log.append(row);write_json(run/(route+'-log.json'),log);print('TRAIN',route,row,flush=True)
        editor.eval();models[route]=editor
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in editor.state_dict().items()},anchor=kind,supervision=supervisor,
                        schema=1,steps=1200,experiment_sha256=sha256(run/'experiment.json')),run/(route+'.pt'))
        training[route]=dict(seconds=time.monotonic()-t0,steps=1200,unique_sources=len({x['index'] for x in sequence}),parameters=sum(p.numel() for p in editor.parameters()))
    # Repeated LDL/LDL is a reproducibility control, not another independent
    # success. Floating-point diagnostics are saved even if it differs.
    repeated=models['ldl_anchor_ldl'].state_dict();prior_state=prior.state_dict()
    repeat_delta={k:float((v-prior_state[k]).abs().max()) for k,v in repeated.items()}
    write_json(run/'repeat-weights.json',dict(all_exact=all(v==0 for v in repeat_delta.values()),parameter_maximum_differences=repeat_delta))
    out=run/'evaluation';out.mkdir(exist_ok=False)
    records=json.loads((run/'selection.json').read_text())
    report=dict(records=records,routes=ROUTES,baseline_route='old_layer',outputs=[],training=training,source_ages={})
    protected=[];parity=[]
    with torch.no_grad():
        for row in records:
            name=row['name'];folder=out/name;folder.mkdir()
            shutil.copy2(row['reference_path'],folder/'reference.png')
            inv=invert(row)
            reconstruction,_=model.decoder([inv['w']],input_is_latent=True,randomize_noise=False)
            rgb=pixels(reconstruction);Image.fromarray(rgb).save(folder/'reconstruction.png')
            report['source_ages'][name]={k:inv[k] for k in ['source_age','original_age','fair_source','fair_original']}
            targets=TARGETS if row['evaluation_split']=='known_development' else [20,40,60,75]
            for route in ROUTES:
                editor=prior if route=='prior_direction' else models.get(route)
                kind='ldl' if route=='prior_direction' else ARMS[route][0] if route in ARMS else 'fair'
                for condition,target in [('same',anchor(inv,kind)[0])]+[(str(t),t) for t in targets]:
                    torch.cuda.synchronize();t0=time.monotonic()
                    y,controls=decode(inv,[target],editor,kind,retain=route!='old_layer')
                    torch.cuda.synchronize();seconds=time.monotonic()-t0
                    result=pixels(y);path=folder/(route+'_'+condition+'.png');Image.fromarray(result).save(path)
                    if condition=='same':
                        equal=np.array_equal(result,rgb);protected.append(dict(name=name,route=route,exact=equal))
                        if not equal:raise ValueError('Same-anchor output changed')
                    if route in ['old_layer','prior_direction']:
                        previous_route='old_layer' if route=='old_layer' else 'ldl_direction'
                        previous=np.array(Image.open(PREVIOUS/'evaluation'/name/(previous_route+'_'+condition+'.png')))
                        diff=np.abs(previous.astype(float)-result.astype(float))
                        parity.append(dict(name=name,route=route,condition=condition,maximum=float(diff.max()),mean=float(diff.mean())))
                        if diff.max()>8 or diff.mean()>.1:raise ValueError('Prior baseline mismatch')
                    feat=attr.features(F.interpolate(y,(256,256),mode='area'));p=head(feat).softmax(1)
                    report['outputs'].append(dict(name=name,kind='real',split=row['evaluation_split'],route=route,condition=condition,target=target,
                        source_age=anchor(inv,kind)[0],original_source_age=anchor(inv,kind)[1],native=str(path.relative_to(out)),sha256=sha256(path),
                        seconds=seconds,coefficients=controls['coefficients'].cpu().tolist(),training_head_age=float(p@centers),training_head_child_probability=float(p[:,:18].sum())))
            write_json(out/'report.partial.json',report);print('EVAL',name,len(report['outputs']),flush=True)
    after=fingerprint()
    write_json(run/'frozen-verification.json',dict(before=frozen,after=after,equal=frozen==after))
    write_json(run/'protected.json',dict(checks=protected,exact=all(x['exact'] for x in protected)))
    write_json(run/'parity.json',parity)
    if frozen!=after or len(report['outputs'])!=exp['expected_outputs']:
        raise ValueError('Frozen model or output count failed')
    report.update(total_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated())
    write_json(run/'device.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),device_count=1))
    write_json(out/'report.json',report);(run/'DONE').write_text('ok\n')
    print('ANCHOR_ABLATION_DONE',report['total_seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','submit','worker'])
    parser.add_argument('run',type=Path,nargs='?')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.run is None:parser.error('run required')
    elif args.action=='submit':submit(args.run.resolve())
    else:worker(args.run.resolve())
