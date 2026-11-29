"""Paired e4e study: real-photo age supervision and a bounded edit direction.

AAF trains an age-recognition head only. GAN inputs are the previous492 native
references. Fixed final weights, the same19 evaluation portraits, and no gallery
publication are used. Existing models and previous run files remain untouched.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import zipfile

from e4e_controller_study import ROOT,sha256,write_json,validate,submit,TARGETS

PARENT=ROOT/'deployment/training-runs/e4e-monotone-controller-20261129-043909'
AAF=ROOT/'deployment/asia-adaptation/20261129-aaf-age-head-v2'
ROUTES=['old_layer','old_layer_attributes','ldl_layers','ldl_direction']
SEED=20261129


def pack_age_cache(directory):
    """CPU-only packing of already-QC'd bytes; no training admission."""
    archive=directory/'age-inputs-qc.zip'
    if archive.exists():raise ValueError('Preserving existing image pack')
    paths=sorted((directory/'images').glob('*.png'))
    def read(path):return 'aaf_'+path.stem+'.png',path.read_bytes()
    with zipfile.ZipFile(archive.with_suffix('.part'),'w',compression=zipfile.ZIP_STORED) as z:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name,data in pool.map(read,paths):z.writestr(name,data)
    archive.with_suffix('.part').replace(archive)
    write_json(directory/'pack-manifest.json',dict(images=len(paths),bytes=archive.stat().st_size,sha256=sha256(archive),
        note='All QC image bytes, including later-quarantined records. Only final split manifests admit age-head inputs. Private AAF data; never redistribute.'))
    print('AGE_CACHE_PACKED',archive,len(paths),flush=True)


def prepare(steps):
    if not 1<=steps<=2400:raise ValueError('Bounded pilot:1..2400 updates per arm')
    if not (AAF/'DONE').exists():raise ValueError('AAF exclusion audit must finish first')
    data=json.loads((AAF/'audit.json').read_text())
    if data['split']['train']['images']<1000 or data['split']['train']['under18']<100 or data['split']['train']['age65plus']<100:
        raise ValueError('Insufficient age-supervision coverage after exclusion')
    run=ROOT/'deployment/training-runs'/('e4e-supervised-direction-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True,exist_ok=False)
    shutil.copytree(PARENT/'upstream',run/'upstream',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(PARENT/'data',run/'data')
    for name in ['selection.json','model-specs.json','layer_controller.pt']:shutil.copy2(PARENT/name,run/name)
    for name in ['e4e_supervision_study.py','e4e_controller_study.py','run_e4e_supervision.sh']:
        shutil.copy2(Path(__file__).with_name(name),run/'source'/name)
    for name in ['e4e_age_controller.py','e4e_conditional_editor.py']:shutil.copy2(ROOT/'integration'/name,run/'source'/name)
    frozen={}
    previous=json.loads((PARENT/'experiment.json').read_text())
    for path,digest in previous['frozen_inputs'].items():
        if '/source/' not in path and '/upstream/' not in path:frozen[path]=digest
    for folder in ['source','upstream','data']:
        for f in (run/folder).rglob('*'):
            if f.is_file():frozen[str(f)]=sha256(f)
    for name in ['audit.json','train.json','val.json','DONE']:frozen[str(AAF/name)]=sha256(AAF/name)
    # GPFS metadata latency dominates thousands of small opens on a GPU node.
    # Verify and pack the unchanged PNG bytes once on CPU; the worker checks
    # the whole ZIP and every member digest while extracting its features.
    age_rows=[r for split in ['train','val'] for r in json.loads((AAF/(split+'.json')).read_text())]
    def read_age(row):
        data=Path(row['image_path']).read_bytes()
        import hashlib
        if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Changed age input')
        return row['name']+'.png',data
    cached=AAF.parent/'20261129-aaf-age-head/age-inputs-qc.zip'
    if cached.exists() and (cached.parent/'pack-manifest.json').exists():
        pack=json.loads((cached.parent/'pack-manifest.json').read_text())
        if sha256(cached)!=pack['sha256']:raise ValueError('Changed cached image pack')
        shutil.copyfile(cached,run/'age-inputs.zip')
    else:
        with zipfile.ZipFile(run/'age-inputs.zip','w',compression=zipfile.ZIP_STORED) as archive:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for name,data in pool.map(read_age,age_rows):archive.writestr(name,data)
    frozen[str(run/'age-inputs.zip')]=sha256(run/'age-inputs.zip')
    for name in ['selection.json','model-specs.json','layer_controller.pt']:frozen[str(run/name)]=sha256(run/name)
    write_json(run/'experiment.json',dict(profile='e4e_real_photo_supervision_and_direction',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        worker_launcher='run_e4e_supervision.sh',parent=PARENT.name,seed=SEED,steps_per_arm=steps,age_head_epochs=40,
        routes=ROUTES,baseline_route='old_layer',targets=TARGETS,expected_outputs=452,frozen_inputs=frozen,
        age_data=data,gan_training_references=492,generator_training=False,unseen_reserve_photos_read=0,
        retained_stylespace_channels=[[1,97],[1,175],[2,120],[2,288],[6,421],[8,237]],
        quality_screen=dict(primary='Controller-validation publisher50+ sources to20/40; independent MiVOLO and SFace diagnostics',
            primary_age_mae_improvement_min=1,identity_drop_max=.02,high_target_age_mae_increase_max=1,
            high_target_span_ratio_min=.9,all_target_age_mae_increase_max=.5,face_failure_increase_max=0,
            native_adult_stage_and_original_attributes_required=True,automatic_promotion=False),
        protocol=['Same previous492 train /121 validation and19 predeclared evaluation portraits; no new result-selected people.',
            'AAF2..80 trains only a91-class LDL age head on frozen FairFace ConvNeXt features, combined with real FFHQ interval labels. No AAF pixels reconstruct or train GANs.',
            'Age head final epoch40 only; publisher validation is scored after training, not used to pick a checkpoint. Age label uncertainty is explicit.',
            'Gate before controller fitting: AAF validation MAE improves>=.5 over FairFace,65+ no worse than+.5, adult-as-child rate<=10%.',
            'Both new edit arms start at the identical prior layer controller, share sequence/losses/updates/attribute retention. Only second adds a bounded rank4/group source-target correction.',
            'Four evaluation routes separate old control, sparse source-attribute retention, and the two trained arms. No pixel blending or SFE features.',
            'Warm control exact, gradient separation, frozen fingerprint, baseline parity and raw1024 PNG counts are checked.',
            'No automatic gallery or live promotion. MiVOLO and SFace remain unused in age/controller losses or output retrieval. SFace was used for conservative data exclusion.'],
        limitations=['AAF publisher labels are not verified chronological ages, and low-resolution/age-label domain shifts remain.',
            '41 reserve images remain unopened. AAF-vs-reserve cross-dataset identity exclusion cannot be verified from existing metadata; no future identity-blind claim without audit.',
            'Source W+ inversion, fixed generator prior, sparse attribute channels and a frozen feature extractor can remain limiting.',
            'Positive layer coefficients do not guarantee age monotonicity after an additional conditional direction.']))
    print(run,flush=True)


def worker(run):
    exp=validate(run);started=time.monotonic()
    import hashlib
    import io
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F
    import timm
    import lpips
    from e4e_age_controller import MonotoneAgeController,edit_e4e_latent
    from e4e_conditional_editor import ContinuousAgeHead,ConditionalAgeEditor
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION')!='1' or torch.cuda.device_count()!=1:raise ValueError('One allocated GPU required')
    torch.set_num_threads(4);torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    sys.path.insert(0,str(run/'upstream'))
    from inference_only import InferenceOnly
    from stylespace import get_stylespace_from_w
    from models.psp.encoders.model_irse import Backbone
    paths=ROOT/'deployment/gan-models/stylefeatureeditor'
    model=InferenceOnly(paths/'sfe_editor_light.pt',paths/'e4e_ffhq_encode.pt',paths/'stylegan2-ffhq-config-f.pt')
    age=torch.load(run/'upstream/age.pt',map_location='cuda',weights_only=False).reshape(1,1,512).expand(1,18,512).clone()
    glasses=torch.from_numpy(np.load(run/'upstream/eyeglasses.npy',allow_pickle=False)).reshape(1,18,512).cuda()
    direction=age-(age*glasses).sum()/glasses.square().sum()*glasses;direction*=age.norm()/direction.norm()
    class Attributes(nn.Module):
        def __init__(self):
            super().__init__();self.b=timm.create_model('convnext_tiny.fb_in22k_ft_in1k',pretrained=False,num_classes=0)
            self.race=nn.Linear(self.b.num_features,7);self.gender=nn.Linear(self.b.num_features,2);self.age=nn.Linear(self.b.num_features,9)
        def features(self,x):
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            return self.b((F.interpolate((x+1)/2,(224,224),mode='bilinear',align_corners=False)-mean)/std)
    attr=Attributes().cuda();attr.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt',map_location='cpu',weights_only=True),strict=True)
    identity=Backbone(input_size=112,num_layers=50,drop_ratio=.6,mode='ir_se').cuda()
    identity.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/irse50/model_ir_se50.pth',map_location='cpu',weights_only=True),strict=True)
    perceptual=lpips.LPIPS(net='alex',verbose=False).cuda()
    for net in [attr,identity,perceptual]:net.eval().requires_grad_(False)
    old=MonotoneAgeController(3).cuda();old.load_state_dict(torch.load(run/'layer_controller.pt',map_location='cpu',weights_only=True)['state_dict']);old.eval().requires_grad_(False)
    centers=torch.arange(91,device='cuda').float();fair_centers=centers.new_tensor([1,6,15,25,35,45,55,65,75.])
    age_archive=zipfile.ZipFile(run/'age-inputs.zip')
    def image(row):
        if row['name'].startswith('aaf_'):
            data=age_archive.read(row['name']+'.png')
            if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Changed packed age image')
            path=io.BytesIO(data)
        else:path=Path(row.get('reference_path',row.get('image_path')))
        rgb=np.array(Image.open(path).convert('RGB'),copy=True)
        return torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/127.5-1
    def distribution(row):
        if 'publisher_age' in row:return torch.softmax(-.5*((centers-row['publisher_age'])/3)**2,0)
        lo,hi=row['age_interval'];value=((centers>=lo)&(centers<=min(hi,90))).float()
        return value/value.sum()
    @torch.no_grad()
    def extract(records,augment=False):
        features=[];goals=[];oldages=[];labels=[]
        for i in range(0,len(records),32):
            batch=records[i:i+32];x=torch.cat([F.interpolate(image(r),(256,256),mode='area') for r in batch])
            feat=attr.features(x);features.append(feat);goals.extend(distribution(r) for r in batch)
            labels.extend(r.get('publisher_age',sum(r['age_interval'])/2 if 'age_interval' in r else 0) for r in batch)
            oldages.extend((attr.age(feat).softmax(1)@fair_centers).tolist())
            if augment:
                features.append(attr.features(x.flip(-1)[:,:,4:-4,4:-4]));goals.extend(distribution(r) for r in batch)
            if (i//32)%40==0:print('AGE_FEATURES',i,'/',len(records),flush=True)
        return torch.cat(features),torch.stack(goals),oldages,labels
    train=json.loads((run/'data/train.json').read_text());validation=json.loads((run/'data/validation.json').read_text())
    aaftrain=json.loads((AAF/'train.json').read_text());aafval=json.loads((AAF/'val.json').read_text())
    ax,ay,_,_=extract(aaftrain,True);fx,fy,_,_=extract(train,True)
    vx,vy,old_val,labels=extract(aafval);hx,hy,old_native,_=extract(validation)
    head=ContinuousAgeHead().cuda();optimizer=torch.optim.AdamW(head.parameters(),lr=4e-4,weight_decay=.02)
    # Equal coarse age-bin sampling within each domain;30% native photos.
    abin=(ay@centers/10).long().clamp(0,8);fbin=(fy@centers/10).long().clamp(0,8)
    aw=1/abin.bincount(minlength=9).clamp(min=1)[abin].float();fw=1/fbin.bincount(minlength=9).clamp(min=1)[fbin].float()
    t0=time.monotonic();head_log=[]
    for epoch in range(1,41):
        head.train();values=[]
        for _ in range(max(1,len(ax)//180)):
            ai=torch.multinomial(aw,180,replacement=True);fi=torch.multinomial(fw,76,replacement=True)
            x=torch.cat([ax[ai],fx[fi]]);goal=torch.cat([ay[ai],fy[fi]])
            logits=head(x);pred=logits.softmax(1)@centers
            loss=F.kl_div(logits.log_softmax(1),goal,reduction='batchmean')+.5*F.smooth_l1_loss(pred/10,(goal@centers)/10)
            if not torch.isfinite(loss):raise ValueError('Nonfinite age-head fit')
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();values.append(float(loss))
        if epoch==1 or epoch%10==0:
            row=dict(epoch=epoch,loss=float(np.mean(values)),seconds=time.monotonic()-t0);head_log.append(row);write_json(run/'age-head-log.json',head_log);print('AGE_HEAD',row,flush=True)
    head.eval().requires_grad_(False);head.zero_grad(set_to_none=True)
    with torch.no_grad():
        probability=head(vx).softmax(1);pred=probability@centers;truth=pred.new_tensor(labels);baseline=pred.new_tensor(old_val)
        younger=truth<18;adult=truth>=20;older=truth>=65
        mae=float((pred-truth).abs().mean());fair_mae=float((baseline-truth).abs().mean())
        older_mae=float((pred[older]-truth[older]).abs().mean());older_fair=float((baseline[older]-truth[older]).abs().mean())
        child_rate=float((pred[adult]<18).float().mean())
        native_pred=head(hx).softmax(1)@centers;lo=pred.new_tensor([r['age_interval'][0] for r in validation]);hi=pred.new_tensor([r['age_interval'][1] for r in validation])
        interval=lambda v:float((lo-v).clamp(min=0).add((v-hi).clamp(min=0)).mean())
        age_report=dict(train_aaf=len(aaftrain),train_native=len(train),aaf_validation=len(aafval),native_validation=len(validation),
            epochs=40,selection='fixed_final_epoch',aaf_mae=mae,aaf_fairface_mae=fair_mae,older65_mae=older_mae,older65_fairface_mae=older_fair,
            adult_as_child_rate=child_rate,native_interval_mae=interval(native_pred),native_fairface_interval_mae=interval(pred.new_tensor(old_native)),
            child_validation_count=int(younger.sum()),child_mae=float((pred[younger]-truth[younger]).abs().mean()),child_fairface_mae=float((baseline[younger]-truth[younger]).abs().mean()),
            validation_ages=[dict(name=r['name'],age=float(v),fairface=o,interval=r['age_interval']) for r,v,o in zip(validation,native_pred,old_native)],seconds=time.monotonic()-t0)
        write_json(run/'age-head-aaf-validation-local.json',[dict(name=r['name'],publisher_age=r['publisher_age'],prediction=float(v),fairface=o) for r,v,o in zip(aafval,pred,old_val)])
    gate=fair_mae-mae>=.5 and older_mae<=older_fair+.5 and child_rate<=.10
    age_report['gate_passed']=gate;write_json(run/'age-head-report.json',age_report)
    torch.save(dict(state_dict={k:v.cpu() for k,v in head.state_dict().items()},centers=list(range(91)),schema=1,source='AAF labels + real native FFHQ intervals; not chronological truth'),run/'continuous_age_head.pt')
    print('AGE_HEAD_GATE',gate,mae,fair_mae,older_mae,older_fair,child_rate,flush=True)
    if not gate:
        (run/'STOPPED_AGE_GATE').write_text('Supervisor failed preregistered real-photo criteria; no controller training or promotion\n');return
    del ax,ay,fx,fy,vx,vy,hx,hy
    def idfeat(x):return identity(F.adaptive_avg_pool2d(x[:,:,35:223,32:220],(112,112)))
    def fingerprint():
        h=hashlib.sha256()
        for prefix,net in [('e4e',model),('attr',attr),('head',head),('id',identity),('lpips',perceptual),('old',old)]:
            for k,v in net.state_dict().items():h.update((prefix+k).encode());h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    frozen=fingerprint()
    @torch.no_grad()
    def invert(row):
        original_image=image(row)
        x=F.interpolate(original_image,(256,256),mode='bilinear',align_corners=False)
        reference=F.interpolate(original_image,(256,256),mode='area')
        w=model.e4e_encoder(x)+model.latent_avg;y,_=model.decoder([w],input_is_latent=True,randomize_noise=False)
        small=F.interpolate(y,(256,256),mode='area');original=attr.features(reference);recon=attr.features(small)
        refid=idfeat(reference);reconid=idfeat(small)
        return dict(w=w,ref=reference,recon=small,id=refid,reconstruction_id_error=float(1-(refid*reconid).sum()),
            source_age=float(head(recon).softmax(1)@centers),original_age=float(head(original).softmax(1)@centers),
            fair_source=float(attr.age(recon).softmax(1)@fair_centers),fair_original=float(attr.age(original).softmax(1)@fair_centers),
            race=attr.race(recon).softmax(1),gender=attr.gender(recon).softmax(1),styles=get_stylespace_from_w(w,model.decoder)[0])
    def move(v,device):
        return {k:(x.to(device) if torch.is_tensor(x) else [z.to(device) for z in x] if isinstance(x,list) else x) for k,x in v.items()}
    cache=[]
    for i,row in enumerate(train):
        cache.append(move(invert(row),'cpu'))
        if (i+1)%100==0:print('CACHE',i+1,flush=True)
    bins=defaultdict(list)
    for i,row in enumerate(train):bins[row['age_interval'][0]].append(i)
    rng=random.Random(SEED);sequence=[dict(index=rng.choice(bins[rng.choice(sorted(bins))]),targets=sorted(rng.sample(TARGETS,2))) for _ in range(exp['steps_per_arm'])]
    write_json(run/'training-sequence.json',sequence)
    write_json(run/'sampling-audit.json',dict(updates_per_arm=len(sequence),unique_sources_per_arm=len({r['index'] for r in sequence}),
        source_age_bin_updates=dict(Counter(str(train[r['index']]['age_interval']) for r in sequence)),target_counts=dict(Counter(str(t) for r in sequence for t in r['targets'])),
        identical_for_two_arms=True,identical_to_parent=sequence==json.loads((PARENT/'training-sequence.json').read_text())))
    channels=exp['retained_stylespace_channels'];models={};train_logs={};protected=[]
    def decode(inv,targets,editor=None,retain=True):
        if editor is None:
            layer,controls=old(inv['w'],inv['fair_source'],inv['fair_original'],targets);latent=edit_e4e_latent(inv['w'],layer,direction,glasses)
        else:latent,controls=editor(inv['w'],inv['source_age'],inv['original_age'],targets,direction,glasses)
        if retain:
            styles,rgb=get_stylespace_from_w(latent,model.decoder)
            for layer,channel in channels:
                # CopySlices keeps gradients for every other style entry.
                styles[layer]=styles[layer].clone();styles[layer][:,channel]=inv['styles'][layer][:,channel].expand(len(targets))
            y,_=model.decoder((styles,rgb),is_stylespace=True,input_is_latent=True,randomize_noise=False)
        else:y,_=model.decoder([latent],input_is_latent=True,randomize_noise=False)
        return y,controls
    # Fail on a reconstruction/runtime mismatch before spending training steps.
    with torch.no_grad():
        row=json.loads((run/'selection.json').read_text())[0];inv=invert(row)
        same,_=decode(inv,[inv['fair_source']],retain=True)
        base,_=model.decoder([inv['w']],input_is_latent=True,randomize_noise=False)
        if not torch.equal(same,base):raise ValueError('StyleSpace zero-control mismatch')
        forward,_=decode(inv,[40],retain=False)
        current=((forward[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()
        previous=np.array(Image.open(PARENT/'evaluation'/row['name']/'layer_controller_40.png'))
        diff=np.abs(current.astype(float)-previous.astype(float))
        if diff.max()>8 or diff.mean()>.1:raise ValueError('Pre-training old baseline mismatch')
        control=ConditionalAgeEditor(False).cuda();candidate=ConditionalAgeEditor(True).cuda()
        control.control.load_state_dict(old.state_dict());candidate.control.load_state_dict(old.state_dict())
        a,_=decode(inv,[20,75],control);b,_=decode(inv,[20,75],candidate)
        if not torch.equal(a,b):raise ValueError('Paired editor initial outputs differ')
        write_json(run/'preflight.json',dict(stylespace_zero_exact=True,old_baseline_maximum=float(diff.max()),old_baseline_mean=float(diff.mean()),paired_initial_outputs_exact=True))
        del control,candidate,a,b
    for route,learn in [('ldl_layers',False),('ldl_direction',True)]:
        torch.manual_seed(SEED);editor=ConditionalAgeEditor(learn).cuda();editor.control.load_state_dict(old.state_dict());editor.train()
        optimizer=torch.optim.Adam(editor.parameters(),lr=2e-4,betas=(.9,.99));t0=time.monotonic();log=[]
        for step,item in enumerate(sequence):
            inv=move(cache[item['index']],'cuda');targets=inv['w'].new_tensor(item['targets']);optimizer.zero_grad(set_to_none=True)
            y,controls=decode(inv,item['targets'],editor);small=F.interpolate(y,(256,256),mode='area');feat=attr.features(small);logits=head(feat)
            goal=torch.softmax((-.5*((centers[None]-targets[:,None])/3)**2).masked_fill(centers[None]<18,-100),1)
            prob=logits.softmax(1);pred=prob@centers
            age_loss=F.kl_div(logits.log_softmax(1),goal,reduction='batchmean');expectation=F.smooth_l1_loss(pred/20,targets/20)
            iderror=1-(idfeat(small)*inv['id']).sum(1);ident=iderror.mean();budget=F.relu(iderror-inv['reconstruction_id_error']-.08).mean()
            lp=perceptual(small,inv['recon'].expand_as(small)).mean();child=prob[:,:18].sum(1).mean()
            gd=F.kl_div(attr.gender(feat).log_softmax(1),inv['gender'].expand(2,-1),reduction='batchmean')
            rd=F.kl_div(attr.race(feat).log_softmax(1),inv['race'].expand(2,-1),reduction='batchmean')
            ordinal=F.relu(.5*(targets[1]-targets[0])-(pred[1]-pred[0]))/20
            residual=controls['residual'].square().mean();slope=(controls['slopes']/.1).log().square().mean()
            loss=age_loss+.5*expectation+2*ident+8*budget+.2*lp+.25*gd+.125*rd+.2*ordinal+child+.02*residual+.01*slope
            if not torch.isfinite(loss):raise ValueError('Nonfinite editor loss')
            loss.backward();grads=[p.grad for p in editor.parameters() if p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):raise ValueError('Invalid gradients')
            if step==0:
                if any(p.grad is not None for net in [model,attr,head,identity,perceptual,old] for p in net.parameters()):raise ValueError('Frozen network acquired gradients')
                write_json(run/(route+'-backward.json'),dict(finite=True,gradient_abs_sum=sum(float(g.abs().sum()) for g in grads),frozen_gradients=False))
            torch.nn.utils.clip_grad_norm_(editor.parameters(),5);optimizer.step()
            if step==0 or (step+1)%100==0:
                row=dict(step=step+1,seconds=time.monotonic()-t0,targets=item['targets'],loss=float(loss),age=float(age_loss),identity=float(ident),identity_budget=float(budget),child_probability=float(child),predicted_ages=pred.detach().cpu().tolist(),residual=float(residual))
                log.append(row);write_json(run/(route+'-log.json'),log);print('TRAIN',route,row,flush=True)
        editor.eval();models[route]=editor
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in editor.state_dict().items()},learn_direction=learn,schema=1,steps=exp['steps_per_arm'],experiment_sha256=sha256(run/'experiment.json')),run/(route+'.pt'))
        train_logs[route]=dict(seconds=time.monotonic()-t0,steps=exp['steps_per_arm'],unique_sources=len({x['index'] for x in sequence}),parameters=sum(p.numel() for p in editor.parameters()))
    out=run/'evaluation';out.mkdir();records=json.loads((run/'selection.json').read_text())
    report=dict(records=records,routes=ROUTES,baseline_route='old_layer',outputs=[],training=train_logs,source_ages={});parity=[]
    with torch.no_grad():
        for row in records:
            name=row['name'];folder=out/name;folder.mkdir();shutil.copy2(row['reference_path'],folder/'reference.png');inv=invert(row)
            reconstruction,_=model.decoder([inv['w']],input_is_latent=True,randomize_noise=False)
            def pixels(y):
                if y.shape!=(1,3,1024,1024) or not torch.isfinite(y).all():raise ValueError('Invalid1024 output')
                return ((y[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()
            rgb=pixels(reconstruction);Image.fromarray(rgb).save(folder/'reconstruction.png')
            report['source_ages'][name]={k:inv[k] for k in ['source_age','original_age','fair_source','fair_original']}
            targets=TARGETS if row['evaluation_split']=='known_development' else [20,40,60,75]
            for route in ROUTES:
                editor=models.get(route)
                for condition,target in [('same',inv['source_age'] if editor else inv['fair_source'])]+[(str(t),t) for t in targets]:
                    torch.cuda.synchronize();t0=time.monotonic()
                    y,controls=decode(inv,[target],editor,retain=route!='old_layer');torch.cuda.synchronize();seconds=time.monotonic()-t0
                    result=pixels(y);path=folder/(route+'_'+condition+'.png');Image.fromarray(result).save(path)
                    if condition=='same':
                        equal=np.array_equal(result,rgb);protected.append(dict(name=name,route=route,exact=equal))
                        if not equal:raise ValueError('Same-anchor output changed')
                    if route=='old_layer':
                        previous=np.array(Image.open(PARENT/'evaluation'/name/('layer_controller_'+condition+'.png')))
                        diff=np.abs(previous.astype(float)-result.astype(float));parity.append(dict(name=name,condition=condition,maximum=float(diff.max()),mean=float(diff.mean())))
                        if diff.max()>8 or diff.mean()>.1:raise ValueError('Old baseline mismatch')
                    feat=attr.features(F.interpolate(y,(256,256),mode='area'));p=head(feat).softmax(1)
                    report['outputs'].append(dict(name=name,kind='real',split=row['evaluation_split'],route=route,condition=condition,target=target,native=str(path.relative_to(out)),sha256=sha256(path),seconds=seconds,
                        source_age=inv['source_age'],original_source_age=inv['original_age'],coefficients=controls['coefficients'].cpu().tolist(),training_head_age=float(p@centers),training_head_child_probability=float(p[:,:18].sum())))
            write_json(out/'report.partial.json',report);print('EVAL',name,len(report['outputs']),flush=True)
    after=fingerprint();write_json(run/'frozen-verification.json',dict(before=frozen,after=after,equal=frozen==after))
    write_json(run/'protected.json',dict(checks=protected,exact=all(x['exact'] for x in protected)));write_json(run/'parity.json',parity)
    if frozen!=after or len(report['outputs'])!=exp['expected_outputs']:raise ValueError('Frozen model or output count failed')
    report.update(total_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated())
    write_json(run/'device.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),device_count=1))
    write_json(out/'report.json',report);(run/'DONE').write_text('ok\n');print('SUPERVISED_DIRECTION_DONE',report['total_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','pack','submit','worker']);p.add_argument('run',type=Path,nargs='?');p.add_argument('--steps',type=int,default=1200);a=p.parse_args()
    if a.action=='prepare':prepare(a.steps)
    elif a.run is None:p.error('run required')
    elif a.action=='pack':pack_age_cache(a.run.resolve())
    elif a.action=='submit':submit(a.run.resolve())
    else:worker(a.run.resolve())
