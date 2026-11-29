"""Matched source-feature attribute preservation on the frozen age controller."""
import argparse
from collections import Counter
import csv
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

PARENT = ROOT/'deployment/training-runs/e4e-front-capacity-20261129-072953'
CASES = ['ffhq_61580','ffhq_67140','ffhq_60764','ffhq_64376','ffhq_65817','ffhq_06532','ffhq_01974']
TARGETS = [20,40,60,75]
ROUTES = ['controller','feature_eyes64','feature_eyes_mouth64']


def prepare(mode='direct'):
    if mode not in ['direct','highpass','eyewear']:raise ValueError('Unknown feature intervention')
    routes={'direct':ROUTES,'highpass':['controller','feature_eyes_highpass64'],
            'eyewear':['controller','eyewear_latent_guard']}[mode]
    prefix={'direct':'e4e-feature-guard-','highpass':'e4e-feature-highpass-','eyewear':'e4e-eyewear-control-'}[mode]
    run = ROOT/'deployment/training-runs'/(prefix+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True,exist_ok=False)
    shutil.copytree(PARENT/'upstream',run/'upstream',ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['front_layer16.pt','continuous_age_head.pt','model-specs.json']:
        shutil.copy2(PARENT/name,run/name)
    for name in ['e4e_feature_guard_study.py','e4e_controller_study.py','run_e4e_feature_guard.sh']:
        shutil.copy2(Path(__file__).with_name(name),run/'source'/name)
    for name in ['e4e_feature_guard.py','e4e_age_controller.py','e4e_conditional_editor.py','e4e_front_editor.py']:
        shutil.copy2(ROOT/'integration'/name,run/'source'/name)
    if mode=='eyewear':shutil.copy2(ROOT/'integration/e4e_eyewear.py',run/'source/e4e_eyewear.py')
    lookup={r['name']:r for r in json.loads((PARENT/'selection.json').read_text())}
    write_json(run/'selection.json',[lookup[n] for n in CASES])
    frozen={}
    for folder in ['source','upstream']:
        for p in (run/folder).rglob('*'):
            if p.is_file():frozen[str(p)]=sha256(p)
    for name in ['front_layer16.pt','continuous_age_head.pt','model-specs.json','selection.json']:
        frozen[str(run/name)]=sha256(run/name)
    for name in CASES:
        row=lookup[name]
        if sha256(row['reference_path'])!=row['reference_sha256']:raise ValueError('Changed source')
        frozen[row['reference_path']]=row['reference_sha256']
        for condition in ['same']+list(map(str,TARGETS)):
            path=PARENT/'evaluation'/name/('front_layer16_'+condition+'.png');frozen[str(path)]=sha256(path)
    for spec in json.loads((run/'model-specs.json').read_text()):
        path=ROOT/'deployment/gan-models/stylefeatureeditor'/spec['name']
        if sha256(path)!=spec['sha256']:raise ValueError('Changed model')
        frozen[str(path)]=spec['sha256']
    p=ROOT/'deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt';frozen[str(p)]=sha256(p)
    eyewear_composition={}
    if mode=='eyewear':
        labels_path=ROOT/'deployment/data-research/20261113/ffhq_aging_labels.csv'
        labels={int(r['image_number']):r['glasses'] for r in csv.DictReader(labels_path.open())}
        frozen[str(labels_path)]=sha256(labels_path)
        data=ROOT/'deployment/training-runs/e4e-monotone-controller-20261129-043909/data'
        (run/'data').mkdir()
        for split in ['train','validation']:
            rows=json.loads((data/(split+'.json')).read_text())
            if split=='train' and set(CASES)&{r['name'] for r in rows}:raise ValueError('Evaluation source in eyewear training')
            for row in rows:
                value=labels[int(row['image_id'])]
                if value not in ['None','Normal']:raise ValueError('Unexpected glasses label; no silent relabeling')
                row['publisher_glasses']=value;row['glasses_label']=int(value=='Normal')
                if sha256(row['reference_path'])!=row['reference_sha256']:raise ValueError('Changed attribute training source')
                frozen[row['reference_path']]=row['reference_sha256']
            path=run/'data'/(split+'.json');write_json(path,rows);frozen[str(path)]=sha256(path)
            eyewear_composition[split]=dict(images=len(rows),strata={str(k):v for k,v in Counter((r['age_interval'][0],r['publisher_glasses']) for r in rows).items()})
    if mode=='highpass':
        direct=ROOT/'deployment/training-runs/e4e-feature-guard-20261129-134742'
        if not (direct/'DONE').exists():raise ValueError('Complete direct source-feature study first')
        for name in ['experiment.json','evaluation/report.json','assessment.json','feature-summary.json']:
            frozen[str(direct/name)]=sha256(direct/name)
    write_json(run/'experiment.json',dict(profile='e4e_source_gan_feature_guard',
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        worker_launcher='run_e4e_feature_guard.sh',frozen_inputs=frozen,
        routes=routes,baseline_route='controller',cases=CASES,targets=TARGETS,expected_outputs=len(CASES)*len(routes)*5,
        mode=mode,highpass_kernel=7 if mode=='highpass' else None,
        eyewear_composition=eyewear_composition if mode=='eyewear' else None,
        eyewear_classifier_steps=400 if mode=='eyewear' else None,
        eyewear_classifier_gate=dict(balanced_accuracy_min=.85,sensitivity_min=.8,specificity_min=.8) if mode=='eyewear' else None,
        generator_training=False,editor_training=False,per_image_fitting=False,reserve_images_read=0,
        retained_stylespace_channels=[[1,97],[1,175],[2,120],[2,288],[6,421],[8,237]],
        quality_screen=dict(age_mae_increase_max=.5,identity_drop_max=.02,high_response_retained_min=.9,
            source_glasses_visually_preserved_required=True,new_glasses_or_beard_not_increased=True,
            native_seams_and_texture_required=True,automatic_promotion=False),
        protocol=[
            'Seven repeatedly inspected development portraits including two existing-glasses controls65817/01974. Not a held-out evaluation.',
            'Same frozen front_layer16, source anchors, targets and six StyleSpace channels for all routes. No new fitted W+, training, source-pixel blending or restoration.',
            'Source tensor is feature9 of the zero-edit GAN reconstruction:1x512x64x64. It is inserted before128px upsampling through the existing upstream new_features interface.',
            'Fixed eye ROI y72:137/x38:218 in aligned256 coordinates, optional mouth y147:224/x65:191. Smoothstep8px edge, mask values0..1; same settings for every person.',
            'The rest of the generator and edited ToRGB skip paths stay active. Source feature retention can reduce valid aging or introduce seams; full age/identity and native review required.',
            'Disabled zero mask must exactly reproduce the controller, and same-anchor requests explicitly bypass edits. Baseline must match parent within maximum8/mean.1 pixel tolerance.',
            'Score all outputs with frozen MiVOLO/SFace only after generation. No output selection or automatic service promotion.'] ))
    if mode=='highpass':
        exp=json.loads((run/'experiment.json').read_text())
        exp['protocol'] += [
            'Use only eye ROI. Capture edited64px feature9, compute delta=source-edited and remove its7x7 local average. Inject edited+highpass(delta) through the same mask.',
            'This preserves finer source features while retaining the edited local low-frequency feature component. It does not isolate eyeglasses semantically or guarantee age preservation.',
            'Fixed kernel7, no per-person tuning or scan. Same numerical/attribute/seam protection as the direct-feature study. Compare direct-feature results separately, not as a new independent population.']
        write_json(run/'experiment.json',exp)
    if mode=='eyewear':
        exp=json.loads((run/'experiment.json').read_text())
        exp['profile']='e4e_source_glasses_classifier_and_boundary_control'
        exp['eyewear_head_training']=True
        exp['protocol'] = [exp['protocol'][0],exp['protocol'][5],exp['protocol'][6]]+[
            'Same frozen front_layer16, source anchors, targets and six StyleSpace channels. No GAN/editor training, free per-source W+ fit, feature/pixel copy or restoration.',
            'Train only a LayerNorm768/Linear64/LeakyReLU/Linear1 eye-patch classifier on existing492 sources;121 publisher-label validation, original controller identity/source split unchanged.',
            'FFHQ-Aging glasses None/Normal is direct supervision. Sample uniformly over the10 age-bin/eyewear strata to reduce age shortcuts, and use original/flip eye-crop features from frozen FairFace backbone.',
            '400 AdamW updates lr.002, batch64, weight_decay.01. Fixed final head; no validation-selected checkpoint. Gate balanced accuracy>=.85, sensitivity/specificity>=.8 before correction.',
            'Classify source pixels; no publisher source label is used at inference. Absolute source logit<1 bypasses correction. Otherwise retain the source binary attribute with signed output logit>=1.',
            'Only a coefficient along the official eyeglass W+ direction changes. Start0, check signed endpoint16,6 bisections; keep0 if unreachable. No age-score retrieval, source feature/pixel copy, free residual or demographic routing.',
            'Original source eye crop and generated eye crop use the identical y68:148/x28:228 aligned256 preprocessing. Classifier probabilities are not calibrated certainty.',
            'Same age/identity/span and native source-glasses/new-attributes requirements. Head validation is not proof of generated-domain attribute accuracy.']
        write_json(run/'experiment.json',exp)
    print(run,flush=True)


def worker(run):
    exp=validate(run);started=time.monotonic();routes=exp['routes']
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F
    import timm
    from e4e_feature_guard import decode_guarded,region_mask
    from e4e_front_editor import FrontStructureEditor
    from e4e_conditional_editor import ContinuousAgeHead
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION')!='1' or torch.cuda.device_count()!=1:raise ValueError('One allocated GPU required')
    torch.set_num_threads(4);torch.manual_seed(20261129)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    sys.path.insert(0,str(run/'upstream'))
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
            self.race=nn.Linear(self.b.num_features,7);self.gender=nn.Linear(self.b.num_features,2);self.age=nn.Linear(self.b.num_features,9)
        def features(self,x):
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            return self.b((F.interpolate((x+1)/2,(224,224),mode='bilinear',align_corners=False)-mean)/std)
    attr=Attributes().cuda();attr.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt',map_location='cpu',weights_only=True),strict=True)
    editor=FrontStructureEditor(8,16).cuda();editor.load_state_dict(torch.load(run/'front_layer16.pt',map_location='cpu',weights_only=True)['state_dict'])
    head=ContinuousAgeHead().cuda();head.load_state_dict(torch.load(run/'continuous_age_head.pt',map_location='cpu',weights_only=True)['state_dict'])
    nets=[('model',model),('attr',attr),('editor',editor),('head',head)]
    for _,net in nets:net.eval().requires_grad_(False)
    def fingerprint():
        h=hashlib.sha256()
        for prefix,net in nets:
            for key,value in net.state_dict().items():h.update((prefix+key).encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
        for value in [model.latent_avg,direction,glasses]:h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    before=fingerprint();centers=torch.arange(91,device='cuda').float();fair=centers.new_tensor([1,6,15,25,35,45,55,65,75.])
    eyewear=None
    if exp.get('mode')=='eyewear':
        from e4e_eyewear import EyewearHead,eye_features,correct_eyewear
        feature_cache={};labels={};split_rows={};cache_started=time.monotonic()
        for split in ['train','validation']:
            rows=json.loads((run/'data'/(split+'.json')).read_text());split_rows[split]=rows
            values=[]
            with torch.no_grad():
                for start in range(0,len(rows),16):
                    batch=rows[start:start+16]
                    rgb=np.stack([np.array(Image.open(r['reference_path']).convert('RGB'),copy=True) for r in batch])
                    x=torch.from_numpy(rgb).permute(0,3,1,2).cuda().float()/127.5-1
                    original_features=eye_features(attr,x)
                    if split=='train':values.append(torch.stack([original_features,eye_features(attr,x.flip(-1))],dim=1))
                    else:values.append(original_features)
            feature_cache[split]=torch.cat(values).detach()
            labels[split]=torch.tensor([r['glasses_label'] for r in rows],device='cuda').float()
        eyewear=EyewearHead().cuda().train()
        optimizer=torch.optim.AdamW(eyewear.parameters(),lr=.002,weight_decay=.01)
        train=split_rows['train'];counts=Counter((r['age_interval'][0],r['glasses_label']) for r in train)
        weights=torch.tensor([1/counts[r['age_interval'][0],r['glasses_label']] for r in train],device='cuda')
        log=[];gradients=[];fit_started=time.monotonic()
        for step in range(exp['eyewear_classifier_steps']):
            selected=torch.multinomial(weights,64,replacement=True)
            view=torch.randint(2,(64,),device='cuda')
            logits=eyewear(feature_cache['train'][selected,view]);loss=F.binary_cross_entropy_with_logits(logits,labels['train'][selected])
            optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=sum(p.grad.abs().sum() for p in eyewear.parameters() if p.grad is not None)
            if not torch.isfinite(loss) or not torch.isfinite(norm) or float(norm)<=0:raise ValueError('Invalid eyewear head gradient')
            gradients.append(float(norm));optimizer.step()
            if step%25==0 or step+1==exp['eyewear_classifier_steps']:log.append(dict(step=step+1,bce=float(loss),gradient_l1=float(norm)))
        fit_seconds=time.monotonic()-fit_started
        eyewear.eval().requires_grad_(False);optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():validation_logits=eyewear(feature_cache['validation']);predictions=validation_logits>=0
        def metrics(indices):
            truth=labels['validation'][indices].bool();pred=predictions[indices]
            tp=int((truth&pred).sum());tn=int((~truth&~pred).sum());fp=int((~truth&pred).sum());fn=int((truth&~pred).sum())
            sensitivity=tp/(tp+fn) if tp+fn else None;specificity=tn/(tn+fp) if tn+fp else None
            return dict(n=len(truth),tp=tp,tn=tn,fp=fp,fn=fn,sensitivity=sensitivity,specificity=specificity,
                balanced_accuracy=(sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None)
        overall=metrics(torch.arange(len(split_rows['validation']),device='cuda'))
        by_age={str(age):metrics(torch.tensor([i for i,r in enumerate(split_rows['validation']) if r['age_interval'][0]==age],device='cuda')) for age in [20,30,40,50,70]}
        gate=overall['balanced_accuracy']>=.85 and overall['sensitivity']>=.8 and overall['specificity']>=.8
        if fingerprint()!=before or any(p.grad is not None for _,net in nets for p in net.parameters()):raise ValueError('Classifier training changed a frozen model')
        torch.save(dict(state_dict={k:v.cpu() for k,v in eyewear.state_dict().items()},source='FFHQ-Aging None/Normal; original controller split',
            crop=dict(y=[68,148],x=[28,228]),steps=exp['eyewear_classifier_steps']),run/'eyewear_head.pt')
        write_json(run/'eyewear-training.json',dict(overall=overall,by_publisher_age_bin=by_age,gate_pass=gate,
            updates=exp['eyewear_classifier_steps'],feature_cache_seconds=fit_started-cache_started,fit_seconds=fit_seconds,
            gradient_l1_min=min(gradients),gradient_l1_max=max(gradients),log=log,
            validation=[dict(name=r['name'],publisher_label=r['glasses_label'],logit=float(validation_logits[i])) for i,r in enumerate(split_rows['validation'])],
            head_sha256=sha256(run/'eyewear_head.pt'),core_unchanged=True,no_core_gradients=True))
        print('EYEWEAR_CLASSIFIER',json.dumps(overall),'gate',gate,flush=True)
        del feature_cache,optimizer,logits,loss,x,original_features
        if not gate:
            write_json(run/'frozen-verification.json',dict(before=before,after=fingerprint(),equal=True))
            write_json(run/'decision.json',dict(promote=False,reason='Predeclared original-photo eyewear validation gate failed; correction not run.'))
            (run/'STOPPED_CLASSIFIER_GATE').write_text('No correction or service change.\n')
            return
        nets.append(('eyewear',eyewear));before=fingerprint()
    def pixels(y):
        if y.shape!=(1,3,1024,1024) or not torch.isfinite(y).all():raise ValueError('Invalid native output')
        return ((y[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()
    out=run/'evaluation';out.mkdir(exist_ok=False);records=json.loads((run/'selection.json').read_text())
    report=dict(records=records,routes=routes,baseline_route='controller',outputs=[],fitting=[],source_ages={},eyewear_corrections={})
    checks=[];parity=[];protected=[]
    with torch.inference_mode():
        for row in records:
            name=row['name'];folder=out/name;folder.mkdir();shutil.copy2(row['reference_path'],folder/'reference.png')
            rgb=np.array(Image.open(row['reference_path']).convert('RGB'),copy=True)
            if rgb.shape!=(1024,1024,3):raise ValueError('Native source required')
            x=torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/127.5-1
            w=model.e4e_encoder(F.interpolate(x,(256,256),mode='bilinear',align_corners=False))+model.latent_avg
            recon,features=model.decoder([w],input_is_latent=True,randomize_noise=False,return_features=True)
            source_feature=features[9].detach();del features
            reference=F.interpolate(x,(256,256),mode='area');small=F.interpolate(recon,(256,256),mode='area')
            source=float(attr.age(attr.features(small)).softmax(1)@fair);original=float(attr.age(attr.features(reference)).softmax(1)@fair)
            report['source_ages'][name]=dict(source_age=source,original_age=original)
            Image.fromarray(pixels(recon)).save(folder/'reconstruction.png')
            latent,info=editor(w,source,original,TARGETS,direction,glasses)
            source_styles=get_stylespace_from_w(w,model.decoder)[0]
            def styles_from_codes(codes):
                styles,rgb_styles=get_stylespace_from_w(codes,model.decoder)
                for layer,channel in exp['retained_stylespace_channels']:
                    styles[layer]=styles[layer].clone();styles[layer][:,channel]=source_styles[layer][:,channel]
                return styles,rgb_styles
            def styles_for(index):return styles_from_codes(latent[index:index+1])
            if eyewear is not None:
                def render(codes):return model.decoder(styles_from_codes(codes),is_stylespace=True,input_is_latent=True,randomize_noise=False)[0]
                def score(image):return eyewear(eye_features(attr,image))
                torch.cuda.synchronize();guard_tick=time.monotonic()
                source_logit=float(score(x)[0])
                correction,trace=correct_eyewear(latent,glasses,source_logit,render,score)
                corrected_latent=latent+correction[:,None,None]*glasses
                torch.cuda.synchronize();trace['search_seconds']=time.monotonic()-guard_tick
                report['eyewear_corrections'][name]=trace
            for condition,index in [('same',None)]+[(str(t),i) for i,t in enumerate(TARGETS)]:
                styles=None if index is None else styles_for(index)
                torch.cuda.synchronize();baseline_tick=time.monotonic()
                baseline=recon if index is None else model.decoder(styles,is_stylespace=True,input_is_latent=True,randomize_noise=False)[0]
                torch.cuda.synchronize();baseline_seconds=time.monotonic()-baseline_tick if index is not None else 0.
                if index is not None:
                    disabled=decode_guarded(model.decoder,styles,source_feature,enabled=False,highpass=exp.get('mode')=='highpass')
                    exact=torch.equal(disabled,baseline)
                    if not exact:raise ValueError('Disabled feature guard changed controller')
                    checks.append(dict(name=name,condition=condition,zero_mask_exact=True))
                for route in routes:
                    torch.cuda.synchronize();tick=time.monotonic()
                    if index is None or route=='controller':y=baseline
                    elif route=='eyewear_latent_guard':y=render(corrected_latent[index:index+1])
                    else:y=decode_guarded(model.decoder,styles,source_feature,
                        include_mouth=route=='feature_eyes_mouth64',highpass=route=='feature_eyes_highpass64')
                    torch.cuda.synchronize();seconds=time.monotonic()-tick
                    if route=='controller':seconds=baseline_seconds
                    elif index is None:seconds=0.
                    result=pixels(y);path=folder/(route+'_'+condition+'.png');Image.fromarray(result).save(path)
                    if route=='controller':
                        previous=np.asarray(Image.open(PARENT/'evaluation'/name/('front_layer16_'+condition+'.png')),dtype=np.float32)
                        diff=np.abs(result.astype(np.float32)-previous);parity.append(dict(name=name,condition=condition,maximum=float(diff.max()),mean=float(diff.mean())))
                        if diff.max()>8 or diff.mean()>.1:raise ValueError('Parent controller parity failed')
                    if index is None:
                        exact=np.array_equal(result,pixels(recon));protected.append(dict(name=name,route=route,exact=exact,method='explicit_same_anchor_bypass'))
                        if not exact:raise ValueError('Same-anchor mismatch')
                    eyewear_logit=float(score(y)[0]) if eyewear is not None else None
                    feat=attr.features(F.interpolate(y,(256,256),mode='area'));prob=head(feat).softmax(1)
                    report['outputs'].append(dict(name=name,route=route,split=row['evaluation_split'],condition=condition,
                        target=source if index is None else TARGETS[index],source_age=source,original_source_age=original,
                        native=str(path.relative_to(out)),sha256=sha256(path),seconds=seconds,
                        coefficients=[] if index is None else info['coefficients'][index:index+1].cpu().tolist(),
                        training_head_age=float(prob@centers),training_head_child_probability=float(prob[:,:18].sum()),
                        fairface_age=float(attr.age(feat).softmax(1)@fair),optimization_head_age=float(prob@centers),
                        eyewear_logit=eyewear_logit,eyewear_coefficient=float(correction[index]) if eyewear is not None and route=='eyewear_latent_guard' and index is not None else 0.))
            write_json(out/'report.partial.json',report);print('FEATURE_EVAL',name,len(report['outputs']),flush=True)
        mask=region_mask('cuda',torch.float32,True)
        if mask.min()<0 or mask.max()>1:raise ValueError('Invalid source-feature mask')
    after=fingerprint()
    if before!=after or len(report['outputs'])!=exp['expected_outputs']:raise ValueError('Changed model or output count')
    report.update(total_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated())
    write_json(run/'frozen-verification.json',dict(before=before,after=after,equal=True))
    write_json(run/'protected.json',dict(checks=protected,exact=all(c['exact'] for c in protected)))
    write_json(run/'guards.json',dict(zero_mask=checks,mask_minimum=float(mask.min()),mask_maximum=float(mask.max()),
        source='source-pixel eyewear classification; official scalar latent boundary' if eyewear is not None else 'zero-edit generator64px feature9',
        source_feature_injection=eyewear is None,original_pixels_blended=False))
    write_json(run/'parity.json',parity)
    write_json(run/'device.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),device_count=1))
    write_json(out/'report.json',report);(run/'DONE').write_text('ok\n');print('FEATURE_GUARD_DONE',report['total_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit','worker']);p.add_argument('run',type=Path,nargs='?');p.add_argument('--mode',choices=['direct','highpass','eyewear'],default='direct');a=p.parse_args()
    if a.action=='prepare':prepare(a.mode)
    elif a.run is None:p.error('run required')
    elif a.action=='submit':submit(a.run.resolve())
    else:worker(a.run.resolve())
