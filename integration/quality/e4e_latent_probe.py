"""Fixed-case per-image W+ fit: conditional editing versus bounded free codes.

This is a diagnostic, not a new general model or held-out evaluation. All
models stay frozen; private fitted residuals are retained only in the run.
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

from e4e_controller_study import ROOT, sha256, write_json, validate, submit

PREVIOUS = ROOT/'deployment/training-runs/e4e-front-capacity-20261129-072953'
FAIR_FIT = ROOT/'deployment/training-runs/e4e-latent-probe-20261129-080340'
CONTINUOUS_FIT = ROOT/'deployment/training-runs/e4e-latent-supervision-20261129-082700'
ROBUST_FIT = ROOT/'deployment/training-runs/e4e-robust-supervision-20261129-132648'
CASES = ['ffhq_61580', 'ffhq_67140', 'ffhq_60764', 'ffhq_64376', 'ffhq_65817', 'ffhq_06532']
TARGETS = [20, 40, 60, 75]
ARMS = {'free_front8': 8, 'free_all18': 18}
ROUTES = ['controller'] + list(ARMS)
STEPS = 240


def prepare(supervision='fair'):
    if not (PREVIOUS/'DONE').exists():
        raise ValueError('Complete front-capacity study first')
    if supervision not in ['fair', 'continuous', 'robust', 'semantic']:
        raise ValueError('Unknown supervision package')
    arms = {'fair':ARMS, 'continuous':{'free_all18':18}, 'robust':{'multiview':18,'multiview_regions':18},
            'semantic':{'semantic_regions':18}}[supervision]
    routes = ['controller'] + list(arms)
    prefix = {'fair':'e4e-latent-probe-', 'continuous':'e4e-latent-supervision-', 'robust':'e4e-robust-supervision-',
              'semantic':'e4e-semantic-supervision-'}[supervision]
    run = ROOT/'deployment/training-runs'/(prefix+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True, exist_ok=False)
    shutil.copytree(PREVIOUS/'upstream', run/'upstream', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['frozen_fair.pt', 'front_layer16.pt', 'continuous_age_head.pt', 'model-specs.json']:
        shutil.copy2(PREVIOUS/name, run/name)
    records = {r['name']: r for r in json.loads((PREVIOUS/'selection.json').read_text())}
    write_json(run/'selection.json', [records[n] for n in CASES])
    for name in ['e4e_latent_probe.py', 'e4e_controller_study.py', 'run_e4e_latent_probe.sh']:
        shutil.copy2(Path(__file__).with_name(name), run/'source'/name)
    for name in ['e4e_age_controller.py', 'e4e_conditional_editor.py', 'e4e_front_editor.py']:
        shutil.copy2(ROOT/'integration'/name, run/'source'/name)
    if supervision=='semantic':
        shutil.copy2(ROOT/'integration/e4e_semantic_loss.py',run/'source/e4e_semantic_loss.py')
    previous = json.loads((PREVIOUS/'experiment.json').read_text())
    frozen = {}
    for name in ['source', 'upstream']:
        for p in (run/name).rglob('*'):
            if p.is_file(): frozen[str(p)] = sha256(p)
    for name in ['frozen_fair.pt', 'front_layer16.pt', 'continuous_age_head.pt', 'model-specs.json', 'selection.json']:
        frozen[str(run/name)] = sha256(run/name)
    for name in CASES:
        row = records[name]
        if sha256(row['reference_path']) != row['reference_sha256']:
            raise ValueError('Changed native reference')
        frozen[row['reference_path']] = row['reference_sha256']
        for condition in ['same'] + list(map(str, TARGETS)):
            path = PREVIOUS/'evaluation'/name/('front_layer16_'+condition+'.png')
            frozen[str(path)] = sha256(path)
    for spec in json.loads((run/'model-specs.json').read_text()):
        path = ROOT/'deployment/gan-models/stylefeatureeditor'/spec['name']
        if path.stat().st_size != spec['bytes'] or sha256(path) != spec['sha256']:
            raise ValueError('Changed base model')
        frozen[str(path)] = spec['sha256']
    for rel in ['deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt',
                'deployment/model-files/face-age/models/irse50/model_ir_se50.pth']:
        frozen[str(ROOT/rel)] = sha256(ROOT/rel)
    if supervision=='continuous':
        if not (FAIR_FIT/'DONE').exists():raise ValueError('Complete fair-supervision fit first')
        for name in ['experiment.json','evaluation/report.json','assessment.json','probe-summary.json']:
            frozen[str(FAIR_FIT/name)]=sha256(FAIR_FIT/name)
    if supervision in ['robust','semantic']:
        if not (CONTINUOUS_FIT/'DONE').exists():raise ValueError('Complete continuous fit first')
        for name in ['experiment.json','evaluation/report.json','assessment.json','probe-summary.json','frozen-verification.json']:
            frozen[str(CONTINUOUS_FIT/name)]=sha256(CONTINUOUS_FIT/name)
    if supervision=='semantic':
        if not (ROBUST_FIT/'DONE').exists():raise ValueError('Complete robust fit before another GPU job')
        frozen[str(ROBUST_FIT/'experiment.json')]=sha256(ROBUST_FIT/'experiment.json')
        assets=ROOT/'deployment/gan-models/clip-age'
        model=assets/'ViT-B-32.pt'
        if sha256(model)!='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af':raise ValueError('Changed official CLIP model')
        frozen[str(model)]=sha256(model)
        metadata=json.loads((assets/'upstream.json').read_text())
        if metadata['commit']!='d05afc436d78f1c48dc0dbf8e5980a9d471f35f6':raise ValueError('Changed CLIP upstream commit')
        for name,spec in metadata['files'].items():
            path=assets/'upstream'/name
            if sha256(path)!=spec['sha256']:raise ValueError('Changed CLIP source')
            frozen[str(path)]=spec['sha256']
        for pattern in ['ftfy-6.3.1-*','regex-2024.11.6-cp310-*','wcwidth-0.2.13-*']:
            matches=list((ROOT/'deployment/wheels').glob(pattern+'.whl'))
            if len(matches)!=1:raise ValueError('Missing or ambiguous CLIP dependency: '+pattern)
            frozen[str(matches[0])]=sha256(matches[0])
    write_json(run/'experiment.json', dict(
        profile='e4e_per_image_latent_probe', source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        worker_launcher='run_e4e_latent_probe.sh', previous=PREVIOUS.name, frozen_inputs=frozen,
        routes=routes, baseline_route='controller', cases=CASES, targets=TARGETS, expected_outputs=len(CASES)*len(routes)*5,
        steps_per_case_arm=STEPS, learning_rate=.005, arms=arms, supervision=supervision,
        paired_fair_fit=FAIR_FIT.name if supervision=='continuous' else None,
        paired_continuous_fit=CONTINUOUS_FIT.name if supervision in ['robust','semantic'] else None,
        paired_robust_fit=ROBUST_FIT.name if supervision=='semantic' else None,
        semantic_loss_weight=.5 if supervision=='semantic' else None,
        robust_views=['canonical256','horizontal_flip256','lowpass128','center_crop240'] if supervision in ['robust','semantic'] else None,
        regional_lpips_weights={'eyes':1., 'mouth':.5} if supervision in ['robust','semantic'] else None,
        retained_stylespace_channels=previous['retained_stylespace_channels'],
        generator_training=False, encoder_training=False, editor_training=False, age_head_training=False,
        fitting_evaluation_codes=True, unseen_reserve_photos_read=0,
        quality_screen=dict(older_adult_mae_improvement_min=1, identity_drop_max=.02,
            all_target_mae_increase_max=.5, high_target_mae_increase_max=1, high_response_ratio_min=.9,
            older_adult_minimum_gap=10, older_adult_pairs_required=3, face_failure_increase_max=0),
        protocol=[
            'Six predeclared, previously inspected regression portraits, four targets20/40/60/75. Directly fit those exact outputs; not held-out generalization.',
            'Freeze latest front_layer16 and its fair/fair base, e4e, StyleGAN2 and every loss/diagnostic network.',
            'Replace the learned extra front residual relative to frozen_fair with an independently fitted W+ residual. Do not add a second displacement budget to the learned correction.',
            'Every fit starts from the identical latest-controller residual/image. Free codes are independent per target; no learned source-age interpolation. Fair study compares active layers8/18; continuous follow-up compares all18 with the preceding fair all18 fit.',
            'Project residual away from age and glasses directions restricted to active layers, with Gram-Schmidt orthogonalization; apply one uniform rescaling to preserve projection and per-layer caps.',
            'Same per-layer cap .75*norm(original age direction)*min(abs(target-source_anchor)/20,1). All18 arm has a larger total allowable norm; support and total capacity are a bundled treatment.',
            'Both use240 Adam updates lr.005 with a fixed batch of all four targets, same age/non-age loss definitions as preceding study. Ordinal term is the mean over the three adjacent pairs rather than a sampled pair.',
            'Old FairFace source/original anchor, adult-mass truncation, child penalty, identity soft budget, LPIPS, attribute probabilities and six retained source StyleSpace channels remain fixed.',
            'Age supervision package: '+('old FairFace9-bin sigma7.' if supervision=='fair' else 'reused frozen continuous91-bin sigma3. The diagnostic continuous head now participates in optimization; MiVOLO and SFace still never do. No head retraining.'),
            'Same-anchor outputs explicitly bypass fitted target codes and preserve reconstruction; this is a bypass invariant, not proof of learned continuous-age anchoring.',
            'Final240-step outputs only; no independent-age gradients, early stopping, scored checkpoint selection or output retrieval. Fitted codes remain private local diagnostic artifacts.',
            'Report final numerical regressions and native stage/texture/source-attribute failures. No automatic model or service promotion.'],
        limitations=[
            'Small intentionally selected failure set; no population, fresh blind or training-generalization claim.',
            'A failed local fit under these supervisors, caps and optimizer is not proof that the StyleGAN2 prior cannot represent a better face.',
            'MiVOLO and SFace are post-generation proxies, not chronological ages or identity truth. SFace previously participated in source exclusion, not fitting loss.',
            'Orthogonal latent vectors and retained semantic channels do not guarantee semantic attribute invariance.',
            'No new data collection, AAF image reads, shared-environment upgrades, restoration or source-pixel blending.'] ))
    if supervision in ['robust','semantic']:
        exp=json.loads((run/'experiment.json').read_text())
        exp['protocol'] += [
            'Paired against the completed continuous-head all18 fit: same initial code, source anchors, frozen networks, 240 steps, optimizer, residual projection/cap and target distribution.',
            'Both new arms average continuous-head age KL/expectation/child/ordinal losses over four deterministic views. Canonical non-age losses remain unchanged.',
            'multiview_regions differs from multiview only by LPIPS preservation of reconstruction eye and mouth crops; no source pixels enter the generated image.',
            'Original and reconstructed source view predictions are recorded to disclose transform-domain sensitivity. Generated view disagreement is diagnostic, not proof of correct age.',
            'Old single-view final codes are an already-completed external paired control, not rerun or selected on the new independent results. No automatic service promotion.']
        write_json(run/'experiment.json',exp)
    if supervision=='semantic':
        exp['protocol'] += [
            'Additional frozen OpenAI CLIP ViT-B/32 age-stage text supervision, weight.5. GAN/encoder and continuous age supervision stay unchanged.',
            'Fixed9 ages5/10/20/30/40/50/60/75/85 and3 textual templates each. CE to the exact requested member, temperature.05. CLIP outputs are similarities, not age estimates.',
            'Compare against the previous multiview_regions fit with identical source, start, 240steps and non-semantic losses. Chosen before independent results of that study, not by scored-arm selection.',
            'CLIP is an auxiliary loss only; it does not replace the GAN or generate image pixels. Prompt stereotypes and domain bias remain possible; native identity/age/attribute screening is mandatory.']
        write_json(run/'experiment.json',exp)
    print(run, flush=True)


def worker(run):
    exp = validate(run); started = time.monotonic()
    arms=exp['arms']; routes=exp['routes']; supervision=exp.get('supervision','fair')
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F
    import timm
    import lpips
    from e4e_front_editor import FrontStructureEditor
    from e4e_conditional_editor import ContinuousAgeHead
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION') != '1' or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated GPU required')
    torch.set_num_threads(4); torch.manual_seed(20261129)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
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
            self.b=timm.create_model('convnext_tiny.fb_in22k_ft_in1k', pretrained=False, num_classes=0)
            self.race=nn.Linear(self.b.num_features,7); self.gender=nn.Linear(self.b.num_features,2); self.age=nn.Linear(self.b.num_features,9)

        def features(self,x):
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None]; std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            return self.b((F.interpolate((x+1)/2,(224,224),mode='bilinear',align_corners=False)-mean)/std)

    attr=Attributes().cuda()
    attr.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt',map_location='cpu',weights_only=True),strict=True)
    identity=Backbone(input_size=112,num_layers=50,drop_ratio=.6,mode='ir_se').cuda()
    identity.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/irse50/model_ir_se50.pth',map_location='cpu',weights_only=True),strict=True)
    perceptual=lpips.LPIPS(net='alex',verbose=False).cuda()
    editor=FrontStructureEditor(8,16).cuda()
    editor.load_state_dict(torch.load(run/'front_layer16.pt',map_location='cpu',weights_only=True)['state_dict'])
    head=ContinuousAgeHead().cuda()
    head.load_state_dict(torch.load(run/'continuous_age_head.pt',map_location='cpu',weights_only=True)['state_dict'])
    nets=[('e4e_gan',model),('attr',attr),('id',identity),('lpips',perceptual),('editor',editor),('head',head)]
    semantic=None
    if supervision=='semantic':
        from e4e_semantic_loss import SemanticAgeLoss
        assets=ROOT/'deployment/gan-models/clip-age'
        semantic=SemanticAgeLoss(assets/'upstream',assets/'ViT-B-32.pt','cuda')
        nets.append(('semantic',semantic))
        write_json(run/'semantic-prompts.json',dict(ages=semantic.AGES,prompts=semantic.prompts,weight=exp['semantic_loss_weight'],temperature=.05))
    for _,net in nets: net.eval().requires_grad_(False)
    centers=torch.arange(91,device='cuda').float()
    fair_support=centers.new_tensor([1,6,15,25,35,45,55,65,75.])
    support=fair_support if supervision=='fair' else centers
    targets=support.new_tensor(TARGETS)
    sigma=7 if supervision=='fair' else 3
    goal=torch.softmax((-.5*((support[None]-targets[:,None])/sigma)**2).masked_fill(support[None]<18,-100),1)

    def age_logits(feature):
        return attr.age(feature) if supervision=='fair' else head(feature)

    def fingerprint():
        h=hashlib.sha256()
        for prefix,net in nets:
            if prefix=='semantic':continue
            for key,value in net.state_dict().items():
                h.update((prefix+key).encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
        for tensor in [model.latent_avg,direction,glasses]:h.update(tensor.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    frozen=fingerprint()
    def semantic_fingerprint():
        if semantic is None:return None
        h=hashlib.sha256()
        for key,value in semantic.state_dict().items():h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    frozen_semantic=semantic_fingerprint()
    def idfeat(x):return identity(F.adaptive_avg_pool2d(x[:,:,35:223,32:220],(112,112)))

    @torch.no_grad()
    def invert(row):
        rgb=np.array(Image.open(row['reference_path']).convert('RGB'),copy=True)
        if rgb.shape!=(1024,1024,3):raise ValueError('Native1024 reference required')
        x=torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/127.5-1
        w=model.e4e_encoder(F.interpolate(x,(256,256),mode='bilinear',align_corners=False))+model.latent_avg
        y,_=model.decoder([w],input_is_latent=True,randomize_noise=False)
        ref=F.interpolate(x,(256,256),mode='area'); recon=F.interpolate(y,(256,256),mode='area')
        feat=attr.features(recon); original=attr.features(ref); refid=idfeat(ref)
        source=float(attr.age(feat).softmax(1)@fair_support); original_age=float(attr.age(original).softmax(1)@fair_support)
        base,controls=editor.base(w,source,original_age,TARGETS,direction,glasses)
        latent,extra=editor(w,source,original_age,TARGETS,direction,glasses)
        return dict(w=w,reference=ref,reconstruction=recon,full_reconstruction=y,id=refid,
            reconstruction_id_error=float(1-(refid*idfeat(recon)).sum()),race=attr.race(feat).softmax(1),gender=attr.gender(feat).softmax(1),
            styles=get_stylespace_from_w(w,model.decoder)[0],source_age=source,original_age=original_age,
            base=base,initial_latent=latent,initial_residual=extra['residual'],controls=controls)

    def decode(latent,inv):
        styles,rgb=get_stylespace_from_w(latent,model.decoder)
        for layer,channel in exp['retained_stylespace_channels']:
            styles[layer]=styles[layer].clone(); styles[layer][:,channel]=inv['styles'][layer][:,channel].expand(len(latent))
        return model.decoder((styles,rgb),is_stylespace=True,input_is_latent=True,randomize_noise=False)[0]

    def age_views(small):
        # Fixed differentiable transformations; no estimator-guided selection.
        return torch.cat([small,small.flip(-1),
            F.interpolate(F.interpolate(small,(128,128),mode='area'),(256,256),mode='bilinear',align_corners=False),
            F.interpolate(small[:,:,8:248,8:248],(256,256),mode='bilinear',align_corners=False)],0)

    def region_crop(small,region):
        y0,y1,x0,x1={'eyes':(72,137,38,218),'mouth':(147,224,65,191)}[region]
        return F.interpolate(small[:,:,y0:y1,x0:x1],(128,128),mode='bilinear',align_corners=False)

    def objective(y,inv,residual,route=''):
        small=F.interpolate(y,(256,256),mode='area'); feat=attr.features(small)
        robust=supervision in ['robust','semantic']
        logits=age_logits(attr.features(age_views(small))) if robust else age_logits(feat)
        prob=logits.softmax(1); pred=prob@support
        view_count=4 if robust else 1
        age_loss=F.kl_div(logits.log_softmax(1),goal.repeat(view_count,1),reduction='batchmean')
        expectation=F.smooth_l1_loss(pred/20,targets.repeat(view_count)/20)
        iderror=1-(idfeat(small)*inv['id']).sum(1)
        ident=iderror.mean(); budget=F.relu(iderror-inv['reconstruction_id_error']-.08).mean()
        lp=perceptual(small,inv['reconstruction'].expand_as(small)).mean()
        gd=F.kl_div(attr.gender(feat).log_softmax(1),inv['gender'].expand(4,-1),reduction='batchmean')
        rd=F.kl_div(attr.race(feat).log_softmax(1),inv['race'].expand(4,-1),reduction='batchmean')
        child=prob[:,support<18].sum(1).mean()
        prediction=pred.reshape(view_count,len(TARGETS))
        ordinal=F.relu(.5*(targets[1:]-targets[:-1])-(prediction[:,1:]-prediction[:,:-1])).mean()/20
        regularizer=residual.square().mean()
        slope=(inv['controls']['slopes']/.1).log().square().mean()
        loss=age_loss+.5*expectation+2*ident+8*budget+.2*lp+.25*gd+.125*rd+.2*ordinal+child+.02*regularizer+.01*slope
        regional={}
        if route in ['multiview_regions','semantic_regions']:
            for region,weight in exp['regional_lpips_weights'].items():
                value=perceptual(region_crop(small,region),region_crop(inv['reconstruction'],region).expand(len(TARGETS),-1,-1,-1)).mean()
                loss=loss+weight*value; regional[region+'_lpips']=float(value.detach())
        if route=='semantic_regions':
            sem,probability=semantic(small,targets)
            loss=loss+exp['semantic_loss_weight']*sem
            regional.update(semantic_ce=float(sem.detach()),semantic_probabilities=probability.detach().cpu().tolist())
        return loss,dict(loss=float(loss.detach()),age_kl=float(age_loss.detach()),identity_error=float(ident.detach()),
            identity_budget=float(budget.detach()),lpips=float(lp.detach()),child_probability=float(child.detach()),
            optimization_ages=prediction[0].detach().cpu().tolist(),
            **({'view_ages':prediction.detach().cpu().tolist(),'view_disagreement':float(prediction.detach().std(0,unbiased=False).mean()),**regional} if robust else {}),
            extra_wplus_rms=float(regularizer.detach().sqrt()))

    def geometry(inv,active):
        age=direction[:,:active]; unit_age=age/age.flatten().norm().clamp(min=1e-8)
        glass=glasses[:,:active]-(glasses[:,:active]*unit_age).sum()*unit_age
        unit_glass=glass/glass.flatten().norm().clamp(min=1e-8)
        bound=(targets-inv['source_age']).abs().div(20).clamp(0,1)[:,None,None]*age.norm(dim=2,keepdim=True)*.75
        return unit_age,unit_glass,bound

    @torch.no_grad()
    def project_(parameter,inv,active):
        parameter[:,active:]=0
        front=parameter[:,:active]; ua,ug,bound=geometry(inv,active)
        front.sub_((front*ua).sum((1,2),keepdim=True)*ua)
        front.sub_((front*ug).sum((1,2),keepdim=True)*ug)
        scale=(bound/front.norm(dim=2,keepdim=True).clamp(min=1e-8)).amin(dim=1,keepdim=True).clamp(max=1)
        front.mul_(scale)

    @torch.no_grad()
    def constraints(residual,inv,active):
        ua,ug,bound=geometry(inv,active); front=residual[:,:active]
        violation=float((front.norm(dim=2,keepdim=True)-bound).clamp(min=0).max())
        age_dot=float((front*ua).sum((1,2)).abs().max()); glass_dot=float((front*ug).sum((1,2)).abs().max())
        tail_exact=torch.equal(residual[:,active:],torch.zeros_like(residual[:,active:]))
        if violation>1e-5 or age_dot>1e-4 or glass_dot>1e-4 or not tail_exact or not torch.isfinite(residual).all():
            raise ValueError('Fitted residual constraint failed')
        return dict(active_layers=active,bound_violation=violation,age_dot=age_dot,glass_dot=glass_dot,tail_exact=tail_exact)

    def pixels(y):
        if y.shape!=(1,3,1024,1024) or not torch.isfinite(y).all():raise ValueError('Invalid native output')
        return ((y[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()

    out=run/'evaluation'; out.mkdir(exist_ok=False)
    records=json.loads((run/'selection.json').read_text())
    report=dict(records=records,routes=routes,baseline_route='controller',optimization_supervisor=supervision,outputs=[],fitting=[],source_ages={})
    protected=[]; parity=[]; preflight=[]; fitted_checks=[]
    for row in records:
        name=row['name']; folder=out/name; folder.mkdir(); inv=invert(row)
        shutil.copy2(row['reference_path'],folder/'reference.png')
        recon=pixels(inv['full_reconstruction']); Image.fromarray(recon).save(folder/'reconstruction.png')
        report['source_ages'][name]=dict(source_age=inv['source_age'],original_age=inv['original_age'])
        if supervision in ['robust','semantic']:
            with torch.no_grad():
                report.setdefault('source_view_diagnostics',{})[name]={kind:(head(attr.features(age_views(inv[kind]))).softmax(1)@centers).cpu().tolist()
                    for kind in ['reference','reconstruction']}
        with torch.no_grad(): initial_images=decode(inv['initial_latent'],inv)
        if semantic is not None:
            probe_code=inv['initial_residual'].clone().requires_grad_(True)
            probe_image=F.interpolate(decode(inv['base']+probe_code,inv),(256,256),mode='area')
            semantic_loss,_=semantic(probe_image,targets)
            semantic_gradient=torch.autograd.grad(semantic_loss,probe_code)[0]
            magnitude=float(semantic_gradient.abs().sum())
            if not torch.isfinite(semantic_gradient).all() or magnitude<=0:raise ValueError('Semantic loss gradient is not finite/nonzero')
            report.setdefault('semantic_preflight',[]).append(dict(name=name,gradient_l1=magnitude,
                finite=True,frozen_network_gradients=any(p.grad is not None for _,net in nets for p in net.parameters())))
            if report['semantic_preflight'][-1]['frozen_network_gradients']:raise ValueError('Semantic preflight changed frozen gradients')
            del probe_code,probe_image,semantic_loss,semantic_gradient
        fitted={}
        for route,active in arms.items():
            parameter=nn.Parameter(inv['initial_residual'].clone())
            initial_exact=torch.equal(inv['base']+parameter,inv['initial_latent'])
            with torch.no_grad(): initial_output_exact=torch.equal(decode(inv['base']+parameter,inv),initial_images)
            if not initial_exact or not initial_output_exact:raise ValueError('Unequal initial latent/image')
            before=constraints(parameter,inv,active)
            # A separate nonzero perturbation checks projection and the tail.
            probe=parameter.detach().clone().add_(torch.randn_like(parameter)*.1)
            project_(probe,inv,active); projection_check=constraints(probe,inv,active)
            preflight.append(dict(name=name,route=route,initial_latent_exact=initial_exact,initial_output_exact=initial_output_exact,
                                  initial_constraints=before,perturbed_constraints=projection_check))
            write_json(run/'preflight.json',preflight)
            optimizer=torch.optim.Adam([parameter],lr=exp['learning_rate'],betas=(.9,.99))
            log=[]; tick=time.monotonic()
            with torch.no_grad(): _,initial_metrics=objective(initial_images,inv,parameter,route)
            for step in range(STEPS):
                optimizer.zero_grad(set_to_none=True)
                y=decode(inv['base']+parameter,inv); loss,metrics=objective(y,inv,parameter,route)
                if not torch.isfinite(loss):raise ValueError('Nonfinite fit objective')
                loss.backward()
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():raise ValueError('Invalid latent gradient')
                if step==0:
                    magnitude=float(parameter.grad.abs().sum())
                    if magnitude<=0 or any(p.grad is not None for _,net in nets for p in net.parameters()):raise ValueError('Invalid frozen/latent gradients')
                    write_json(run/(name+'-'+route+'-backward.json'),dict(finite=True,gradient_abs_sum=magnitude,frozen_gradients=False))
                torch.nn.utils.clip_grad_norm_([parameter],5)
                optimizer.step(); project_(parameter,inv,active)
                if step==0 or (step+1)%60==0:
                    entry=dict(step=step+1,seconds=time.monotonic()-tick,**metrics)
                    log.append(entry); write_json(run/(name+'-'+route+'-log.json'),log); print('FIT',name,route,entry,flush=True)
            with torch.no_grad():
                final_images=decode(inv['base']+parameter,inv)
                _,final_metrics=objective(final_images,inv,parameter,route)
                check=constraints(parameter,inv,active)
                if active==8 and not torch.equal((inv['base']+parameter)[:,8:],inv['initial_latent'][:,8:]):raise ValueError('Front fit changed tail W+')
            fitted_checks.append(dict(name=name,route=route,**check))
            torch.save(dict(residual=parameter.detach().cpu(),targets=TARGETS,source_age=inv['source_age'],
                active_layers=active,steps=STEPS,experiment_sha256=sha256(run/'experiment.json'),private_fitted_evaluation_code=True),run/(name+'-'+route+'.pt'))
            report['fitting'].append(dict(name=name,route=route,seconds=time.monotonic()-tick,steps=STEPS,
                active_parameters=len(TARGETS)*active*512,initial=initial_metrics,final=final_metrics))
            fitted[route]=parameter.detach()
            write_json(run/'fitted-constraints.json',fitted_checks)
        with torch.no_grad():
            for route in routes:
                residual=inv['initial_residual'] if route=='controller' else fitted[route]
                # Same-age codes are an explicit zero-edit bypass, not fitted.
                same_latent,_=editor(inv['w'],inv['source_age'],inv['original_age'],[inv['source_age']],direction,glasses)
                same_pixels=pixels(decode(same_latent,inv))
                protected.append(dict(name=name,route=route,exact=np.array_equal(same_pixels,recon),method='explicit_same_anchor_bypass'))
                if not protected[-1]['exact']:raise ValueError('Same-anchor bypass mismatch')
                for condition,index in [('same',None)]+[(str(t),i) for i,t in enumerate(TARGETS)]:
                    torch.cuda.synchronize(); tick=time.monotonic()
                    y=decode(same_latent,inv) if index is None else decode(inv['base'][index:index+1]+residual[index:index+1],inv)
                    torch.cuda.synchronize(); seconds=time.monotonic()-tick
                    result=pixels(y); path=folder/(route+'_'+condition+'.png'); Image.fromarray(result).save(path)
                    if route=='controller':
                        old=np.array(Image.open(PREVIOUS/'evaluation'/name/('front_layer16_'+condition+'.png')))
                        diff=np.abs(result.astype(float)-old.astype(float)); item=dict(name=name,condition=condition,maximum=float(diff.max()),mean=float(diff.mean()))
                        parity.append(item)
                        if diff.max()>8 or diff.mean()>.1:raise ValueError('Controller parity failed')
                    feature=attr.features(F.interpolate(y,(256,256),mode='area')); probability=head(feature).softmax(1)
                    report['outputs'].append(dict(name=name,route=route,split=row['evaluation_split'],condition=condition,
                        target=inv['source_age'] if index is None else TARGETS[index],source_age=inv['source_age'],original_source_age=inv['original_age'],
                        native=str(path.relative_to(out)),sha256=sha256(path),seconds=seconds,
                        coefficients=[] if index is None else inv['controls']['coefficients'][index:index+1].cpu().tolist(),
                        training_head_age=float(probability@centers),training_head_child_probability=float(probability[:,:18].sum()),
                        optimization_head_age=float(age_logits(feature).softmax(1)@support),
                        fairface_age=float(attr.age(feature).softmax(1)@fair_support),
                        extra_wplus_rms=0 if index is None else float(residual[index].square().mean().sqrt())))
        write_json(out/'report.partial.json',report); print('EVAL',name,len(report['outputs']),flush=True)
        del inv,initial_images,final_images,y,loss,parameter,optimizer,fitted,probe
    after=fingerprint()
    after_semantic=semantic_fingerprint()
    write_json(run/'frozen-verification.json',dict(before=frozen,after=after,equal=frozen==after,
        semantic_before=frozen_semantic,semantic_after=after_semantic,semantic_equal=frozen_semantic==after_semantic))
    write_json(run/'protected.json',dict(checks=protected,exact=all(x['exact'] for x in protected)))
    write_json(run/'parity.json',parity)
    if frozen!=after or frozen_semantic!=after_semantic or len(report['outputs'])!=exp['expected_outputs']:raise ValueError('Frozen model or output count changed')
    report.update(total_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated())
    write_json(run/'device.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),device_count=1))
    write_json(out/'report.json',report); (run/'DONE').write_text('ok\n'); print('LATENT_PROBE_DONE',report['total_seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','submit','worker']); parser.add_argument('run',type=Path,nargs='?')
    parser.add_argument('--supervision',choices=['fair','continuous','robust','semantic'],default='fair',help='Prepare a separate, registered supervision package')
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.supervision)
    elif args.run is None:parser.error('run required')
    elif args.action=='submit':submit(args.run.resolve())
    else:worker(args.run.resolve())
