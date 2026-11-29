"""Train source-conditioned monotone scalar/layer age controllers on frozen e4e.

Both arms share data, initial age/year slope, targets, losses and steps. This
does not train SFE, an encoder, a generator, a free latent residual or pixels.
No estimator retrieval on evaluation portraits and no automatic live promotion.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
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

ROOT=Path(os.environ.get('FACE_AGE_REPO',Path(__file__).resolve().parents[2]))
NATIVE=ROOT/'deployment/training-runs/native-full-20261124-141846/data'
RUNTIME=ROOT/'deployment/training-runs/e4e-glasses-20261128-074728/upstream'
DEV=ROOT/'deployment/training-runs/original-delta-20261124-160055/selection.json'
PRIOR=ROOT/'deployment/training-runs/e4e-age-attribute-20261129-020952'
RESERVE=ROOT/'deployment/age-quality-final/fresh-hd-reserve-20261125/prepared/reserve.json'
NAMES=['ffhq_61580','ffhq_67140','ffhq_60764','ffhq_68335','ffhq_64376','ffhq_64919','ffhq_61908','ffhq_62644','ffhq_65817']
TARGETS=[20,30,40,50,60,75]
ROUTES=['fixed_mapping','scalar_controller','layer_controller']
SEED=20261129


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def lines(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def composition(rows):
    return dict(images=len(rows),groups=len({r['identity_group'] for r in rows}),
        age_bins=dict(Counter(str(r['age_interval']) for r in rows)),
        published_demographics=dict(Counter(str(r.get('published_demographic_label')) for r in rows)),
        asian50plus=sum(r.get('published_demographic_label')=='Asian' and r['age_interval'][0]>=50 for r in rows),
        published_genders=dict(Counter(r.get('publisher_gender') for r in rows)))


def prepare(steps):
    if not 1<=steps<=2400:raise ValueError('Bounded pilot: 1..2400 updates per arm')
    training=lines(NATIVE/'train-resolved.jsonl'); dev=json.loads(DEV.read_text()); reserve=json.loads(RESERVE.read_text())
    protected=lines(NATIVE/'eval.jsonl')+lines(NATIVE/'external.jsonl')+dev+reserve
    groups={r.get('identity_group') for r in protected}
    hashes={r[k] for r in protected for k in ['sha256','reference_sha256'] if r.get(k)}
    eligible=[r for r in training if r.get('training_authorized') and r.get('source_face_short_edge',0)>=512
              and r['identity_group'] not in groups and r['sha256'] not in hashes and r['reference_sha256'] not in hashes]
    # Prefer existing explicitly annotated Asian elders and sharp references
    # within a conservative component. No generated result enters selection.
    eligible.sort(key=lambda r:(not(r.get('published_demographic_label')=='Asian' and r['age_interval'][0]>=50),-r.get('face_sharpness',0),r['name']))
    unique={}
    for r in eligible:unique.setdefault(r['identity_group'],r)
    strata=defaultdict(list)
    for r in unique.values():strata[r['age_interval'][0],r.get('published_demographic_label')=='Asian'].append(r)
    rng=random.Random(SEED); train=[]; val=[]
    for key,rows in sorted(strata.items()):
        rows=sorted(rows,key=lambda r:r['name']);rng.shuffle(rows)
        n=max(1,round(len(rows)*.2)) if len(rows)>=5 else 0
        val+=rows[:n];train+=rows[n:]
    train_groups={r['identity_group'] for r in train};val_groups={r['identity_group'] for r in val}
    if train_groups&val_groups or train_groups&groups or val_groups&groups:raise ValueError('Split contamination')
    if len(train)<400:raise ValueError('Unexpectedly small training pool')
    # Ten predeclared controller validation portraits, one published man/woman
    # per source-age bin where available. No result-based validation selection.
    val_cases=[]
    for age in [20,30,40,50,70]:
        pool=sorted([r for r in val if r['age_interval'][0]==age],key=lambda r:(r.get('published_demographic_label')!='Asian',r['name']))
        chosen=[]
        for gender in ['female','male']:
            row=next((r for r in pool if r['publisher_gender']==gender and r not in chosen),None)
            if row:chosen.append(row)
        for row in pool:
            if len(chosen)==2:break
            if row not in chosen:chosen.append(row)
        if len(chosen)!=2:raise ValueError('Insufficient validation age bin')
        val_cases+=chosen
    run=ROOT/'deployment/training-runs'/('e4e-monotone-controller-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True,exist_ok=False);(run/'data').mkdir()
    for name in ['e4e_controller_study.py','run_e4e_controller.sh']:
        shutil.copy2(Path(__file__).with_name(name),run/'source'/name)
    shutil.copy2(ROOT/'integration/e4e_age_controller.py',run/'source/e4e_age_controller.py')
    shutil.copytree(RUNTIME,run/'upstream',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(PRIOR/'model-specs.json',run/'model-specs.json')
    write_json(run/'data/train.json',train);write_json(run/'data/validation.json',val)
    rows={r['name']:r for r in dev}
    evaluation=[dict(rows[n],evaluation_split='known_development') for n in NAMES]+[dict(r,evaluation_split='controller_validation') for r in val_cases]
    write_json(run/'selection.json',evaluation)
    frozen={}
    # Metadata-only reserve protection; never read its photos or generate them.
    for path in [NATIVE/'train-resolved.jsonl',NATIVE/'eval.jsonl',NATIVE/'external.jsonl',DEV,RESERVE]:frozen[str(path)]=sha256(path)
    for r in train+evaluation:
        if sha256(r['reference_path'])!=r['reference_sha256']:raise ValueError('Changed reference')
        frozen[r['reference_path']]=r['reference_sha256']
    for spec in json.loads((run/'model-specs.json').read_text()):
        p=ROOT/'deployment/gan-models/stylefeatureeditor'/spec['name']
        if p.stat().st_size!=spec['bytes'] or sha256(p)!=spec['sha256']:raise ValueError('Changed '+spec['name'])
        frozen[str(p)]=spec['sha256']
    for rel in ['deployment/model-files/face-age/models/irse50/model_ir_se50.pth','deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt']:
        path=ROOT/rel;frozen[str(path)]=sha256(path)
    old=json.loads((PRIOR/'evaluation/report.json').read_text())
    for r in old['outputs']:
        if r['scale']==0 and r['route']=='smooth_minus12':
            path=PRIOR/'evaluation'/r['native'];frozen[str(path)]=r['sha256']
    for folder in ['source','data','upstream']:
        for p in (run/folder).rglob('*'):
            if p.is_file():frozen[str(p)]=sha256(p)
    for p in [run/'model-specs.json',run/'selection.json']:frozen[str(p)]=sha256(p)
    write_json(run/'experiment.json',dict(profile='e4e_monotone_target_controller',seed=SEED,steps_per_arm=steps,
        worker_launcher='run_e4e_controller.sh',routes=ROUTES,targets=TARGETS,training=True,gan_training=False,gpu=1,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        eligible=composition(list(unique.values())),training_data=composition(train),validation_data=composition(val),
        validation_evaluation=10,known_development=len(NAMES),unseen_reserve_consumed=0,
        expected_outputs=len(NAMES)*len(ROUTES)*7+10*len(ROUTES)*5,
        frozen_inputs=frozen,architecture=dict(groups=[1,3],layer_groups=[[0,4],[4,8],[8,18]],
            knots=list(range(0,101,10)),positive_slopes='.1*exp(1.5*tanh(raw))',strength_bounds=[-10,10],
            same_anchor='Frozen FairFace apparent age of the e4e reconstruction; not source chronological age.',
            eyeglasses='Accepted smooth -12 schedule on mean layer strength; projected age boundary unchanged.'),
        losses=dict(age_kl=1,age_expectation=.5,identity=2,lpips=.2,gender=.25,race=.125,slope=.01,ordinal=.2),
        protocol=['Frozen e4e, StyleGAN2 and all loss networks. Only a small controller learns positive per-age-interval slopes.',
            'Both trained arms use identical source indices, target pairs, seed, optimizer, updates and losses.',
            'Five source-age bins sampled equally, then unique component uniformly. Native reference pixels, no restoration or superresolution.',
            'Original and reconstruction FairFace ages are controller inputs; MiVOLO and SFace are independent diagnostics only.',
            'No free W+/spatial residual. Scalar and three layer-group controls start at (target-reconstruction_age)/10.',
            'Targets are actual controller inputs, not post-hoc age-score retrieval or a new label on a fixed scale.',
            'Same reconstructed-age request must preserve the frozen zero-strength output exactly, before and after fitting.',
            'Fixed 1200-step default pilot, final checkpoint only. No validation-driven checkpoint or parameter selection.',
            'All raw outputs retained locally. Gallery and live changes require executor visual screening first.'],
        limitations=['Training reference ages include broad publisher apparent-age intervals and pseudo labels, not genuine same-person longitudinal supervision.',
            'FFHQ overlaps generator pretraining; controller validation is only disjoint from controller fitting, not population blind.',
            'FairFace highest representative age75; no80/90 training or accuracy claim.',
            'Monotone coefficients do not prove visually monotone or accurate perceived ages.',
            'Small-dimensional edits can still distort identity or induce glasses/beards; naturalness requires native inspection.']))
    print(run,flush=True)


def validate(run):
    exp=json.loads((run/'experiment.json').read_text())
    for path,digest in exp['frozen_inputs'].items():
        if sha256(path)!=digest:raise ValueError('Changed frozen input: '+path)
    return exp


def submit(run):
    validate(run)
    if (run/'receipt.json').exists():raise ValueError('Already submitted')
    sys.path.insert(0,str(ROOT/'integration'));from deploy_yicloud import client,IMAGE
    j,c=client();active=j.list_jobs(c,j.models.ListJobsReq(Project='fdj-infra',ZoneId='cn-shanghai-a',JobNames='face-age',Self=True,Limit=100,Phases='Pending,Running,Inqueue,Starting,Stopping'))
    if active.Items:raise RuntimeError('One-card limit: existing face-age allocation')
    name='face-age-'+run.name
    exp=json.loads((run/'experiment.json').read_text())
    launcher=exp.get('worker_launcher','run_e4e_controller.sh')
    if Path(launcher).name!=launcher:raise ValueError('Launcher must be a basename')
    payload=dict(Name=name,Project='fdj-infra',ZoneId='cn-shanghai-a',QuotaGroup='fdj_gpu_taskpool',Priority='3',UsePrivateMachine=False,AutoDeleteDuration='168h',TaskSpecs={'train':dict(Command=['bash',str(run/'source'/launcher),str(ROOT),str(run)],Env={},Image=IMAGE,Replicas=1,CPU='4',Memory='48Gi',GPU='1',Internet=False,MaxRunningDuration='35m',MaxWaitDuration='10m',RestartPolicy='Never',MountGPFS='gpfs://gpfs2/haobinzhang:/root')})
    write_json(run/'request.json',payload)
    request=payload|{'TaskSpecs':{k:j.models.CreateJobReqTaskSpec(**v) for k,v in payload['TaskSpecs'].items()}}
    try:result=j.create_job(c,j.models.CreateJobReq(**request))
    except Exception:
        found=j.list_jobs(c,j.models.ListJobsReq(Project='fdj-infra',ZoneId='cn-shanghai-a',JobNames=name,Self=True,Limit=100))
        exact=[r for r in found.Items or [] if r.Name==name]
        if not exact:raise
        result=exact[0]
    receipt=dict(name=name,job_id=result.JobId,run_dir=str(run),gpus=1,submitted_at=datetime.now(timezone.utc).isoformat())
    write_json(run/'receipt.json',receipt);print(json.dumps(receipt),flush=True)


def worker(run):
    exp=validate(run);started=time.monotonic()
    import numpy as np
    from PIL import Image
    import torch
    from torch import nn
    from torch.nn import functional as F
    import timm
    import lpips
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION')!='1' or torch.cuda.device_count()!=1:raise ValueError('One allocated GPU required')
    torch.set_num_threads(4);torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    sys.path.insert(0,str(run/'upstream'))
    from inference_only import InferenceOnly
    from models.psp.encoders.model_irse import Backbone
    from e4e_age_controller import MonotoneAgeController,edit_e4e_latent
    paths=ROOT/'deployment/gan-models/stylefeatureeditor'
    model=InferenceOnly(paths/'sfe_editor_light.pt',paths/'e4e_ffhq_encode.pt',paths/'stylegan2-ffhq-config-f.pt')
    age=torch.load(run/'upstream/age.pt',map_location='cuda',weights_only=False).reshape(1,1,512).expand(1,18,512).clone()
    glasses=torch.from_numpy(np.load(run/'upstream/eyeglasses.npy',allow_pickle=False)).reshape(1,18,512).cuda()
    direction=age-(age*glasses).sum()/glasses.square().sum()*glasses;direction*=age.norm()/direction.norm()
    identity=Backbone(input_size=112,num_layers=50,drop_ratio=.6,mode='ir_se').cuda()
    identity.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/irse50/model_ir_se50.pth',map_location='cpu',weights_only=True),strict=True)
    class Attributes(nn.Module):
        def __init__(self):
            super().__init__();self.b=timm.create_model('convnext_tiny.fb_in22k_ft_in1k',pretrained=False,num_classes=0)
            self.race=nn.Linear(self.b.num_features,7);self.gender=nn.Linear(self.b.num_features,2);self.age=nn.Linear(self.b.num_features,9)
        def forward(self,x):
            mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
            features=self.b((F.interpolate((x+1)/2,(224,224),mode='bilinear',align_corners=False)-mean)/std)
            return self.race(features),self.gender(features),self.age(features)
    attr=Attributes().cuda();attr.load_state_dict(torch.load(ROOT/'deployment/model-files/face-age/models/faceattr/convnext_t_fairface.pt',map_location='cpu',weights_only=True),strict=True)
    perceptual=lpips.LPIPS(net='alex',verbose=False).cuda()
    for net in [identity,attr,perceptual]:net.eval().requires_grad_(False)
    centers=torch.tensor([1,6,15,25,35,45,55,65,75.],device='cuda')
    def idfeat(x):return identity(F.adaptive_avg_pool2d(x[:,:,35:223,32:220],(112,112)))
    def fingerprint():
        h=hashlib.sha256()
        for prefix,net in [('e4e_gan',model),('id',identity),('attr',attr),('lpips',perceptual)]:
            for k,v in net.state_dict().items():h.update((prefix+'.'+k).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        for value in [model.latent_avg,direction,glasses]:h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    frozen=fingerprint()
    write_json(run/'device.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),device_count=1))
    def pixels(y):
        if tuple(y.shape)!=(1,3,1024,1024) or not torch.isfinite(y).all():raise ValueError('Invalid native1024')
        return ((y[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()
    @torch.no_grad()
    def invert(row):
        rgb=np.array(Image.open(row['reference_path']).convert('RGB'),copy=True)
        if rgb.shape!=(1024,1024,3):raise ValueError('Expected native1024 reference')
        x=torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/127.5-1
        w=model.e4e_encoder(F.interpolate(x,(256,256),mode='bilinear',align_corners=False))+model.latent_avg
        y,_=model.decoder([w],input_is_latent=True,randomize_noise=False)
        small=F.interpolate(x,(256,256),mode='area');recon=F.interpolate(y,(256,256),mode='area')
        _,_,oa=attr(small);race,gender,ra=attr(recon)
        return dict(w=w.detach(),recon=recon.detach(),id=idfeat(small).detach(),race=race.softmax(1).detach(),gender=gender.softmax(1).detach(),source_age=float(ra.softmax(1)@centers),original_age=float(oa.softmax(1)@centers))
    def to_device(inv,device):return {k:v.to(device) if torch.is_tensor(v) else v for k,v in inv.items()}
    training=json.loads((run/'data/train.json').read_text());cache=[]
    for i,row in enumerate(training):
        cache.append(to_device(invert(row),'cpu'))
        if (i+1)%50==0:print('CACHE',i+1,'/',len(training),flush=True)
    write_json(run/'cache-summary.json',dict(items=len(cache),seconds=time.monotonic()-started,source_ages=[x['source_age'] for x in cache],original_ages=[x['original_age'] for x in cache]))
    bins=defaultdict(list)
    for i,row in enumerate(training):bins[row['age_interval'][0]].append(i)
    rng=random.Random(SEED);sequence=[]
    for step in range(exp['steps_per_arm']):
        index=rng.choice(bins[rng.choice(sorted(bins))]);targets=sorted(rng.sample(TARGETS,2))
        sequence.append(dict(index=index,targets=targets))
    write_json(run/'training-sequence.json',sequence)
    controllers={};logs={};protected=[];monotonic=[]
    def decode(inv,targets,controller=None):
        if controller is None:
            scales=((inv['w'].new_tensor(targets)-inv['source_age'])/10).clamp(-10,10)[:,None].expand(-1,18);controls=dict(coefficients=scales[:,0:1],slopes=scales.new_full((1,10),.1))
        else:scales,controls=controller(inv['w'],inv['source_age'],inv['original_age'],targets)
        latent=edit_e4e_latent(inv['w'],scales,direction,glasses)
        y,_=model.decoder([latent],input_is_latent=True,randomize_noise=False)
        return y,controls
    for route,groups in [('scalar_controller',1),('layer_controller',3)]:
        torch.manual_seed(SEED);controller=MonotoneAgeController(groups).cuda();controller.train()
        optimizer=torch.optim.Adam(controller.parameters(),lr=3e-4,betas=(.9,.99))
        log=[];t0=time.monotonic()
        for step,item in enumerate(sequence):
            inv=to_device(cache[item['index']],'cuda');targets=inv['w'].new_tensor(item['targets'])
            optimizer.zero_grad(set_to_none=True);y,controls=decode(inv,targets,controller)
            small=F.interpolate(y,(256,256),mode='area');race,gender,ap=attr(small)
            goal=torch.softmax(-.5*((centers[None,:]-targets[:,None])/7)**2,1)
            age_loss=F.kl_div(ap.log_softmax(1),goal,reduction='batchmean');pred=ap.softmax(1)@centers
            expectation=F.smooth_l1_loss(pred/20,targets/20)
            ident=(1-(idfeat(small)*inv['id']).sum(1)).mean()
            lp=perceptual(small,inv['recon'].expand_as(small)).mean()
            gd=F.kl_div(gender.log_softmax(1),inv['gender'].expand(2,-1),reduction='batchmean')
            rd=F.kl_div(race.log_softmax(1),inv['race'].expand(2,-1),reduction='batchmean')
            slope=(controls['slopes']/.1).log().square().mean()
            ordinal=F.relu(.5*(targets[1]-targets[0])-(pred[1]-pred[0]))/20
            loss=age_loss+.5*expectation+2*ident+.2*lp+.25*gd+.125*rd+.01*slope+.2*ordinal
            if not torch.isfinite(loss):raise ValueError('Non-finite objective')
            loss.backward();grads=[p.grad for p in controller.parameters() if p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):raise ValueError('Invalid gradients')
            if step==0:
                magnitude=sum(float(g.abs().sum()) for g in grads)
                if magnitude<=0 or any(p.grad is not None for p in model.parameters()):raise ValueError('Bad frozen/trainable gradient separation')
                write_json(run/(route+'-backward.json'),dict(finite=True,gradient_abs_sum=magnitude,frozen_model_gradients=False))
            torch.nn.utils.clip_grad_norm_(controller.parameters(),5);optimizer.step()
            if step==0 or (step+1)%100==0:
                row=dict(step=step+1,index=item['index'],targets=item['targets'],seconds=time.monotonic()-t0,**{k:float(v.detach()) for k,v in dict(loss=loss,age=age_loss,expectation=expectation,identity=ident,lpips=lp,ordinal=ordinal).items()},coefficients=controls['coefficients'].detach().cpu().tolist())
                log.append(row);write_json(run/(route+'-log.json'),log);print('TRAIN',route,json.dumps(row),flush=True)
        controller.eval();controllers[route]=controller
        state={k:v.detach().cpu() for k,v in controller.state_dict().items()}
        torch.save(dict(state_dict=state,groups=groups,source_anchor='reconstructed FairFace age',recipe='projected age + smooth minus12',training_steps=exp['steps_per_arm'],experiment_sha256=sha256(run/'experiment.json')),run/(route+'.pt'))
        logs[route]=dict(seconds=time.monotonic()-t0,steps=exp['steps_per_arm'],unique_sources=len({i['index'] for i in sequence}),trainable_parameters=sum(p.numel() for p in controller.parameters()))
        with torch.no_grad():
            inv=to_device(cache[0],'cuda');same,_=decode(inv,[inv['source_age']],controller);base,_=decode(inv,[inv['source_age']])
            equal=torch.equal(same,base);protected.append(dict(route=route,kind='post_training_same_anchor',exact=equal))
            grid=torch.linspace(0,100,201,device='cuda');scales,_=controller(inv['w'],inv['source_age'],inv['original_age'],grid)
            minimum=float(scales.diff(dim=0).min());monotonic.append(dict(route=route,minimum_coefficient_increment=minimum))
            if not equal or minimum< -1e-6:raise ValueError('Same-age or monotone control violated')
    out=run/'evaluation';out.mkdir(exist_ok=False);records=json.loads((run/'selection.json').read_text())
    report=dict(records=records,outputs=[],training=logs,targets=TARGETS,source_ages={},timings=[])
    parent=json.loads((PRIOR/'evaluation/report.json').read_text());parity=[]
    with torch.no_grad():
        for row in records:
            name=row['name'];folder=out/name;folder.mkdir();shutil.copy2(row['reference_path'],folder/'reference.png')
            inv=invert(row);reconstruction,_=decode(inv,[inv['source_age']]);recon=pixels(reconstruction)
            Image.fromarray(recon).save(folder/'reconstruction.png')
            if name in {r['name'] for r in parent['records']}:
                old=next(o for o in parent['outputs'] if o['name']==name and o['route']=='smooth_minus12' and o['scale']==0)
                diff=np.abs(recon.astype(float)-np.array(Image.open(PRIOR/'evaluation'/old['native'])).astype(float))
                parity.append(dict(name=name,maximum=float(diff.max()),mean=float(diff.mean())))
                if diff.max()>8 or diff.mean()>.1:raise ValueError('Baseline reconstruction changed')
            report['source_ages'][name]=dict(original=inv['original_age'],reconstruction=inv['source_age'])
            targets=TARGETS if row['evaluation_split']=='known_development' else [20,40,60,75]
            for route in ROUTES:
                for condition,target in [('same',inv['source_age'])]+[(str(t),t) for t in targets]:
                    torch.cuda.synchronize();t0=time.monotonic();y,controls=decode(inv,[target],controllers.get(route));torch.cuda.synchronize()
                    seconds=time.monotonic()-t0;rgb=pixels(y);path=folder/(route+'_'+condition+'.png');Image.fromarray(rgb).save(path)
                    if condition=='same':
                        equal=np.array_equal(rgb,recon);protected.append(dict(name=name,route=route,kind='evaluation_same_anchor',exact=equal))
                        if not equal:raise ValueError('Changed reconstruction at source-age anchor')
                    report['outputs'].append(dict(name=name,kind='real',split=row['evaluation_split'],route=route,condition=condition,target=target,source_age=inv['source_age'],original_source_age=inv['original_age'],native=str(path.relative_to(out)),sha256=sha256(path),seconds=seconds,coefficients=controls['coefficients'].cpu().tolist()))
            write_json(out/'report.partial.json',report);print('EVAL',name,len(report['outputs']),flush=True)
    after=fingerprint()
    write_json(run/'frozen-verification.json',dict(before=frozen,after=after,equal=frozen==after))
    write_json(run/'protected.json',dict(checks=protected,exact=all(x['exact'] for x in protected)))
    write_json(run/'monotone.json',monotonic);write_json(run/'parity.json',parity)
    if frozen!=after or len(report['outputs'])!=exp['expected_outputs']:raise ValueError('Frozen state or output count failed')
    report.update(total_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated())
    write_json(out/'report.json',report);(run/'DONE').write_text('ok\n');print('E4E_CONTROLLER_DONE',report['total_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit','worker']);p.add_argument('run',type=Path,nargs='?');p.add_argument('--steps',type=int,default=1200);a=p.parse_args()
    if a.action=='prepare':prepare(a.steps)
    elif a.run is None:p.error('run required')
    else:globals()[a.action](a.run.resolve())
