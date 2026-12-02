"""Build an explicit, auditable handoff; never collect private captures or latents."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]
TAG='face-age-delivery-2026-12-02'
RUNTIME='deployment/training-runs/e4e-glasses-20261128-074728/upstream'
TARGET='deployment/training-runs/e4e-p0-adapter-20261130-014754'
GALLERY='deployment/training-runs/e4e-demo-complete-20261130-023759/gallery'
SHARED='deployment/shared-research/e4e-delivery'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',type=Path,default=ROOT/'deployment/delivery-20261202')
    a=p.parse_args();stage=a.stage.resolve()
    spec=importlib.util.spec_from_file_location('bundle',Path(__file__).with_name('build_research_release.py'))
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    h.TAG=TAG;h.STAGE=stage;h.ASSETS=stage/'assets';h.PAYLOAD=stage/'payload'
    h.ASSETS.mkdir(parents=True,exist_ok=True);h.PAYLOAD.mkdir(exist_ok=True)
    items=[];checks={};target_checks={};runtime={};gallery={};evidence={};research={};data={}
    def add(files,rel,source=None,expected=None):
        source=Path(source or ROOT/rel)
        if source.is_symlink():source=source.resolve()
        if not source.is_file():raise FileNotFoundError(source)
        if expected and h.sha(source)!=expected:raise ValueError('Changed source: '+str(source))
        if 'private-camera' in str(source) or 'live-camera-grid' in str(source):raise ValueError('Private image')
        if rel in files and h.sha(files[rel])!=h.sha(source):raise ValueError('Conflicting destination: '+rel)
        files[rel]=source
    def gen(files,rel,obj):
        add(files,rel,h.generated(rel,h.scrub(obj)))
    def fileitem(group,identity,source,dest,expected=None):
        source=Path(source);digest=h.sha(source)
        if expected and digest!=expected:raise ValueError('Changed checkpoint: '+str(source))
        items.append(dict(id=identity,group=group,format='file',filename=identity,bytes=source.stat().st_size,sha256=digest,
            files=[dict(path=dest,bytes=source.stat().st_size,sha256=digest)],assets=h.parts(source,identity)))
    # Preserve exact known runtime and learned controllers, with portable checks.
    old=json.loads((ROOT/Path(RUNTIME).parent/'experiment.json').read_text())['frozen_inputs']
    for f in (ROOT/RUNTIME).rglob('*'):
        if not f.is_file() or '__pycache__' in str(f):continue
        rel=str(f.relative_to(ROOT));add(runtime,rel,f,old[str(f)]);checks[rel]=old[str(f)]
    exp=json.loads((ROOT/TARGET/'experiment.json').read_text())['frozen_inputs']
    ev=json.loads((ROOT/'integration/quality/evidence/e4e-p0-age-control-20261130.json').read_text())
    for name,wanted in [('front_layer16.pt',exp[str(ROOT/TARGET/'front_layer16.pt')]),('lowrank_adapter.pt',ev['runs']['adapter']['checkpoint']['sha256'])]:
        rel=TARGET+'/'+name;fileitem('weights',name,ROOT/rel,rel,wanted);target_checks[rel]=wanted
    for name in ['e4e_age_controller.py','e4e_conditional_editor.py','e4e_front_editor.py','e4e_target_adapters.py']:
        target_checks['integration/'+name]=exp[str(ROOT/TARGET/'source'/name)]
        if h.sha(ROOT/'integration'/name)!=target_checks['integration/'+name]:raise ValueError('Controller source changed')
    for prefix,names in [(TARGET+'/evaluation/ffhq_64376',['reference.png','lowrank_adapter_40.png','lowrank_adapter_75.png']),('deployment/training-runs/e4e-schedule-cpu-20261128-094856/evaluation/ffhq_64376',['reference.png','smooth_minus12_scale_0.png','smooth_minus12_scale_7.5.png'])]:
        for name in names:add(runtime,prefix+'/'+name)
    add(runtime,'deployment/model-files/face-age/src/faceattr.py')
    # Upstream foundations are mirrored byte-for-byte, not renamed research weights.
    for name in ['e4e_ffhq_encode.pt','sfe_editor_light.pt','stylegan2-ffhq-config-f.pt']:
        s=json.loads((ROOT/'integration/models'/('sfe-'+name+'.json')).read_text())
        rel='deployment/gan-models/stylefeatureeditor/'+name
        fileitem('base',name,ROOT/rel,rel,s['sha256']);checks[rel]=s['sha256']
    legacy=json.loads((ROOT/'integration/models/weights.json').read_text())
    for name in ['convnext_t_fairface.pt','face_detection_yunet_2023mar.onnx']:
        s=next(x for x in legacy if Path(x['path']).name==name);rel='deployment/model-files/'+s['path']
        if h.sha(ROOT/rel)!=s['sha256']:raise ValueError('Changed base asset')
        parts=[dict(x,tag='models-2026-11-11') for x in s['assets']]
        items.append(dict(id=name,group='base',format='file',filename=name,bytes=s['bytes'],sha256=s['sha256'],files=[dict(path=rel,bytes=s['bytes'],sha256=s['sha256'])],assets=parts));checks[rel]=s['sha256']
    for rel in ['LICENSE','STYLEGANEX_LICENSE.md']:add(runtime,SHARED+'/notices/'+rel,ROOT/RUNTIME/rel)
    # Noncommercial and attribution terms travel with the public examples.
    for name in ['ffhq_readme.txt','ffhq_aging_readme.txt']:add(runtime,SHARED+'/notices/'+name,ROOT/'deployment/data-research/20261113'/name)
    add(runtime,SHARED+'/notices/StyleGAN2-LICENSE.txt',ROOT/'deployment/StyleFeatureEditor/models/psp/stylegan2/LICENSE') if (ROOT/'deployment/StyleFeatureEditor/models/psp/stylegan2/LICENSE').is_file() else None
    # Only declared completed public example cases enter the galleries.
    selection=json.loads((ROOT/'deployment/training-runs/e4e-demo-complete-20261130-023759/selection.json').read_text())
    names={r['name'] for r in selection}
    assert len(names)==19 and all(n.startswith('ffhq_') and r.get('training_authorized') for n,r in zip([r['name'] for r in selection],selection))
    credits=[dict(name=r['name'],source_metadata=r['source_metadata'],reference_sha256=r['reference_sha256'],training_authorized=r.get('training_authorized')) for r in selection]
    gen(gallery,SHARED+'/gallery-credits.json',credits)
    for f in (ROOT/GALLERY/'assets').glob('*/*'):
        if f.is_file() and f.parent.name in names and f.suffix=='.png':add(gallery,str(f.relative_to(ROOT)),f)
    for name in ['index.html','publication.json']:add(gallery,GALLERY+'/'+name)
    for f in (ROOT/'deployment/teacher-brief-20261202').rglob('*'):
        if f.is_file() and not f.name.startswith('browser-'):add(gallery,str(f.relative_to(ROOT)),f)
    # Archive all general e4e research modules, excluding per-person latent fits.
    index=[]
    for run in sorted((ROOT/'deployment/training-runs').iterdir()):
        if not run.name.startswith(('e4e-', 'sfe-')):continue
        if not (run/'DONE').is_file():continue
        print('COLLECT',run.name,flush=True)
        for f in sorted(run.glob('*.pt')):
            if f.name.startswith('ffhq_') or f.name=='sam-deltas.pt':continue
            if str(f.relative_to(ROOT)) in target_checks:continue
            rel=str(f.relative_to(ROOT));add(research,rel,f);index.append(dict(path=rel,sha256=h.sha(f),bytes=f.stat().st_size,status='Historical research candidate; not automatically enabled'))
        for f in (run/'source').glob('*'):
            if f.is_file() and f.suffix in ['.py','.sh']:add(evidence,SHARED+'/snapshots/'+run.name+'/source/'+f.name,f)
        for name in ['experiment.json','selection.json','training-sequence.json','p0-summary.json','summary.json','assessment.json','cache-summary.json','preflight.json','frozen-verification.json','device.json','model-specs.json','completed.json','native-review.json','parity.json']:
            f=run/name
            if f.is_file():gen(evidence,SHARED+'/snapshots/'+run.name+'/'+name,json.loads(f.read_text()))
        if (run/'evaluation/report.json').is_file():gen(evidence,SHARED+'/snapshots/'+run.name+'/evaluation-report.json',json.loads((run/'evaluation/report.json').read_text()))
        for f in run.glob('*train*.jsonl'):
            gen(evidence,SHARED+'/snapshots/'+run.name+'/'+f.name+'.json',[json.loads(s) for s in f.read_text().splitlines() if s.strip()])
    gen(evidence,SHARED+'/research-weight-index.json',index)
    for f in (ROOT/'integration/quality/evidence').glob('e4e*.json'):add(evidence,SHARED+'/evidence/'+f.name,f)
    for f in (ROOT/'integration/quality').glob('*e4e*.md'):add(evidence,SHARED+'/reports/'+f.name,f)
    # Dataset is opt-in and contains only the actual public FFHQ development split.
    splits={'train':json.loads((ROOT/TARGET/'data/train.json').read_text()),'validation':json.loads((ROOT/TARGET/'data/validation.json').read_text()),'evaluation':selection}
    for split,rows in splits.items():
        portable=[]
        for row in rows:
            if not row['name'].startswith('ffhq_') or not row.get('training_authorized'):raise ValueError('Non-public training source')
            row=dict(row)
            for field,hashfield,size in [('image_path','sha256',256),('reference_path','reference_sha256',1024),('reference512_path','reference512_sha256',512)]:
                source=Path(row[field]);rel=f'{SHARED}/data/{size}/{row["name"]}.png'
                expected=row.get(hashfield) or h.sha(source);add(data,rel,source,expected);row[field]=rel;row[hashfield]=expected
            portable.append(row)
        gen(data,SHARED+'/data/'+split+'.portable.json',portable)
    gen(data,SHARED+'/data/README.json',dict(splits={k:len(v) for k,v in splits.items()},used_train_sources=414,train_pool=492,validation_sources=121,evaluation_sources=19,holdout_reserve_included=False,user_photos_included=False,age_labels='Published intervals and existing reference pseudo ages; not exact chronological truth'))
    # No broad directory packing: every archive is backed by its exact inventory.
    checks.update({rel:h.sha(src) for rel,src in runtime.items()})
    for group,files in [('runtime',runtime),('research',research),('evidence',evidence),('data',data),('gallery',gallery)]:
        items.append(h.archive(group,files))
    manifest=dict(schema_version=1,repository='prummn/face-age-transformation-course-project',release_tag=TAG,
        source_branch='dev/mobei-gan-portable-20261116',source_base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        default_groups=['runtime','weights','evidence'],groups=dict(runtime='Exact adapted upstream, source age head and startup parity fixtures',weights='Current front_layer16 and lowrank_adapter',base='Pinned upstream e4e/SFE/StyleGAN2 plus existing FairFace/YuNet',research='Historical general research checkpoints, including SAM gate; never enabled automatically',evidence='Source snapshots, protocols, numerical results and provenance; no user photos or latent payloads',data='Optional 492 train /121 validation /19 evaluation public FFHQ inputs and original labels',gallery='19 people, 570 native target-age outputs plus attributed teacher comparison gallery'),
        profiles=dict(live=['runtime','weights','base','evidence'],gallery=['gallery','evidence'],research=['runtime','weights','base','research','evidence','data']),
        runtime_checks=checks,target_checks=target_checks,
        gallery_links=[dict(link='原型/age-target-comparison',source=GALLERY),dict(link='原型/teacher-brief',source='deployment/teacher-brief-20261202')],
        portable_splits=[dict(source=SHARED+'/data/'+s+'.portable.json',destination=SHARED+'/data/'+s+'.json') for s in splits],
        items=items,limitations=['Requested ages are not accuracy guarantees; child control, identity and elderly attributes remain unresolved.','Research archive excludes per-person W+ fits and unpublished protected photos. Existing SAM research releases remain separate.'])
    notices={}
    for f in (ROOT/'integration/models/notices/face-age/src/SAM/licenses').iterdir():
        if f.is_file():notices[SHARED+'/notices/dependencies/'+f.name]=f
    for f in (ROOT/'integration/models').glob('sfe-*.json'):notices[SHARED+'/notices/'+f.name]=f
    notices[SHARED+'/notices/SFE-LICENSE.txt']=ROOT/'deployment/StyleFeatureEditor/LICENSE'
    notices[SHARED+'/notices/YuNet-LICENSE.txt']=ROOT/'integration/models/notices/face-age/models/yunet/LICENSE'
    notice_item=h.archive('notices',notices);notice_item['group']='runtime';manifest['items'].append(notice_item)
    manifest['delivery_code_tag']='delivery/face-age-20261202'
    manifest['delivery_source_files']={str(p.relative_to(ROOT)):h.sha(p) for p in [ROOT/'integration/e4e_live.py',ROOT/'integration/e4e_target_live.py',ROOT/'integration/restore_current_demo.py',ROOT/'integration/run_current_demo.py',ROOT/'integration/verify_e4e_delivery.py',ROOT/'integration/e4e_demo_requirements.txt']}
    h.save(ROOT/'integration/models/e4e-delivery-20261202.json',manifest);h.save(h.ASSETS/'manifest.json',manifest)
    (h.ASSETS/'SHA256SUMS').write_text(''.join(h.sha(f)+'  '+f.name+'\n' for f in sorted(h.ASSETS.iterdir()) if f.name!='SHA256SUMS'))
    print('DELIVERY_READY',len(items),'items',sum(f.stat().st_size for f in h.ASSETS.iterdir())/2**30,'GiB',flush=True)


if __name__=='__main__':main()
