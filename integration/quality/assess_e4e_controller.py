"""Independent CPU diagnostics for learned e4e age control; no publication."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image,ImageDraw

from check_independent_age import MODEL_SHA256,MODEL_SOURCE,MEAN,STD
from e4e_controller_study import ROOT,ROUTES,sha256,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--follow',action='store_true');a=p.parse_args();run=a.run.resolve()
    final=run/'evaluation/report.json';partial=run/'evaluation/report.partial.json';deadline=time.monotonic()+40*60
    while not final.exists() and not partial.exists():
        if not a.follow:raise FileNotFoundError(final)
        if time.monotonic()>deadline:raise TimeoutError('No evaluation report')
        time.sleep(2)
    report=json.loads((final if final.exists() else partial).read_text())
    routes=report.get('routes',ROUTES);baseline_route=report.get('baseline_route','fixed_mapping')
    model=ROOT/'deployment/asia-adaptation/20261123/mivolo_v2_age.onnx'
    if sha256(model)!=MODEL_SHA256:raise ValueError('Changed independent age model')
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
    detector=cv2.FaceDetectorYN.create(str(ROOT/'deployment/model-files/face-age/models/yunet/face_detection_yunet_2023mar.onnx'),'',(256,256),.65,.3,100)
    recognizer=cv2.FaceRecognizerSF.create(str(ROOT/'deployment/gan-research/face_recognition_sface_2021dec.onnx'),'')
    cv2.setNumThreads(2);body=(np.zeros((3,384,384),np.float32)-MEAN)/STD
    cache_path=run/'metric-cache.json';stored=json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if stored and stored.get('age_model_sha256')!=MODEL_SHA256:raise ValueError('Scoring cache model changed')
    cache=stored.get('images',{})
    def measure(path):
        digest=sha256(path)
        if digest in cache:return cache[digest]
        bgr=cv2.imread(str(path))
        if bgr is None:raise ValueError('Image decode failed')
        frame256=cv2.resize(bgr,(256,256),interpolation=cv2.INTER_AREA);_,faces=detector.detect(frame256)
        if faces is None:result=dict(age=None,feature=None)
        else:
            face=max(faces,key=lambda f:f[2]*f[3]);feature=recognizer.feature(recognizer.alignCrop(frame256,face)).ravel()
            feature/=np.linalg.norm(feature)+1e-12
            x,y,w,h=face[:4];sx,sy=bgr.shape[1]/256,bgr.shape[0]/256
            crop=bgr[max(0,round(y*sy)):round((y+h)*sy),max(0,round(x*sx)):round((x+w)*sx)]
            h,w=crop.shape[:2];ratio=384/max(h,w);tw,th=round(w*ratio),round(h*ratio)
            rgb=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),(tw,th));frame=np.zeros((384,384,3),np.uint8)
            left,top=(384-tw)//2,(384-th)//2;frame[top:top+th,left:left+tw]=rgb
            inp=(frame.transpose(2,0,1).astype(np.float32)/255-MEAN)/STD
            age=float(session.run(['age'],{'faces_bodies':np.concatenate([inp,body],0)[None]})[0].item())
            if not np.isfinite(age):raise ValueError('Non-finite age')
            result=dict(age=age,feature=feature.tolist())
        cache[digest]=result;return result
    def cosine(a,b):
        return float(np.asarray(a)@np.asarray(b)) if a is not None and b is not None else None
    if a.follow:
        seen=set()
        while not final.exists():
            snapshot=json.loads(partial.read_text())
            for row in snapshot['outputs']:
                if row['native'] in seen:continue
                measure(run/'evaluation'/row['native'])
                for kind in ['reference','reconstruction']:measure(run/'evaluation'/row['name']/(kind+'.png'))
                seen.add(row['native'])
                if len(seen)%20==0:
                    write_json(cache_path,dict(age_model_sha256=MODEL_SHA256,images=cache));print('FOLLOW_SCORED',len(seen),flush=True)
            if time.monotonic()>deadline:raise TimeoutError('Evaluation did not complete')
            if not final.exists():time.sleep(2)
        report=json.loads(final.read_text())
    sources={}
    for row in report['records']:
        folder=run/'evaluation'/row['name'];sources[row['name']]={k:measure(folder/(k+'.png')) for k in ['reference','reconstruction']}
    scored=[];by_curve=defaultdict(dict);by_output={}
    for i,row in enumerate(report['outputs']):
        path=run/'evaluation'/row['native']
        if sha256(path)!=row['sha256']:raise ValueError('Changed output')
        with Image.open(path) as im:
            im.load()
            if im.format!='PNG' or im.size!=(1024,1024):raise ValueError('Invalid native PNG')
        m=measure(path);source=sources[row['name']]
        item=dict(row,apparent_age=m['age'],source_cosine=cosine(m['feature'],source['reference']['feature']),reconstruction_cosine=cosine(m['feature'],source['reconstruction']['feature']))
        scored.append(item);by_curve[row['name'],row['route']][row['condition']]=item;by_output[row['name'],row['route'],row['condition']]=item
        if (i+1)%20==0:
            write_json(cache_path,dict(age_model_sha256=MODEL_SHA256,images=cache));print('SCORED',i+1,flush=True)
    write_json(cache_path,dict(age_model_sha256=MODEL_SHA256,images=cache))
    curves=[]
    for (name,route),items in by_curve.items():
        ordered=sorted([o for k,o in items.items() if k!='same'],key=lambda o:o['target'])
        curve=dict(name=name,route=route,split=ordered[0]['split'],ages={k:o['apparent_age'] for k,o in items.items()},
            identity={k:o['source_cosine'] for k,o in items.items()},coefficients={k:o['coefficients'] for k,o in items.items()},
            unique_pngs=len({o['sha256'] for o in ordered}),target_count=len(ordered),
            proxy_mae=statistics.mean(abs(o['apparent_age']-o['target']) for o in ordered if o['apparent_age'] is not None),
            span20to75=items['75']['apparent_age']-items['20']['apparent_age'] if items['75']['apparent_age'] is not None and items['20']['apparent_age'] is not None else None,
            adjacent=[],missing_faces=sum(o['source_cosine'] is None for o in ordered))
        for first,second in zip(ordered,ordered[1:]):
            x=np.array(Image.open(run/'evaluation'/first['native']).resize((256,256)),dtype=float)
            y=np.array(Image.open(run/'evaluation'/second['native']).resize((256,256)),dtype=float)
            curve['adjacent'].append(dict(first=first['target'],second=second['target'],pixel_mae=float(np.abs(y-x).mean()),proxy_gap=second['apparent_age']-first['apparent_age'] if first['apparent_age'] is not None and second['apparent_age'] is not None else None))
        curves.append(curve)
    aggregate=[]
    for split in ['known_development','controller_validation']:
        for route in routes:
            rows=[o for o in scored if o['split']==split and o['route']==route and o['condition']!='same']
            valid=[o for o in rows if o['apparent_age'] is not None and o['source_cosine'] is not None]
            corresponding=[(o,by_output[o['name'],baseline_route,o['condition']]) for o in valid]
            aggregate.append(dict(split=split,route=route,portraits=len({o['name'] for o in rows}),outputs=len(rows),valid=len(valid),
                proxy_mae=statistics.mean(abs(o['apparent_age']-o['target']) for o in valid),
                source_cosine=statistics.mean(o['source_cosine'] for o in valid),
                mean_span20to75=statistics.mean(c['span20to75'] for c in curves if c['split']==split and c['route']==route and c['span20to75'] is not None),
                baseline_route=baseline_route,
                identity_change_vs_baseline=statistics.mean(o['source_cosine']-b['source_cosine'] for o,b in corresponding if b['source_cosine'] is not None),
                identity_drops_over02=sum(o['source_cosine']-b['source_cosine']<-.02 for o,b in corresponding if b['source_cosine'] is not None),
                missing_faces=len(rows)-len(valid)))
    # Local sheets show every route and every target, never the best age score.
    folder=run/'internal-sheets';folder.mkdir(exist_ok=True)
    for row in report['records']:
        name=row['name'];conditions=['same']+sorted([k for k in by_curve[name,routes[0]] if k!='same'],key=int)
        cell=220;label=160;stride=cell+40
        sheet=Image.new('RGB',(label+(len(conditions)+1)*cell,len(routes)*stride),(245,245,242));draw=ImageDraw.Draw(sheet)
        for ri,route in enumerate(routes):
            draw.text((6,ri*stride+6),route.replace('_','\n'),fill='black')
            source_age=sources[name]['reference']['age'];entries=[('ref',run/'evaluation'/name/'reference.png',source_age)]+[(c,run/'evaluation'/by_curve[name,route][c]['native'],by_curve[name,route][c]['apparent_age']) for c in conditions]
            for ci,(title,path,age) in enumerate(entries):
                sheet.paste(Image.open(path).convert('RGB').resize((cell,cell),Image.Resampling.LANCZOS),(label+ci*cell,ri*stride+32))
                draw.text((label+ci*cell+4,ri*stride+5),title+(' | ref %.1f'%age if age is not None else ' | no face'),fill='black')
        sheet.save(folder/(name+'.jpg'),quality=94)
    source_summary={n:{k:dict(age=v['age'],detected=v['feature'] is not None) for k,v in values.items()} for n,values in sources.items()}
    write_json(run/'assessment.json',dict(age_model_sha256=MODEL_SHA256,age_model_source=MODEL_SOURCE,source_scores=source_summary,
        pngs_verified=len(scored),aggregate=aggregate,curves=curves,outputs=scored,
        note='MiVOLO and SFace are frozen diagnostics, unused for training, input calibration, parameter selection or output retrieval. Controller validation is disjoint from controller fitting but overlaps GAN pretraining; not population-level validation. Numerical requests do not prove exact generated ages.'))
    print('ASSESSMENT_DONE',len(scored),json.dumps(aggregate),flush=True)


if __name__=='__main__':main()
