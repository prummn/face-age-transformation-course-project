"""CPU diagnostics/contact sheets for internal screening; no public gallery."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from check_independent_age import MODEL_SHA256, MODEL_SOURCE, MEAN, STD
from native_age_pilot import sha256, write_json
from styleflow_pilot import ROOT, PARENT


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run', type=Path); a = p.parse_args()
    run = a.run.resolve(); report = json.loads((run/'evaluation/report.json').read_text())
    model = ROOT/'deployment/asia-adaptation/20261123/mivolo_v2_age.onnx'
    if sha256(model)!=MODEL_SHA256: raise ValueError('Age model changed')
    options = ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
    det = cv2.FaceDetectorYN.create(str(ROOT/'deployment/model-files/face-age/models/yunet/face_detection_yunet_2023mar.onnx'), '', (256, 256), .65, .3, 100)
    rec = cv2.FaceRecognizerSF.create(str(ROOT/'deployment/gan-research/face_recognition_sface_2021dec.onnx'), '')
    cv2.setNumThreads(2); body = (np.zeros((3, 384, 384), np.float32)-MEAN)/STD
    cache = {}
    def measure(path):
        digest = sha256(path)
        if digest in cache: return cache[digest]
        bgr = cv2.imread(str(path)); frame256 = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
        _, faces = det.detect(frame256)
        if faces is None: result = dict(age=None, feature=None)
        else:
            face = max(faces, key=lambda f:f[2]*f[3])
            feature = rec.feature(rec.alignCrop(frame256, face)).ravel(); feature /= np.linalg.norm(feature)+1e-12
            x,y,w,h = face[:4]; sx,sy = bgr.shape[1]/256, bgr.shape[0]/256
            crop = bgr[max(0,round(y*sy)):round((y+h)*sy), max(0,round(x*sx)):round((x+w)*sx)]
            h,w = crop.shape[:2]; ratio = 384/max(h,w); tw,th = round(w*ratio), round(h*ratio)
            rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (tw,th))
            frame = np.zeros((384,384,3), np.uint8); left,top = (384-tw)//2,(384-th)//2
            frame[top:top+th,left:left+tw] = rgb
            inp = (frame.transpose(2,0,1).astype(np.float32)/255-MEAN)/STD
            age = float(session.run(['age'], {'faces_bodies':np.concatenate([inp,body],0)[None]})[0].item())
            if not np.isfinite(age): raise ValueError('Non-finite score')
            result = dict(age=age, feature=feature)
        cache[digest] = result; return result
    scored=[]; sources={}; groups=defaultdict(dict); pngs=0
    for record in report['records']:
        name=record['name']; folder=run/'evaluation'/name
        sources[name] = {kind:measure(folder/(kind+'.png')) for kind in ['reference','reconstruction']}
    for i,o in enumerate(report['outputs']):
        path=run/'evaluation'/o['native']
        if sha256(path)!=o['sha256']: raise ValueError('Output hash changed')
        with Image.open(path) as im:
            im.load()
            if im.format!='PNG' or im.size!=(1024,1024): raise ValueError('Bad native PNG')
            pngs+=1
        m=measure(path); source=sources[o['name']]['reference']['feature']; zero=sources[o['name']]['reconstruction']['feature']
        item=dict(o, apparent_age=m['age'], source_cosine=float(source@m['feature']) if source is not None and m['feature'] is not None else None,
                  reconstruction_cosine=float(zero@m['feature']) if zero is not None and m['feature'] is not None else None)
        scored.append(item); groups[o['name'],o['route']][o['condition']]=item
        if (i+1)%12==0: print('SCORED',i+1,flush=True)
    curves=[]
    for (name,route),items in groups.items():
        ages={k:o['apparent_age'] for k,o in items.items()}
        pairs=[(str(a),str(b)) for a,b in [(20,40),(40,60),(60,65),(65,75)]]
        differences={a+'to'+b:ages[b]-ages[a] if ages[a] is not None and ages[b] is not None else None for a,b in pairs}
        curves.append(dict(name=name,route=route,ages=ages,adjacent_proxy_gaps=differences,
            span20to65=ages['65']-ages['20'] if ages['65'] is not None and ages['20'] is not None else None,
            primary_mae20_40_60_65=float(np.mean([abs(ages[str(t)]-t) for t in [20,40,60,65]])) if all(ages[str(t)] is not None for t in [20,40,60,65]) else None,
            identity20to65={t:items[t]['source_cosine'] for t in ['20','40','60','65']},
            missing_faces=sum(o['source_cosine'] is None for o in items.values())))
    # Contact sheets are local-only. Every fixed route shown, never age-score selected.
    sheets=run/'internal-sheets'; sheets.mkdir(exist_ok=True)
    prior=json.loads((PARENT/'evaluation/report.json').read_text())
    for record in report['records']:
        name=record['name']; routes=list(dict.fromkeys(o['route'] for o in scored if o['name']==name))
        rows=len(routes)+(record['kind']=='real'); cell=230; label=190; height=cell+45
        sheet=Image.new('RGB',(label+7*cell,rows*height),(245,245,242)); draw=ImageDraw.Draw(sheet)
        for r,route in enumerate(routes):
            items=groups[name,route]; draw.text((8,r*height+8),route.replace('_','\n',1),fill=(0,0,0))
            files=[('ref',run/'evaluation'/name/'reference.png',sources[name]['reference']['age'])]+[(c,run/'evaluation'/items[c]['native'],items[c]['apparent_age']) for c in ['same','20','40','60','65','75']]
            for col,(title,path,age) in enumerate(files):
                im=Image.open(path).convert('RGB').resize((cell,cell),Image.Resampling.LANCZOS)
                sheet.paste(im,(label+col*cell,r*height+35))
                draw.text((label+col*cell+4,r*height+6),title+(' | proxy %.1f'%age if age is not None else ' | no face'),fill=(0,0,0))
        if record['kind']=='real':
            r=len(routes); draw.text((8,r*height+8),'e4e baseline\nSTRENGTH, not years',fill=(0,0,0))
            for col,scale in enumerate([None,0,-6,-4,-2,5,10]):
                old=next((o for o in prior['outputs'] if o['name']==name and o['route']=='smooth_minus12' and o['scale']==scale),None)
                path=PARENT/'evaluation'/old['native'] if old else run/'evaluation'/name/'reference.png'
                sheet.paste(Image.open(path).convert('RGB').resize((cell,cell),Image.Resampling.LANCZOS),(label+col*cell,r*height+35))
                draw.text((label+col*cell+4,r*height+6),'ref' if scale is None else 'scale '+str(scale),fill=(0,0,0))
        sheet.save(sheets/(name+'.jpg'),quality=94)
    source_scores={n:{k:dict(age=v['age'],detected=v['feature'] is not None) for k,v in kinds.items()} for n,kinds in sources.items()}
    write_json(run/'assessment.json',dict(age_model_sha256=MODEL_SHA256,age_model_source=MODEL_SOURCE,
        native_pngs_verified=pngs,sources=source_scores,curves=curves,outputs=scored,
        note='Internal development diagnostics only. Apparent-age and SFace are proxies; no candidate selection, held-out improvement or numerical-age accuracy claim. 75 extrapolates the official UI.'))
    print('INTERNAL_ASSESSMENT_DONE',pngs,flush=True)


if __name__=='__main__':main()
