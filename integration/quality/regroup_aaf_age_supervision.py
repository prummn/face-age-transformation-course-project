"""Reuse AAF QC/features; prevent weak similarity chains becoming identities.

Keep the old0.4 direct exclusion against the entire prior source universe.
Within AAF,0.6 links components,0.5 directly protects publisher validation,
and perceptual near duplicates are also linked. These are heuristic source
groups, not a claim of complete cross-age identity isolation.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from prepare_aaf_age_supervision import ROOT,NATIVE,DEV,RESERVE,COMMON,AUDIT,sha256,write_json,rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    previous=a.previous.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(2);records=rows(AUDIT/'records.jsonl');cache=np.load(previous/'features-local-only.npz',allow_pickle=False)
    values=cache['features'];indices=cache['indices'];rr=[records[int(i)] for i in indices];n=len(rr)
    mapping=json.loads((COMMON/'common-groups.json').read_text());known=np.load(COMMON/'features.npz',allow_pickle=False)['features'];known_names={r['name'] for r in mapping}
    detector=cv2.FaceDetectorYN.create(str(ROOT/'deployment/model-files/face-age/models/yunet/face_detection_yunet_2023mar.onnx'),'',(256,256),.8,.3,100)
    sf=cv2.FaceRecognizerSF.create(str(ROOT/'deployment/gan-research/face_recognition_sface_2021dec.onnx'),'')
    all_native=rows(NATIVE/'train-resolved.jsonl')+rows(NATIVE/'eval.jsonl')+rows(NATIVE/'external.jsonl')+json.loads(DEV.read_text())
    reserve_names={r['name'] for r in json.loads(RESERVE.read_text())};seen=set();extra=[]
    for r in all_native:
        name=r['name']
        if name in known_names or name in seen:continue
        if name in reserve_names:raise ValueError('Would read reserve')
        seen.add(name);path=Path(r.get('reference_path',r.get('image_path')))
        if sha256(path)!=r.get('reference_sha256',r.get('sha256')):raise ValueError('Changed reference')
        frame=cv2.resize(cv2.imread(str(path)),(256,256),interpolation=cv2.INTER_AREA);_,faces=detector.detect(frame)
        if faces is None:continue
        f=max(faces,key=lambda f:f[2]*f[3]);v=sf.feature(sf.alignCrop(frame,f)).ravel();v/=np.linalg.norm(v)+1e-12;extra.append(v)
    universe=np.concatenate([known,np.array(extra,dtype=np.float32)],0)
    parent=list(range(n));phashes=[]
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def join(i,j):
        x,y=sorted([find(i),find(j)]);parent[y]=x
    exact={};paths=[]
    for i,r in enumerate(rr):
        for kind in ['original','aligned']:
            key=r[kind]['pixel_sha256']
            if key in exact:join(i,exact[key])
            else:exact[key]=i
        path=previous/'images'/(Path(r['name']).stem+'.png');gray=cv2.resize(cv2.imread(str(path),cv2.IMREAD_GRAYSCALE),(32,32));dct=cv2.dct(gray.astype(np.float32))[:8,:8].ravel()[1:]
        phashes.append(dct>np.median(dct));paths.append(path)
    phashes=np.array(phashes);blocked=set();noisy=set();val_indices=[i for i,r in enumerate(rr) if r['split']=='val'];val_matrix=values[val_indices];val_cross=set()
    for start in range(0,n,256):
        v=values[start:start+256];s=v@values.T
        for local,j in zip(*np.where(s>=.4)):
            i=start+int(local);j=int(j)
            if j>=i:continue
            distance=np.count_nonzero(phashes[i]!=phashes[j]);near=distance<=8
            if s[local,j]>=.6 or near:join(i,j)
            if (s[local,j]>=.85 or near) and (abs(rr[i]['publisher_age']-rr[j]['publisher_age'])>3 or rr[i]['publisher_gender']!=rr[j]['publisher_gender']):noisy.update([i,j])
        prior=(v@universe.T).max(1)
        blocked.update(start+int(i) for i in np.flatnonzero(prior>=.4))
        vc=(v@val_matrix.T).max(1)
        val_cross.update(start+int(i) for i in np.flatnonzero(vc>=.5) if rr[start+int(i)]['split']=='train')
    components=defaultdict(list)
    for i in range(n):components[find(i)].append(i)
    splits={'train':[],'val':[]};rejected=[]
    for members in components.values():
        has_val=any(rr[i]['split']=='val' for i in members)
        reason='direct_or_component_prior_source_match' if set(members)&blocked else 'near_duplicate_label_conflict' if set(members)&noisy else None
        gid='aaf_precision_'+hashlib.sha256('|'.join(sorted(rr[i]['name'] for i in members)).encode()).hexdigest()[:16];kept=set()
        for i in sorted(members,key=lambda i:rr[i]['name']):
            r=rr[i];why=reason
            if not why and r['split']=='train' and (has_val or i in val_cross):why='publisher_validation_protection'
            key=r['original']['pixel_sha256']
            if not why and key in kept:why='exact_duplicate'
            if why:rejected.append(dict(name=r['name'],reason=why));continue
            kept.add(key);splits['val' if has_val else 'train'].append(dict(name='aaf_'+Path(r['name']).stem,publisher_age=r['publisher_age'],publisher_gender=r['publisher_gender'],
                age_kind=r['age_kind'],identity_group=gid,source='AAF author-linked archive',source_sha256=r['original']['sha256'],image_path=str(paths[i]),sha256=sha256(paths[i]),
                training_authorized_purpose='Age prediction research only',texture_training_eligible=False))
    if {r['identity_group'] for r in splits['train']}&{r['identity_group'] for r in splits['val']}:raise ValueError('Group overlap')
    summary=lambda rows:dict(images=len(rows),groups=len({r['identity_group'] for r in rows}),under18=sum(r['publisher_age']<18 for r in rows),age65plus=sum(r['publisher_age']>=65 for r in rows),age_counts=dict(Counter(str(r['publisher_age']) for r in rows)))
    for split,data in splits.items():write_json(out/(split+'.json'),data)
    prior_audit=json.loads((previous/'audit.json').read_text())
    audit=dict(previous_audit_sha256=sha256(previous/'audit.json'),reused_feature_sha256=sha256(previous/'features-local-only.npz'),
        source_metadata_sha256=sha256(AUDIT/'records.jsonl'),archive_sha256=prior_audit['archive_sha256'],
        split={s:summary(r) for s,r in splits.items()},qc_passed=n,exclusion_index=len(universe),
        grouping=dict(component_cosine_min=.6,perceptual_distance_max=8,prior_direct_exclusion_min=.4,publisher_val_direct_exclusion_min=.5),
        component_count=len(components),largest_components=sorted([len(x) for x in components.values()],reverse=True)[:10],
        initial_qc_rejections={k:v for k,v in prior_audit['rejections'].items() if k in ['blur','exact_label_conflict','multiple_faces','no_face','small_face']},
        rejections=dict(Counter(r['reason'] for r in rejected)),reserve_photos_read=0,
        limitations=prior_audit['limitations']+['The initial0.4 transitive graph collapsed10697 images. New0.6 components and0.5 direct AAF validation exclusion are heuristic precision rules chosen before model training, not verified identities or a guarantee of no residual same-person overlap. Existing FFHQ/source direct exclusion remains0.4.'])
    write_json(out/'audit.json',audit);write_json(out/'rejected.json',rejected)
    (out/'DONE').write_text('Precision-source heuristic split for local age-head research; not verified identities\n')
    print('AAF_REGROUP_READY',json.dumps(audit),flush=True)


if __name__=='__main__':main()
