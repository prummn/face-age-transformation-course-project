"""Conservative local AAF age-head split; never admits GAN texture data.

Includes children as age-recognition negatives, keeps publisher validation
protected, and blocks matches to the existing FFHQ/source universe. Neither
images nor recognition features are intended for redistribution.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np

from e4e_controller_study import ROOT, NATIVE, DEV, RESERVE, sha256, write_json

AAF = ROOT/'deployment/asia-adaptation/20261126-aaf'
AUDIT = AAF/'audit-native-v2'
COMMON = ROOT/'deployment/age-quality-final/common-audit-20261124'


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args(); out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False); (out/'images').mkdir()
    started = time.monotonic(); cv2.setNumThreads(2)
    archive = AAF/'All-Age-Faces Dataset.zip'
    if sha256(archive) != '0dcebf92031e43b987d78fb3621ab7f0bcb3af62aaf8871de060681c1f08db77':
        raise ValueError('Uploaded archive changed')
    detector_path = ROOT/'deployment/model-files/face-age/models/yunet/face_detection_yunet_2023mar.onnx'
    face_path = ROOT/'deployment/gan-research/face_recognition_sface_2021dec.onnx'
    detector = cv2.FaceDetectorYN.create(str(detector_path), '', (256,256), .8, .3, 100)
    recognizer = cv2.FaceRecognizerSF.create(str(face_path), '')
    def face_feature(bgr):
        frame = cv2.resize(bgr, (256,256), interpolation=cv2.INTER_AREA)
        _, faces = detector.detect(frame)
        if faces is None: return None, 'no_face'
        faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True); f=faces[0]
        if len(faces)>1 and faces[1][2]*faces[1][3]>f[2]*f[3]/6: return None, 'multiple_faces'
        if min(f[2:4])<60: return None, 'small_face'
        left,top = max(0,int(f[0])),max(0,int(f[1])); right,bottom = min(256,int(f[0]+f[2])),min(256,int(f[1]+f[3]))
        crop=frame[top:bottom,left:right]
        if not crop.size or cv2.Laplacian(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()<30:
            return None, 'blur'
        value=recognizer.feature(recognizer.alignCrop(frame,f)).ravel()
        value/=np.linalg.norm(value)+1e-12
        return value, None
    # All pre-existing features are used only as a conservative exclusion index.
    common=json.loads((COMMON/'common-groups.json').read_text())
    known=np.load(COMMON/'features.npz',allow_pickle=False)['features']
    if len(common)!=len(known):raise ValueError('Exclusion index mismatch')
    known_names={r['name'] for r in common};extra=[];extra_names=[]
    protected=rows(NATIVE/'train-resolved.jsonl')+rows(NATIVE/'eval.jsonl')+rows(NATIVE/'external.jsonl')+json.loads(DEV.read_text())
    unseen=json.loads(RESERVE.read_text())
    unseen_names={r['name'] for r in unseen}; unseen_hashes={r.get(k) for r in unseen for k in ['sha256','reference_sha256']}
    seen=set()
    for r in protected:
        if r['name'] in known_names or r['name'] in seen: continue
        if r['name'] in unseen_names or r.get('reference_sha256') in unseen_hashes:raise ValueError('Would read reserve')
        seen.add(r['name']); path=Path(r.get('reference_path',r.get('image_path')))
        expected=r.get('reference_sha256',r.get('sha256'))
        if sha256(path)!=expected:raise ValueError('Changed exclusion image')
        feature,_=face_feature(cv2.imread(str(path)))
        if feature is not None:extra.append(feature);extra_names.append(r['name'])
    universe=np.concatenate([known,np.asarray(extra,dtype=np.float32)],axis=0) if extra else known
    print('EXCLUSION_INDEX',len(known),len(extra),flush=True)
    candidates=rows(AUDIT/'records.jsonl'); parent=list(range(len(candidates)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def join(i,j):
        a,b=sorted([find(i),find(j)]);parent[b]=a
    exact={}
    for i,r in enumerate(candidates):
        for kind in ['original','aligned']:
            key=r[kind]['pixel_sha256']
            if key in exact:join(i,exact[key])
            else:exact[key]=i
    exact_groups=defaultdict(list)
    for i,r in enumerate(candidates):exact_groups[find(i)].append(i)
    conflicts=set()
    for members in exact_groups.values():
        if len({candidates[i]['publisher_age'] for i in members})>1 or len({candidates[i]['publisher_gender'] for i in members})>1:
            conflicts.update(members)
    cache={};rejected=[];active=[];features=[];hashes=[]
    with zipfile.ZipFile(archive) as z:
        for i,r in enumerate(candidates):
            if i in conflicts:rejected.append(dict(name=r['name'],reason='exact_label_conflict'));continue
            original=z.read(r['original']['member']); aligned=z.read(r['aligned']['member'])
            if hashlib.sha256(original).hexdigest()!=r['original']['sha256'] or hashlib.sha256(aligned).hexdigest()!=r['aligned']['sha256']:
                raise ValueError('Changed archive member')
            bgr=cv2.imdecode(np.frombuffer(original,np.uint8),cv2.IMREAD_COLOR);feature,reason=face_feature(bgr)
            if reason:rejected.append(dict(name=r['name'],reason=reason));continue
            image=cv2.resize(cv2.imdecode(np.frombuffer(aligned,np.uint8),cv2.IMREAD_COLOR),(256,256),interpolation=cv2.INTER_AREA)
            gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(32,32));dct=cv2.dct(gray.astype(np.float32))[:8,:8].ravel()[1:]
            phash=dct>np.median(dct)
            path=out/'images'/(Path(r['name']).stem+'.png');cv2.imwrite(str(path),image,[cv2.IMWRITE_PNG_COMPRESSION,2])
            cache[i]=dict(image_path=str(path),sha256=sha256(path));active.append(i);features.append(feature);hashes.append(phash)
            if len(active)%250==0:print('AAF_FEATURES',len(active),'/',len(candidates),'seconds',round(time.monotonic()-started,1),flush=True)
    matrix=np.asarray(features,dtype=np.float32);near_conflicts=set();blocked=set();phash=np.asarray(hashes)
    for start in range(0,len(matrix),256):
        stop=min(start+256,len(matrix));similarity=matrix[start:stop]@matrix.T
        for local,j in zip(*np.where(similarity>=.4)):
            i=start+int(local);j=int(j)
            if j>=i:continue
            ai,aj=active[i],active[j];join(ai,aj)
            # Near-identical views with incompatible age/sex labels are noisy;
            # different-time views of a candidate identity need not share age.
            if (similarity[local,j]>=.85 or np.count_nonzero(phash[i]!=phash[j])<=8) and (
                abs(candidates[ai]['publisher_age']-candidates[aj]['publisher_age'])>3 or candidates[ai]['publisher_gender']!=candidates[aj]['publisher_gender']):
                near_conflicts.update([ai,aj])
        prior=matrix[start:stop]@universe.T
        for i in np.flatnonzero(prior.max(1)>=.4):blocked.add(active[start+int(i)])
    groups=defaultdict(list)
    for i in active:groups[find(i)].append(i)
    split={'train':[],'val':[]}
    for members in groups.values():
        reason='touches_prior_source_universe' if set(members)&blocked else ('near_label_conflict' if set(members)&near_conflicts else None)
        val=any(candidates[i]['split']=='val' for i in members)
        gid='aaf_source_'+hashlib.sha256('|'.join(sorted(candidates[i]['name'] for i in members)).encode()).hexdigest()[:16]
        selected=set()
        for i in sorted(members,key=lambda i:candidates[i]['name']):
            r=candidates[i];why=reason
            if not why and val and r['split']!='val':why='component_touches_publisher_validation'
            key=r['original']['pixel_sha256']
            if not why and key in selected:why='within_component_exact_duplicate'
            if why:rejected.append(dict(name=r['name'],reason=why));continue
            selected.add(key)
            split['val' if val else 'train'].append(dict(name='aaf_'+Path(r['name']).stem,publisher_age=r['publisher_age'],publisher_gender=r['publisher_gender'],
                age_kind=r['age_kind'],identity_group=gid,source='AAF author-linked archive',source_sha256=r['original']['sha256'],
                training_authorized_purpose='Age prediction research only',texture_training_eligible=False,**cache[i]))
    if {r['identity_group'] for r in split['train']}&{r['identity_group'] for r in split['val']}:raise ValueError('Group overlap')
    for s,rr in split.items():write_json(out/(s+'.json'),rr)
    def summary(rr):return dict(images=len(rr),groups=len({r['identity_group'] for r in rr}),age_counts=dict(Counter(str(r['publisher_age']) for r in rr)),age65plus=sum(r['publisher_age']>=65 for r in rr),under18=sum(r['publisher_age']<18 for r in rr))
    write_json(out/'audit.json',dict(archive_sha256=sha256(archive),source_metadata_sha256=sha256(AUDIT/'records.jsonl'),detector_sha256=sha256(detector_path),sface_sha256=sha256(face_path),
        split={s:summary(rr) for s,rr in split.items()},all_source_rows=len(candidates),exclusion_index=len(universe),new_exclusion_names=extra_names,
        identity_cosine_threshold=.4,near_duplicate_conflict_rule='cos>=.85 or pHash distance<=8 within connected identity graph; age difference>3 or sex disagreement',
        rejections=dict(Counter(r['reason'] for r in rejected)),seconds=time.monotonic()-started,reserve_photos_read=0,
        limitations=['Conservative SFace components are not verified identities.','Publisher ages are unverified labels; robust LDL/Huber planned, not exact chronological truth.',
            '41 reserve photos never opened. No existing embeddings for them; cross-dataset identity exclusion against this new AAF pool remains unverified. Do not later call them identity-blind tests without a separate audit.',
            'Aligned low-resolution images only support age recognition; no GAN texture or reconstruction training admission.']))
    write_json(out/'rejected.json',rejected)
    np.savez_compressed(out/'features-local-only.npz',features=matrix,indices=np.array(active))
    (out/'DONE').write_text('Local age-head data prepared; no generation data admission\n')
    print('AAF_AGE_READY',json.dumps({s:summary(rr) for s,rr in split.items()}),round(time.monotonic()-started,1),flush=True)


if __name__=='__main__':main()
