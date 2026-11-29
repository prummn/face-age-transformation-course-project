"""CPU scoring and transparent review of the six-face age/attribute diagnostic."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import statistics
import time

from probe_inversion import sha256, write_json
from e4e_age_attribute_pilot import ROOT, PARENT, ROUTES, TARGETS
from check_independent_age import MODEL_SHA256, MODEL_SOURCE, MEAN, STD

PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>年龄跨度与胡须保留对照</title><style>body{font:16px/1.6 system-ui;margin:20px;background:#f3f4ef;color:#26392f}main{max-width:1800px;margin:auto}select,button{font:inherit;padding:8px}label{margin-right:20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}figure{margin:0;background:white;padding:10px}img{width:100%;aspect-ratio:1;object-fit:contain}small{display:block}a{color:#295e45}.bad{color:#a23423}.unavailable{background:#f8e9df}.empty{aspect-ratio:1;display:flex;align-items:center;justify-content:center;text-align:center;padding:12px;box-sizing:border-box;color:#922e20;font-weight:600}#curve{white-space:pre-wrap;font:14px/1.7 monospace}#credit{overflow-wrap:anywhere}@media(max-width:600px){body{margin:10px}.grid{grid-template-columns:1fr 1fr}}</style>
<main><h1>中间年龄与原照特征</h1><p><a href="/age-e4e-timeline/">原基线轨迹</a> · 本页是六张开发图的小对照，全部为原始模型输出。</p>
<label>照片 <select id="person"></select></label><label>区域 <select id="region"><option value="preview">全脸</option><option value="mouth">原生嘴周</option></select></label>
<h2>参考年龄检索诊断</h2><p><strong>本轮尚未证明不同目标有足够、可辨的年龄变化。</strong>这些候选是强度扫描后按估龄检索的结果。分数接近不代表外观达到目标年龄；参考估龄与目标相差超过五岁，或重复命中同一输出时，直接显示未覆盖／复用，不再把同一张图排成多个年龄结果。原始候选仍可下载核对。</p><div class="grid" id="ages"></div>
<h2>老化时保留原照特征</h2><label>老化强度 <select id="strength"><option>0</option><option>2.5</option><option>5</option><option>7.5</option><option selected>10</option></select></label><p>对比原基线、保留两个胡须相关特征、再增加一个外观特征。名字指处理方式，不保证成功去胡须；原生嘴周可检查副作用。</p><div class="grid" id="attributes"></div>
<h2>检查全部强度</h2><label>强度 <select id="dense"></select></label><div class="grid" id="detail"></div><p id="curve"></p><p id="credit"></p></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent),$=x=>document.getElementById(x),fmt=x=>x==null?'未检出':x.toFixed(1);
const labels={smooth_minus12:'原基线',source_beard:'保留胡须相关特征',source_beard_presentation:'再保留一个外观特征'};
data.cases.forEach(c=>$('person').add(new Option(c.name,c.name)));data.scales.forEach(s=>$('dense').add(new Option(s,s)));$('dense').value='-3';
function card(label,item){const f=document.createElement('figure'),im=document.createElement('img'),cap=document.createElement('figcaption'),m=document.createElement('small'),a=document.createElement('a'),b=document.createElement('a');im.src=item[$('region').value];im.alt=label;cap.textContent=label;m.textContent='参考估龄 '+fmt(item.age)+(item.scale==null?'':' · 强度 '+item.scale)+(item.source_cosine==null?'':' · 身份 '+item.source_cosine.toFixed(3));a.href=item.native;a.download='';a.textContent='下载原始1024 PNG';b.href=item.color;b.download='';b.textContent=' · 保色1024';f.append(im,cap,m,a);if(item.color)f.append(b);return f}
function ageCard(n,o){let f;if(n.display_status==='proxy_candidate'){f=card('检索目标 '+n.target+'岁：参考候选',o);const m=document.createElement('small');m.textContent='参考值相差 '+n.error.toFixed(1)+'岁，未验证年龄特征跨度'+(n.shared_targets.length?'；同一输出也被检索给 '+n.shared_targets.join('／')+'岁':'');f.append(m)}else{f=document.createElement('figure');f.className='unavailable';const box=document.createElement('div'),cap=document.createElement('figcaption'),m=document.createElement('small'),a=document.createElement('a');box.className='empty';box.textContent=n.display_status==='uncovered'?'未覆盖该目标年龄':'未获得独立输出';cap.textContent='检索目标 '+n.target+'岁';m.textContent='最近候选参考估龄 '+fmt(n.age)+'岁'+(n.display_status==='uncovered'?'，相差 '+n.error.toFixed(1)+'岁':'；与 '+n.representative_target+'岁命中同一张图');a.href=o.native;a.download='';a.textContent='下载检索候选核对';f.append(box,cap,m,a)}f.dataset.target=n.target;f.dataset.status=n.display_status;return f}
function render(){const c=data.cases.find(c=>c.name===$('person').value);$('ages').replaceChildren(card('原照',c.reference));for(const n of c.nearest){const o=c.outputs.find(o=>o.native===n.native);$('ages').append(ageCard(n,o))}$('attributes').replaceChildren(card('原照',c.reference));for(const r of data.routes){const o=c.outputs.find(o=>o.route===r&&o.scale===Number($('strength').value));$('attributes').append(card(labels[r],o))}$('detail').replaceChildren(card('原照',c.reference),card('原基线密集扫描',c.outputs.find(o=>o.route===data.routes[0]&&o.scale===Number($('dense').value))));$('curve').textContent=c.outputs.filter(o=>o.route===data.routes[0]).map(o=>o.scale+': '+fmt(o.age)).join(' | ');$('credit').replaceChildren();const a=document.createElement('a');a.href=c.credit.photo_url;a.textContent=c.credit.author+' · '+c.credit.license;a.rel='noopener';a.target='_blank';$('credit').append(a)}['person','region','strength','dense'].forEach(x=>$(x).onchange=render);render();</script></html>'''


def annotate_retrieval(nearest):
    """Expose unavailable targets and identical outputs instead of filling slots."""
    groups = defaultdict(list)
    for row in nearest:
        groups[row['sha256']].append(row)
    for group in groups.values():
        representative = min(group, key=lambda r: (r['error'], r['target']))
        for row in group:
            row['shared_targets'] = [r['target'] for r in group if r is not row]
            row['representative_target'] = representative['target']
            row['display_status'] = ('uncovered' if not row['within5'] else
                'reused_output' if row is not representative else 'proxy_candidate')


def main():
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageDraw
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run', type=Path); a = p.parse_args()
    run = a.run.resolve(); started = time.monotonic()
    exp = json.loads((run/'experiment.json').read_text())
    if exp['profile'] != 'e4e_age_attribute_diagnostic' or not (run/'DONE').exists():
        raise ValueError('Expected completed diagnostic')
    if not json.loads((run/'frozen-verification.json').read_text())['equal']:
        raise ValueError('Frozen parameters changed')
    report = json.loads((run/'evaluation/report.json').read_text())
    if len(report['outputs']) != exp['expected_outputs']: raise ValueError('Incomplete outputs')
    model = ROOT/'deployment/asia-adaptation/20261123/mivolo_v2_age.onnx'
    if sha256(model) != MODEL_SHA256: raise ValueError('Age model changed')
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 2; opt.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opt, providers=['CPUExecutionProvider'])
    det = cv2.FaceDetectorYN.create(str(ROOT/'deployment/model-files/face-age/models/yunet/face_detection_yunet_2023mar.onnx'), '', (256, 256), .65, .3, 100)
    cv2.setNumThreads(2); body = (np.zeros((3, 384, 384), np.float32)-MEAN)/STD
    def predict(path):
        bgr = cv2.imread(str(path))
        if bgr is None: raise ValueError('Cannot decode image')
        _, faces = det.detect(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA))
        if faces is None: return None
        x, y, w, h = max(faces, key=lambda f: f[2]*f[3])[:4]; sx, sy = bgr.shape[1]/256, bgr.shape[0]/256
        crop = bgr[max(0, round(y*sy)):round((y+h)*sy), max(0, round(x*sx)):round((x+w)*sx)]
        if not crop.size: return None
        h, w = crop.shape[:2]; ratio = 384/max(h, w); tw, th = round(w*ratio), round(h*ratio)
        rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (tw, th))
        frame = np.zeros((384, 384, 3), np.uint8); left, top = (384-tw)//2, (384-th)//2
        frame[top:top+th, left:left+tw] = rgb
        face = (frame.transpose(2, 0, 1).astype(np.float32)/255-MEAN)/STD
        age = float(session.run(['age'], {'faces_bodies': np.concatenate([face, body], 0)[None]})[0].item())
        if not np.isfinite(age): raise ValueError('Non-finite age')
        return age
    agepath = run/'apparent-ages.json'; stored = json.loads(agepath.read_text()) if agepath.exists() else {}
    if stored and stored['model_sha256'] != MODEL_SHA256: raise ValueError('Scoring cache model changed')
    ages = stored.get('items', {}); parent = json.loads((PARENT/'summary.json').read_text())
    cache = {}; checks = []
    for i, o in enumerate(report['outputs']):
        path = run/'evaluation'/o['native']
        if sha256(path) != o['sha256']: raise ValueError('Output hash changed')
        for key in ['native', 'preserved']:
            with Image.open(run/'evaluation'/o[key]) as im:
                im.load()
                if im.size != (1024, 1024) or im.format != 'PNG': raise ValueError('Invalid PNG')
        old = ages.get(o['native'])
        if old and old['sha256'] != o['sha256']: raise ValueError('Scoring cache image changed')
        age = old['age'] if old else (cache[o['sha256']] if o['sha256'] in cache else predict(path))
        cache[o['sha256']] = age; ages[o['native']] = dict(sha256=o['sha256'], age=age)
        checks.append(dict(native=o['native'], raw_sha256=o['sha256'], color_sha256=sha256(run/'evaluation'/o['preserved'])))
        if (i+1) % 12 == 0:
            write_json(agepath, dict(model_sha256=MODEL_SHA256, model_source=MODEL_SOURCE, items=ages))
            print('SCORED', i+1, flush=True)
    write_json(agepath, dict(model_sha256=MODEL_SHA256, model_source=MODEL_SOURCE, items=ages))
    gallery = run/'gallery'; gallery.mkdir(exist_ok=True)
    native_link = gallery/'native'
    if not native_link.exists(): native_link.symlink_to(run/'evaluation', target_is_directory=True)
    elif native_link.resolve() != run/'evaluation': raise ValueError('Preserve existing gallery link')
    def assets(relative):
        path = run/'evaluation'/relative; folder = gallery/'previews'/Path(relative).parent; folder.mkdir(parents=True, exist_ok=True)
        preview = folder/(path.stem+'.jpg'); mouth = folder/(path.stem+'_mouth.png')
        with Image.open(path) as im:
            im.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS).save(preview, quality=94)
            im.crop((320, 570, 704, 954)).save(mouth)
        return dict(preview=str(preview.relative_to(gallery)), mouth=str(mouth.relative_to(gallery)), native='native/'+relative)
    cases = []; retrieval = []; attributes = []; curves = []
    for record in report['records']:
        name = record['name']; outputs = []
        for o in report['outputs']:
            if o['name'] != name: continue
            item = dict(o, age=ages[o['native']]['age'], **assets(o['native']))
            item['color'] = 'native/'+o['preserved']; outputs.append(item)
        dense = [o for o in outputs if o['route'] == ROUTES[0] and o['age'] is not None]
        sparse = [o for o in dense if o['scale'] in [-5, 0, 2.5, 5, 7.5, 10]]
        nearest = []
        for target in TARGETS:
            key = lambda o: (abs(o['age']-target), abs(o['scale']))
            best = min(dense, key=key); coarse = min(sparse, key=key)
            item = dict(name=name, target=target, native=best['native'], sha256=best['sha256'], scale=best['scale'], age=best['age'],
                error=abs(best['age']-target), within5=abs(best['age']-target) <= 5,
                sparse_error=abs(coarse['age']-target), sparse_scale=coarse['scale'], sparse_age=coarse['age'])
            nearest.append(item); retrieval.append(item)
        annotate_retrieval(nearest)
        curves.append(dict(name=name, adjacent_proxy_reversals=sum(b['age'] < a['age'] for a, b in zip(dense, dense[1:])),
            max_negative_adjacent_proxy_jump=max(b['age']-a['age'] for a, b in zip(dense, dense[1:]) if b['scale'] <= 0)))
        for scale in [7.5, 10]:
            baseline = next(o for o in outputs if o['route'] == ROUTES[0] and o['scale'] == scale)
            for route in ROUTES[1:]:
                candidate = next(o for o in outputs if o['route'] == route and o['scale'] == scale)
                attributes.append(dict(name=name, route=route, scale=scale,
                    identity_change=candidate['source_cosine']-baseline['source_cosine'] if candidate['source_cosine'] is not None and baseline['source_cosine'] is not None else None,
                    age_change=candidate['age']-baseline['age'] if candidate['age'] is not None and baseline['age'] is not None else None))
        reference = dict(assets(name+'/reference.png'), age=parent['source_ages'][name])
        cases.append(dict(name=name, reference=reference, credit=record['source_metadata'], outputs=outputs, nearest=nearest))
    comparison = {}
    for route in ROUTES[1:]:
        rows = [r for r in attributes if r['route'] == route]
        ids = [r['identity_change'] for r in rows if r['identity_change'] is not None]
        ag = [r['age_change'] for r in rows if r['age_change'] is not None]
        comparison[route] = dict(conditions=len(rows), missing_identity=sum(r['identity_change'] is None for r in rows),
            identity_mean_change=statistics.mean(ids) if ids else None, identity_worst_change=min(ids) if ids else None,
            identity_drop_gt002=sum(v < -.02 for v in ids), mean_absolute_age_change=statistics.mean(map(abs, ag)) if ag else None)
    summary_path = run/'diagnostic-summary.json'
    previous_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    manual_path = run/'manual-visual-review.json'
    reviewed = manual_path.exists() and json.loads(manual_path.read_text()).get('completed', False)
    write_json(summary_path, dict(retrieval=retrieval, curves=curves, attribute_comparisons=comparison,
        attribute_rows=attributes, sparse_proxy_mae=statistics.mean(r['sparse_error'] for r in retrieval),
        dense_proxy_mae=statistics.mean(r['error'] for r in retrieval), sparse_within5=sum(r['sparse_error'] <= 5 for r in retrieval),
        dense_within5=sum(r['within5'] for r in retrieval), targets=len(retrieval),
        scoring_seconds=previous_summary.get('scoring_seconds', time.monotonic()-started),
        calibration_and_scoring_same_estimator=True, independently_validated_age_control=False,
        no_automatic_promotion=True, manual_visual_review_pending=not reviewed))
    grouped = defaultdict(list)
    for row in retrieval:
        grouped[(row['name'], row['sha256'])].append(row)
    write_json(run/'retrieval-audit.json', dict(target_slots=len(retrieval),
        distinct_candidates=len(grouped),
        repeated_output_groups=[dict(name=name, sha256=digest, targets=[r['target'] for r in rows],
            candidate_age=rows[0]['age'], scale=rows[0]['scale'])
            for (name, digest), rows in grouped.items() if len(rows) > 1],
        display_status_counts={status:sum(r['display_status'] == status for r in retrieval)
            for status in ['proxy_candidate', 'uncovered', 'reused_output']},
        caveat='Even distinct candidates within five estimated years have not passed perceptual age-span validation.',
        new_inference=False, original_outputs_unchanged=True))
    data = dict(cases=cases, routes=ROUTES, scales=exp['scales'])
    (gallery/'index.html').write_text(PAGE.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('<', r'\u003c')))
    for filename, route_names, scales in [('attribute-contact.jpg', ROUTES, [10]), ('intermediate-contact.jpg', ROUTES[:1], [-5, -4, -3.5, -3, -2, 0])]:
        chosen = report['records'][:4]; cols = 1+len(route_names)*len(scales)
        sheet = Image.new('RGB', (cols*256, len(chosen)*282), 'white'); draw = ImageDraw.Draw(sheet)
        for row, record in enumerate(chosen):
            name = record['name']; paths = [(name+'/reference.png', name+' source')]
            for scale in scales:
                for route in route_names:
                    o = next(o for o in report['outputs'] if o['name'] == name and o['route'] == route and o['scale'] == scale)
                    paths.append((o['native'], route+' '+str(scale)))
            for col, (path, label) in enumerate(paths):
                with Image.open(run/'evaluation'/path) as im:
                    sheet.paste(im.resize((256, 256)), (col*256, row*282+26))
                draw.text((col*256+3, row*282+4), label, fill='black')
        sheet.save(run/filename, quality=94)
    write_json(run/'artifact-validation.json', dict(outputs=len(checks), raw_and_color_png1024=True, hashes=checks))
    shutil.copy2(Path(__file__), run/'source'/('analysis-'+Path(__file__).name))
    link = ROOT/'原型/age-e4e-age-attribute-review'
    if link.is_symlink():
        if link.resolve() != gallery: raise ValueError('Preserve prior review')
    elif link.exists(): raise ValueError('Preserve prior path')
    else: link.symlink_to(gallery, target_is_directory=True)
    write_json(run/'publication.json', dict(report_sha256=sha256(run/'evaluation/report.json'),
        scores_sha256=sha256(agepath), page_sha256=sha256(gallery/'index.html'), new_training=False,
        public_path='/age-e4e-age-attribute-review/'))
    print('PUBLISHED /age-e4e-age-attribute-review/', flush=True)


if __name__ == '__main__': main()
