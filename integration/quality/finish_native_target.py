"""CPU-only audit and direct-target review; preserve every compatibility control."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import statistics
import time

from native_age_pilot import ROOT, sha256, write_json, validate
from check_independent_age import MODEL_SHA256, MODEL_SOURCE, MEAN, STD

PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
body{font:16px/1.6 system-ui;margin:24px;background:#f3f5f7;color:#19232c}main{max-width:1450px;margin:auto;min-width:0}h1{font-size:26px}a{color:#215cad}select,button{font:inherit;padding:7px}select{display:block;width:100%;max-width:100%;box-sizing:border-box}section{background:white;padding:16px;margin:22px 0;border-radius:10px}.grid{display:grid;grid-template-columns:repeat(var(--columns,6),minmax(175px,1fr));gap:10px;overflow:auto}figure{margin:0}img{display:block;width:100%;max-width:1024px}figcaption{font-size:14px}small{color:#4c5965}.notice{background:#fff2d9;padding:12px;border-radius:7px}label{display:block;margin:4px 0}#cases h2{font-size:18px}.stats{font-size:14px;color:#465562}a:focus,select:focus{outline:3px solid #dda600}
</style><main><h1>同一人，直接输入 __TARGETS__ 岁</h1>
<p>__MODEL_DESCRIPTION__；所有输出直接生成，没有按估龄挑图。</p>
<p class="notice">这是可用性实验，不是已经通过的升级。目标数字代表输入条件；参考估龄不是人物真实年龄，也不能证明生成已达到该年龄。六张图是既有开发样本，不是独立盲测。源年龄固定使用此前 FairFace 伪标签。没有修脸、超分或原图像素回贴。</p>
<p id="verdict"></p><label>预处理／推理方式 <select id="variant"></select></label><label><input id="color" type="checkbox">可选原照保色（后处理）</label>
<p><small>__CONTROL_DESCRIPTION__ 点击图片打开原生 PNG；“下载 PNG”保存当前原始或保色版本。</small></p>
<p><a href="/age-e4e-age-attribute-review/">此前 e4e 控龄诊断</a> · <a href="/age-e4e-timeline/">此前自然度基线</a></p>
<div id="cases"></div><p class="stats" id="timing"></p><p>__ATTRIBUTION__</p></main>
<script>const data=__DATA__;
const labels=data.variant_labels;
const $=x=>document.getElementById(x);const fmt=x=>x==null?'未检出':x.toFixed(1);for(const v of data.variants){const o=document.createElement('option');o.value=v;o.textContent=labels[v];$('variant').append(o)}
function card(c,o,title){const f=document.createElement('figure');const raw='native/'+o.native;const p=$('color').checked&&o.preserved?'native/'+o.preserved:raw;const a=document.createElement('a');a.href=p;a.target='_blank';a.rel='noopener';const im=document.createElement('img');im.src=p;im.alt=c.name+' '+title;im.loading='lazy';im.width=512;im.height=512;a.append(im);f.append(a);const cap=document.createElement('figcaption');cap.textContent=title+' · 参考 '+fmt(o.age);f.append(cap);if(o.inference_seconds!=null){const s=document.createElement('small');s.textContent='模型 '+o.inference_seconds.toFixed(3)+'s';f.append(s)}const d=document.createElement('a');d.href=p;d.download=c.name+'_'+$('variant').value+'_'+title+'.png';d.textContent=' 下载 PNG';f.append(d);if(o.official_histogram){const h=document.createElement('a');h.href='native/'+o.official_histogram;h.target='_blank';h.rel='noopener';h.textContent=' 官方直方图版';f.append(h)}return f}
function render(){$('cases').replaceChildren();for(const c of data.cases){const s=document.createElement('section');const h=document.createElement('h2');h.textContent=c.name+' · 同龄参考条件 '+c.source_age+'（伪标签）';s.append(h);const g=document.createElement('div');g.className='grid';g.style.setProperty('--columns',data.conditions.length+1);g.append(card(c,c.reference,'输入'+data.native_size));const all=c.outputs.filter(x=>x.variant===$('variant').value);for(const k of data.conditions){const o=all.find(x=>x.condition===k);g.append(card(c,o,k==='same'?'同龄条件 '+c.source_age:'目标 '+k+(o.extrapolation?'（范围外）':'')))}s.append(g);const credit=document.createElement('p');const a=document.createElement('a');a.href=c.credit.photo_url;a.textContent='原照：'+c.credit.author+' · '+c.credit.license;a.target='_blank';a.rel='noopener';credit.append(a);s.append(credit);$('cases').append(s)}const m=data.summary[$('variant').value];$('timing').textContent='本配置：'+m.outputs+' 张；模型中位耗时 '+m.inference_median_seconds.toFixed(3)+'s；保存及保色中位耗时 '+m.request_median_seconds.toFixed(3)+'s。首次前向另计；不含排队、加载及网页传输。'}
$('variant').onchange=render;$('color').onchange=render;$('verdict').textContent=data.visual_verdict||'人工观察见研究记录；暂未晋升为线上默认。';render();</script></html>'''


def main():
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageDraw
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run', type=Path)
    p.add_argument('--parent', type=Path, help='Combine exact direct-target outputs of the same frozen HRFAE checkpoint')
    a = p.parse_args()
    run = a.run.resolve(); started = time.monotonic(); exp = validate(run)
    variants = exp['variants']; targets = exp['targets']; size = exp['output_size']
    if not (run/'DONE').exists(): raise ValueError('Worker incomplete')
    frozen = json.loads((run/'frozen-verification.json').read_text())
    if not frozen['equal'] or not all(r['equal'] for r in frozen['repeats']): raise ValueError('Model changed or repeat failed')
    report = json.loads((run/'evaluation/report.json').read_text())
    if len(report['outputs']) != exp['expected_outputs']: raise ValueError('Missing outputs')
    if a.parent:
        parent = a.parent.resolve(); previous = json.loads((parent/'evaluation/report.json').read_text())
        if exp['profile'] != 'native_numeric_age_hrfae' or validate(parent)['profile'] != exp['profile']:
            raise ValueError('Only combine the same HRFAE architecture')
        if json.loads((parent/'model-spec.json').read_text())['sha256'] != json.loads((run/'model-spec.json').read_text())['sha256']:
            raise ValueError('Different checkpoints')
        if previous['records'] != report['records']: raise ValueError('Different sources/conditions')
        own = {(o['name'],o['variant'],o['condition']):o for o in report['outputs']}; reused = []
        for o in previous['outputs']:
            key = (o['name'],o['variant'],o['condition'])
            if key in own:
                if o['sha256'] != own[key]['sha256']: raise ValueError('Repeated control differs')
                continue
            if sha256(parent/'evaluation'/o['native']) != o['sha256']: raise ValueError('Parent output changed')
            for field in ['native','preserved','official_histogram']:
                src = parent/'evaluation'/o[field]; dest = run/'evaluation'/o[field]
                if dest.exists():
                    if sha256(src) != sha256(dest): raise ValueError('Preserve existing output')
                else: os.link(src,dest)
            report['outputs'].append(dict(o,reused_from=str(parent))); reused.append(o['native'])
        targets = sorted({o['target'] for o in report['outputs'] if o['condition'] != 'same'})
        write_json(run/'merge-audit.json', dict(parent=str(parent),reused=len(reused),
            parent_report_sha256=sha256(parent/'evaluation/report.json'),original_report_sha256=sha256(run/'evaluation/report.json'),
            same_age_controls_exact=True,same_checkpoint=True,targets=targets,no_retrieval=True))
    write_json(run/'review-report.json', report)
    model = ROOT/'deployment/asia-adaptation/20261123/mivolo_v2_age.onnx'
    if sha256(model) != MODEL_SHA256: raise ValueError('Age model changed')
    cfg = ort.SessionOptions(); cfg.intra_op_num_threads = 2; cfg.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), cfg, providers=['CPUExecutionProvider'])
    det = cv2.FaceDetectorYN.create(str(ROOT/'deployment/model-files/face-age/models/yunet/face_detection_yunet_2023mar.onnx'), '', (256, 256), .65, .3, 100)
    rec = cv2.FaceRecognizerSF.create(str(ROOT/'deployment/gan-research/face_recognition_sface_2021dec.onnx'), '')
    cv2.setNumThreads(2); body = (np.zeros((3, 384, 384), np.float32)-MEAN)/STD
    def predict(path):
        bgr = cv2.imread(str(path))
        if bgr is None: raise ValueError('Cannot decode PNG')
        small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA); _, faces = det.detect(small)
        if faces is None: return dict(age=None, feature=None)
        face = max(faces, key=lambda f: f[2]*f[3]); x, y, w, h = face[:4]; sx, sy = bgr.shape[1]/256, bgr.shape[0]/256
        feat = rec.feature(rec.alignCrop(small, face)).ravel(); feat /= np.linalg.norm(feat)+1e-12
        crop = bgr[max(0, round(y*sy)):round((y+h)*sy), max(0, round(x*sx)):round((x+w)*sx)]
        if not crop.size: return dict(age=None, feature=feat.tolist())
        h, w = crop.shape[:2]; ratio = 384/max(h, w); tw, th = round(w*ratio), round(h*ratio)
        rgb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (tw, th))
        frame = np.zeros((384, 384, 3), np.uint8); left, top = (384-tw)//2, (384-th)//2
        frame[top:top+th, left:left+tw] = rgb
        tensor = (frame.transpose(2, 0, 1).astype(np.float32)/255-MEAN)/STD
        age = float(session.run(['age'], {'faces_bodies': np.concatenate([tensor, body], 0)[None]})[0].item())
        if not np.isfinite(age): raise ValueError('Non-finite age')
        return dict(age=age, feature=feat.tolist())
    cachepath = run/'cpu-scores.json'
    if a.parent and not cachepath.exists():
        shutil.copy2(a.parent.resolve()/'cpu-scores.json',cachepath)
    cache = json.loads(cachepath.read_text()) if cachepath.exists() else {}
    if cache and cache['age_model_sha256'] != MODEL_SHA256: raise ValueError('Changed estimator')
    scores = cache.get('items', {})
    def score(relative):
        path = run/'evaluation'/relative; digest = sha256(path)
        old = scores.get(relative)
        if old and old['sha256'] != digest: raise ValueError('Output changed')
        if not old: scores[relative] = dict(sha256=digest, **predict(path))
        return scores[relative]
    checks = []; cases = []
    for record in report['records']:
        name = record['name']; relative = name+'/reference.png'; source = score(relative); outputs = []
        for o in report['outputs']:
            if o['name'] != name: continue
            if sha256(run/'evaluation'/o['native']) != o['sha256']: raise ValueError('Hash mismatch')
            for key in ['native', 'preserved']+(['official_histogram'] if o.get('official_histogram') else []):
                with Image.open(run/'evaluation'/o[key]) as im:
                    im.load()
                    if im.size != (size, size) or im.format != 'PNG': raise ValueError('Non-native PNG')
            item = score(o['native']); cosine = None
            if item['feature'] is not None and source['feature'] is not None:
                cosine = float(np.dot(item['feature'], source['feature']))
            outputs.append(dict(o, age=item['age'], source_cosine=cosine,
                extrapolation=(not 20 <= o['target'] <= 69) if exp['profile'] == 'native_numeric_age_hrfae' else o.get('extrapolation',False)))
            checks.append(dict(native=o['native'], raw_sha256=o['sha256'], color_sha256=sha256(run/'evaluation'/o['preserved'])))
        cases.append(dict(name=name, credit=record['source_metadata'], source_age=record['source_age'],
            reference=dict(native=relative, age=source['age']), outputs=outputs))
        write_json(cachepath, dict(age_model_sha256=MODEL_SHA256, age_model_source=MODEL_SOURCE, items=scores))
        print('SCORED', name, flush=True)
    summary = {}; curves = []
    for variant in variants:
        outputs = [o for c in cases for o in c['outputs'] if o['variant'] == variant]
        target_outputs = [o for o in outputs if o['condition'] != 'same']; ageerrors = [abs(o['age']-o['target']) for o in target_outputs if o['age'] is not None]
        in_range_errors = [abs(o['age']-o['target']) for o in target_outputs if o['age'] is not None and not o.get('extrapolation', False)]
        cosines = [o['source_cosine'] for o in target_outputs if o['source_cosine'] is not None]
        same = [o for o in outputs if o['condition'] == 'same']
        summary[variant] = dict(outputs=len(outputs), targets=len(target_outputs), missing_age=sum(o['age'] is None for o in target_outputs),
            target_proxy_mae=statistics.mean(ageerrors) if ageerrors else None,
            in_range_target_proxy_mae=statistics.mean(in_range_errors) if in_range_errors else None,
            extrapolation_targets=sum(o.get('extrapolation', False) for o in target_outputs),
            source_cosine_mean=statistics.mean(cosines) if cosines else None,
            same_age_source_mae=statistics.mean(o['source_mae'] for o in same),
            inference_median_seconds=statistics.median(o['inference_seconds'] for o in outputs),
            request_median_seconds=statistics.median(o['request_seconds'] for o in outputs),
            max_clipped_fraction=max(o['clipping']['clipped_fraction'] for o in outputs))
        for c in cases:
            selected = sorted([o for o in c['outputs'] if o['variant'] == variant and o['condition'] != 'same'], key=lambda x:x['target'])
            adjacent = []
            for x, y in zip(selected, selected[1:]):
                a1 = np.array(Image.open(run/'evaluation'/x['native']), dtype=float)
                b1 = np.array(Image.open(run/'evaluation'/y['native']), dtype=float)
                adjacent.append(dict(from_target=x['target'], to_target=y['target'], pixel_mae=float(np.abs(a1-b1).mean()),
                    age_delta=None if x['age'] is None or y['age'] is None else y['age']-x['age']))
            curves.append(dict(name=c['name'], variant=variant, targets=[o['target'] for o in selected],
                ages=[o['age'] for o in selected], distinct_raw_outputs=len({o['sha256'] for o in selected}), adjacent=adjacent))
    visual = run/'manual-visual-review.json'; review = json.loads(visual.read_text()) if visual.exists() else {}
    result = dict(summary=summary, curves=curves, scoring_seconds=time.monotonic()-started,
        age_scores_not_accuracy=True, numerical_conditioning_verified=True, independent_holdout=False,
        native_size=size, no_automatic_promotion=True, visual_review=review)
    write_json(run/'diagnostic-summary.json', result)
    gallery = run/'gallery'; gallery.mkdir(exist_ok=True)
    link = gallery/'native'
    if not link.exists(): link.symlink_to(run/'evaluation', target_is_directory=True)
    elif link.resolve() != run/'evaluation': raise ValueError('Preserve prior native link')
    if exp['profile'] == 'native_numeric_age_fran':
        labels = dict(training_norm_eval='训练代码 [-1,1] · 冻结 BN', space_norm_eval='演示代码 [0,1] · 冻结 BN', space_norm_batchstats='演示代码 [0,1] · 单图 BN 统计（冻结权重）')
        description = '模型：FRAN 非官方公开复现（不是 Disney 官方权重）。原生 <b>512×512</b>，输入 RGB＋源年龄图＋目标年龄图'
        control = '默认展示当前训练代码的归一化。另两组用于核查公开演示与训练代码的不一致；保留全部失败，不按估龄分数选择最优。'
        attribution = '<a href="https://github.com/ry-lu/pytorch-face-reaging-network">Ryan Lu 等的 MIT 开源复现</a> · <a href="https://huggingface.co/spaces/penpen/age-transformation">公开权重与演示</a>'
        title = '数值目标年龄 GAN 实测：FRAN 公开复现'
    else:
        labels = exp['variant_labels']; description = exp['model_description']; control = exp['control_description']
        attribution = exp['attribution']; title = exp['title']
        if exp['profile'] == 'native_numeric_age_hrfae':
            description += '。源码进一步核查：数据／目标采样的上界70为排他边界，实际生成训练目标为20–69；<b>70和75均为范围外诊断</b>'
    data = dict(cases=cases, variants=variants, variant_labels=labels, summary=summary,
        native_size=size, conditions=['same']+list(map(str, targets)), visual_verdict=review.get('verdict'))
    page = PAGE.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('<', r'\u003c'))
    for key, value in dict(TITLE=title, TARGETS='／'.join(map(str, targets)), MODEL_DESCRIPTION=description, CONTROL_DESCRIPTION=control, ATTRIBUTION=attribution).items():
        page = page.replace('__'+key+'__', value)
    (gallery/'index.html').write_text(page)
    for variant in variants:
        sheet = Image.new('RGB', ((2+len(targets))*256, len(cases)*282), 'white'); draw = ImageDraw.Draw(sheet)
        for row, c in enumerate(cases):
            images = [(c['reference']['native'], c['name']+' source')]
            for key in ['same']+list(map(str, targets)):
                o = next(o for o in c['outputs'] if o['variant'] == variant and o['condition'] == key)
                images.append((o['native'], key+' proxy '+('NA' if o['age'] is None else f"{o['age']:.1f}")))
            for col, (relative, label) in enumerate(images):
                with Image.open(run/'evaluation'/relative) as im: sheet.paste(im.resize((256, 256)), (col*256, row*282+26))
                draw.text((col*256+3, row*282+4), label, fill='black')
        sheet.save(run/('contact-'+variant+'.jpg'), quality=94)
    write_json(run/'artifact-validation.json', dict(outputs=len(checks), raw_and_color_png_size=[size, size], hashes=checks))
    shutil.copy2(Path(__file__), run/'source'/('analysis-'+Path(__file__).name))
    public_path = exp.get('public_path', '/age-native-target-review/')
    entry = ROOT/'原型'/public_path.strip('/')
    if entry.is_symlink():
        if entry.resolve() != gallery: raise ValueError('Preserve previous review path')
    elif entry.exists(): raise ValueError('Preserve previous review path')
    else: entry.symlink_to(gallery, target_is_directory=True)
    write_json(run/'publication.json', dict(public_path=public_path, page_sha256=sha256(gallery/'index.html'),
        report_sha256=sha256(run/'evaluation/report.json'), review_report_sha256=sha256(run/'review-report.json'),
        model_sha256=json.loads((run/'model-spec.json').read_text())['sha256']))
    print(json.dumps(summary, indent=2), flush=True)
    print('PUBLISHED '+public_path, flush=True)


if __name__ == '__main__': main()
