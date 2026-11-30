"""Publish all19 saved target-age pilot comparisons, without new inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'deployment/training-runs'
ROUTES = [
    dict(id='controller', label='原研究基线', detail='e4e 目标年龄控制器'),
    dict(id='lowrank_adapter', label='新增低秩控龄', detail='e4e ＋ 全层低秩分支'),
    dict(id='hybrid_gate', label='SAM 差值混合', detail='e4e 锚点 ＋ SAM 门控'),
]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adapter', type=Path, default=RUNS/'e4e-p0-adapter-20261130-014754')
    p.add_argument('--hybrid', type=Path, default=RUNS/'e4e-p0-hybrid-20261130-014825')
    a = p.parse_args(); adapter, hybrid = a.adapter.resolve(), a.hybrid.resolve()
    for run in [adapter, hybrid]:
        if not (run/'DONE').exists():
            raise ValueError('Expected completed experiment: ' + run.name)
    reports = [read(r/'evaluation/report.json') for r in [adapter, hybrid]]
    scores = [read(r/'assessment.json') for r in [adapter, hybrid]]
    lookup = [{(o['name'], o['route'], o['condition']): o for o in s['outputs']} for s in scores]
    records = reports[0]['records']
    if [r['name'] for r in records] != [r['name'] for r in reports[1]['records']] or len(records) != 19:
        raise ValueError('Expected the same complete19 cases in both experiments')
    out = adapter/'comparison'; assets = out/'assets'; assets.mkdir(parents=True, exist_ok=True)
    checks = []; cases = []

    def asset(path, relative, expected=None):
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError('Changed original image: ' + relative)
        with Image.open(path) as im:
            im.load()
            if im.format != 'PNG' or im.size != (1024, 1024):
                raise ValueError('Expected native1024 PNG')
            dest = assets/relative; dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if sha(dest) != digest:
                    raise ValueError('Preserve different existing asset: ' + relative)
            else:
                try:
                    os.link(path, dest)
                except OSError:
                    shutil.copyfile(path, dest)
            preview = dest.with_name(dest.stem+'_preview.png')
            temporary = preview.with_suffix('.tmp')
            im.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS).save(temporary, format='PNG')
            temporary.replace(preview)
        checks.append(dict(asset=relative, original_sha256=digest))
        return dict(native='assets/'+relative, preview='assets/'+str(preview.relative_to(assets)))

    for record in records:
        name = record['name']
        source = asset(adapter/'evaluation'/name/'reference.png', name+'/reference.png', record['reference_sha256'])
        conditions = sorted([k[2] for k in lookup[0] if k[:2] == (name, 'controller') and k[2] != 'same'], key=int)
        if conditions != (['20','30','40','50','60','75'] if record['evaluation_split']=='known_development' else ['20','40','60','75']):
            raise ValueError('Incomplete target sequence')
        outputs = {}
        for route in ROUTES:
            rid = route['id']; index = int(rid == 'hybrid_gate'); run = [adapter, hybrid][index]
            outputs[rid] = {}
            for condition in ['same']+conditions:
                row = lookup[index][name, rid, condition]
                if rid == 'controller' and row['sha256'] != lookup[1][name, rid, condition]['sha256']:
                    raise ValueError('Cross-experiment baseline mismatch')
                img = asset(run/'evaluation'/row['native'], name+'/'+rid+'_'+condition+'.png', row['sha256'])
                outputs[rid][condition] = dict(**img, age=row['apparent_age'], identity=row['source_cosine'])
        cases.append(dict(name=name, split=record['evaluation_split'], conditions=['same']+conditions,
            source=dict(**source, age=scores[0]['source_scores'][name]['reference']['age']),
            outputs=outputs, credit=record['source_metadata'], published_age_interval=record['age_interval']))
    data = dict(routes=ROUTES, cases=cases, raw_model_output=True, native_size=1024,
                explanation='Requested ages are generation inputs, not verified attained ages. MiVOLO apparent-age scores are diagnostic only.',
                runs=[r.name for r in [adapter, hybrid]])
    template = Path(__file__).with_name('target_age_comparison.html')
    page = template.read_text().replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('<', r'\u003c'))
    (out/'index.html').write_text(page)
    publication = dict(cases=19, displayed_model_outputs=sum(len(c['conditions'])*3 for c in cases),
        new_gpu_tasks=0, new_inference=False, default_application_changed=False,
        template_sha256=sha(template), page_sha256=sha(out/'index.html'),
        input_reports=[dict(run=r.name, report_sha256=sha(r/'evaluation/report.json'), assessment_sha256=sha(r/'assessment.json')) for r in [adapter, hybrid]],
        assets=checks)
    (out/'publication.json').write_text(json.dumps(publication, ensure_ascii=False, indent=2)+'\n')
    link = ROOT/'原型/age-target-comparison'
    if link.is_symlink():
        if link.resolve() != out:
            raise ValueError('Existing comparison points elsewhere; preserve it')
    elif link.exists():
        raise ValueError('Preserve existing page')
    else:
        link.symlink_to(out, target_is_directory=True)
    print('Published /age-target-comparison/:19 people,339 model outputs, native1024; GPU0')


if __name__ == '__main__':
    main()
