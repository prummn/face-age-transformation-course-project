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
    p.add_argument('--complete', type=Path, help='Completed frozen-inference supplement with uniform5..75 targets')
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
    complete = a.complete.resolve() if a.complete else None
    full_lookup = None
    if complete:
        if not (complete/'DONE').exists():raise ValueError('Incomplete supplement')
        supplement = read(complete/'evaluation/report.json')
        full_scores = read(complete/'assessment.json')
        if len(supplement['outputs'])!=570 or full_scores['pngs_verified']!=570:
            raise ValueError('Expected570 verified completed outputs')
        if [r['name'] for r in supplement['records']]!=[r['name'] for r in records]:
            raise ValueError('Supplement changed source cases')
        full_lookup={(o['name'],o['route'],o['condition']):o for o in full_scores['outputs']}
        scores=[full_scores,full_scores]
    out = complete/'gallery' if complete else adapter/'comparison'
    assets = out/'assets'; assets.mkdir(parents=True, exist_ok=True)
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
            small = im.convert('RGB').resize((512,512),Image.Resampling.LANCZOS)
            previous = adapter/'comparison/assets'/relative
            previous_preview = previous.with_name(previous.stem+'_preview.png')
            reuse = preview if preview.is_file() else previous_preview
            match = False
            if reuse.is_file():
                with Image.open(reuse) as saved:
                    saved.load();match=saved.size==(512,512) and saved.convert('RGB').tobytes()==small.tobytes()
            if match and not preview.exists():
                try:os.link(reuse,preview)
                except OSError:shutil.copyfile(reuse,preview)
            elif not match:
                temporary = preview.with_suffix('.tmp');small.save(temporary,format='PNG');temporary.replace(preview)
        checks.append(dict(asset=relative, original_sha256=digest,preview_sha256=sha(preview)))
        return dict(native='assets/'+relative, preview='assets/'+str(preview.relative_to(assets)))

    for record in records:
        name = record['name']
        source = asset(adapter/'evaluation'/name/'reference.png', name+'/reference.png', record['reference_sha256'])
        conditions = sorted([k[2] for k in lookup[0] if k[:2] == (name, 'controller') and k[2] != 'same'], key=int)
        if conditions != (['20','30','40','50','60','75'] if record['evaluation_split']=='known_development' else ['20','40','60','75']):
            raise ValueError('Incomplete target sequence')
        if complete:conditions=['5','10','15','20','30','40','50','60','75']
        outputs = {}
        for route in ROUTES:
            rid = route['id']; index = int(rid == 'hybrid_gate'); run = [adapter, hybrid][index]
            outputs[rid] = {}
            for condition in ['same']+conditions:
                key=(name,rid,condition)
                row = full_lookup[key] if complete else lookup[index][key]
                if not complete and rid == 'controller' and row['sha256'] != lookup[1][key]['sha256']:
                    raise ValueError('Cross-experiment baseline mismatch')
                if complete and key in lookup[index] and lookup[index][key]['sha256']!=row['sha256']:
                    raise ValueError('Supplement altered an original output')
                img = asset((complete or run)/'evaluation'/row['native'], name+'/'+rid+'_'+condition+'.png', row['sha256'])
                outputs[rid][condition] = dict(**img, age=row['apparent_age'], identity=row['source_cosine'],extrapolated=bool(complete and condition in ['5','10','15']))
        cases.append(dict(name=name, split=record['evaluation_split'], conditions=['same']+conditions,
            source=dict(**source, age=scores[0]['source_scores'][name]['reference']['age']),
            outputs=outputs, credit=record['source_metadata'], published_age_interval=record['age_interval']))
    data = dict(routes=ROUTES, cases=cases, raw_model_output=True, native_size=1024,
                explanation='Requested ages are generation inputs, not verified attained ages. MiVOLO apparent-age scores are diagnostic only.',
                runs=[r.name for r in [adapter, hybrid]]+([complete.name] if complete else []),
                uniform_conditions=bool(complete),extrapolated_targets=['5','10','15'] if complete else [])
    template = Path(__file__).with_name('target_age_comparison.html')
    page = template.read_text().replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('<', r'\u003c'))
    temporary_page=out/'index.html.tmp';temporary_page.write_text(page);temporary_page.replace(out/'index.html')
    publication = dict(cases=19, displayed_model_outputs=sum(len(c['conditions'])*3 for c in cases),
        new_gpu_tasks=0, new_inference=False, default_application_changed=False,
        template_sha256=sha(template), page_sha256=sha(out/'index.html'),
        input_reports=[dict(run=r.name, report_sha256=sha(r/'evaluation/report.json'), assessment_sha256=sha(r/'assessment.json')) for r in [adapter, hybrid]],
        assets=checks)
    if complete:publication['supplement']=dict(run=complete.name,report_sha256=sha(complete/'evaluation/report.json'),assessment_sha256=sha(complete/'assessment.json'),new_outputs=231,reused_outputs=339,training=False)
    (out/'publication.json').write_text(json.dumps(publication, ensure_ascii=False, indent=2)+'\n')
    link = ROOT/'原型/age-target-comparison'
    if link.is_symlink():
        if link.resolve() != out:
            if not complete or link.resolve()!=adapter/'comparison':
                raise ValueError('Existing comparison points elsewhere; preserve it')
            archive=link.with_name('age-target-comparison-adult')
            if archive.is_symlink():
                if archive.resolve()!=adapter/'comparison':raise ValueError('Preserve different archive')
            elif archive.exists():raise ValueError('Preserve existing archive')
            else:archive.symlink_to(adapter/'comparison',target_is_directory=True)
            pending=link.with_name(link.name+'.'+str(os.getpid())+'.tmp')
            pending.symlink_to(out,target_is_directory=True);pending.replace(link)
    elif link.exists():
        raise ValueError('Preserve existing page')
    else:
        link.symlink_to(out, target_is_directory=True)
    print('Published /age-target-comparison/:19 people,'+str(publication['displayed_model_outputs'])+' model outputs, native1024; no inference during publication')


if __name__ == '__main__':
    main()
