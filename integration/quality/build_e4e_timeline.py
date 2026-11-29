"""Publish the accepted e4e -12 trajectory using existing, verified model outputs.

No new inference, training, age calibration or portrait collection. Images are
served from the existing complete review assets, with raw and color unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT/'deployment/training-runs/e4e-schedule-cpu-20261128-094856'
ROUTE = 'smooth_minus12'
STAGES = {-10: '强年轻化', -5: '年轻化', 0: '重建参考', 2.5: '轻度老化',
          5: '中度老化', 7.5: '较强老化', 10: '强老化'}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args(); run = args.run.resolve()
    exp = json.loads((run/'experiment.json').read_text())
    if exp['profile'] != 'e4e_no_glasses_schedule' or not (run/'DONE').exists():
        raise ValueError('Expected completed latest e4e schedule experiment')
    report = json.loads((run/'evaluation/report.json').read_text())
    summary = json.loads((run/'summary.json').read_text())
    review = run/'gallery/index.html'
    source = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', review.read_text(), re.S).group(1))
    records = {r['name']: r for r in report['records']}
    lookup = {(o['name'], o['route'], o['scale']): o for o in report['outputs']}
    cases = []; checks = []
    def asset(paths):
        for value in paths.values():
            p = run/'gallery'/value
            if not p.is_file() or not p.resolve().is_relative_to(run):
                raise ValueError('Missing or unexpected image asset: '+str(p))
        return {key: '/age-e4e-no-glasses-review/'+value for key, value in paths.items()}
    for case in source['cases']:
        name = case['name']; record = records[name]
        reference = run/'evaluation'/name/'reference.png'
        if sha(reference) != record['reference_sha256']:
            raise ValueError('Reference image changed')
        outputs = []
        for scale, stage in STAGES.items():
            item = next(o for o in case['outputs'] if o['route'] == ROUTE and o['scale'] == scale)
            raw = lookup[name, ROUTE, scale]
            if sha(run/'evaluation'/raw['native']) != raw['sha256']:
                raise ValueError('Model output changed')
            estimate = summary['independent_ages'][raw['native']]
            if estimate != item['age']:
                raise ValueError('Displayed age differs from saved score')
            outputs.append(dict(scale=scale, stage=stage, age=estimate, raw=asset(item['raw']), color=asset(item['color'])))
            checks.append(dict(name=name, scale=scale, raw_sha256=raw['sha256'], color_sha256=sha(run/'evaluation'/raw['preserved'])))
        cases.append(dict(name=name, source_age=summary['source_ages'][name],
                          reference=asset(case['reference']), credit=record['source_metadata'], outputs=outputs))
    if len(cases) != 29 or len(checks) != 203:
        raise ValueError('Expected all29 known portraits and203 latest-route outputs')
    out = run/'timeline'; out.mkdir(exist_ok=True)
    data = dict(route=ROUTE, source_run=run.name, cases=cases,
                explanation='Editing strength, not target age. Per-person independent apparent-age estimates from raw outputs.')
    template = Path(__file__).with_name('e4e_timeline.html').read_text()
    page = template.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('<', r'\u003c'))
    (out/'index.html').write_text(page)
    (out/'publication.json').write_text(json.dumps(dict(source_run=str(run), route=ROUTE, cases=29, conditions=7,
        template_sha256=sha(Path(__file__).with_name('e4e_timeline.html')), report_sha256=sha(run/'evaluation/report.json'),
        summary_sha256=sha(run/'summary.json'), page_sha256=sha(out/'index.html'), new_inference=False,
        new_gpu_tasks=0, new_age_calibration=False, outputs=checks), ensure_ascii=False, indent=2)+'\n')
    link = ROOT/'原型/age-e4e-timeline'
    if link.is_symlink():
        if link.resolve() != out:
            raise ValueError('Existing timeline points elsewhere, preserve it')
    elif link.exists():
        raise ValueError('Existing timeline page, preserve it')
    else:
        link.symlink_to(out, target_is_directory=True)
    # Add a direct entry to the existing published review without rebuilding
    # previews, changing its model scores or touching any frozen source snapshot.
    text = review.read_text()
    if 'href="/age-e4e-timeline/"' not in text:
        text = text.replace('<main><h1>', '<main><p><a href="/age-e4e-timeline/">同一人物全部年龄变化 →</a></p><h1>', 1)
        review.write_text(text)
    print('PUBLISHED /age-e4e-timeline/;29 portraits,203 existing outputs; GPU0')


if __name__ == '__main__':
    main()
