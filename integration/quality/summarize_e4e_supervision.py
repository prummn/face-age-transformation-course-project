"""Preregistered numeric screens; native review remains mandatory."""
import argparse
import json
from pathlib import Path
import statistics

from e4e_controller_study import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve()
    exp=json.loads((run/'experiment.json').read_text());assessment=json.loads((run/'assessment.json').read_text())
    report=json.loads((run/'evaluation/report.json').read_text());meta={r['name']:r for r in report['records']}
    rows=[r for r in assessment['outputs'] if r['split']=='controller_validation' and r['condition']!='same']
    baseline=exp['baseline_route'];limits=exp['quality_screen']
    def score(selected):
        valid=[x for x in selected if x['apparent_age'] is not None and x['source_cosine'] is not None]
        return dict(outputs=len(selected),valid=len(valid),portraits=len({r['name'] for r in selected}),
            proxy_mae=statistics.mean(abs(x['apparent_age']-x['target']) for x in valid) if valid else None,
            source_cosine=statistics.mean(x['source_cosine'] for x in valid) if valid else None,
            child_proxy_count=sum(x['apparent_age']<18 for x in valid),
            critic_child_probability=statistics.mean(x['training_head_child_probability'] for x in valid) if valid else None)
    groups={}
    for route in exp['routes']:
        local=[r for r in rows if r['route']==route]
        groups[route]=dict(all_targets=score(local),
            older_to_adult=score([r for r in local if meta[r['name']]['age_interval'][0]>=50 and r['target'] in [20,40]]),
            high_targets=score([r for r in local if r['target'] in [60,75]]))
        gaps=[]
        for name in {r['name'] for r in local}:
            by_age={r['target']:r['apparent_age'] for r in local if r['name']==name}
            if by_age.get(60) is not None and by_age.get(75) is not None:gaps.append(by_age[75]-by_age[60])
        groups[route]['high_target_mean_gap']=statistics.mean(gaps)
    base=groups[baseline];screens=[]
    for route in exp['routes']:
        if route==baseline:continue
        g=groups[route];primary=g['older_to_adult'];pb=base['older_to_adult'];high=g['high_targets'];hb=base['high_targets']
        checks=dict(primary_age=pb['proxy_mae']-primary['proxy_mae']>=limits['primary_age_mae_improvement_min'],
            primary_identity=primary['source_cosine']-pb['source_cosine']>=-limits['identity_drop_max'],
            all_targets_age=g['all_targets']['proxy_mae']-base['all_targets']['proxy_mae']<=limits['all_target_age_mae_increase_max'],
            high_target_age=high['proxy_mae']-hb['proxy_mae']<=limits['high_target_age_mae_increase_max'],
            high_target_identity=high['source_cosine']-hb['source_cosine']>=-limits['identity_drop_max'],
            high_target_span=g['high_target_mean_gap']>=base['high_target_mean_gap']*limits['high_target_span_ratio_min'],
            missing_faces=g['all_targets']['outputs']-g['all_targets']['valid']<=base['all_targets']['outputs']-base['all_targets']['valid'])
        screens.append(dict(route=route,numeric_pass=all(checks.values()),checks=checks,
            primary_mae_improvement=pb['proxy_mae']-primary['proxy_mae'],primary_identity_change=primary['source_cosine']-pb['source_cosine'],
            status='requires_native_visual_review' if all(checks.values()) else 'not_promoted_by_numeric_screen'))
    output=dict(groups=groups,screens=screens,baseline_route=baseline,
        note='No automatic promotion. MiVOLO estimates and source SFace are proxies. Same-target comparisons do not hold attained age/strength constant. Child-proxy counts are diagnostics; executor native visual review decides whether adult faces are plausible.')
    write_json(run/'numeric-screen.json',output);print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
