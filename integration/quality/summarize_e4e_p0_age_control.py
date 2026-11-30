"""Fixed numeric screens for the two target-age solution pilots."""
import argparse
import json
from pathlib import Path
import statistics

from e4e_controller_study import write_json


def avg(values):
    values=[x for x in values if x is not None]
    return statistics.mean(values) if values else None


def main(run):
    exp=json.loads((run/'experiment.json').read_text())
    assessment=json.loads((run/'assessment.json').read_text())
    report=json.loads((run/'evaluation/report.json').read_text())
    meta={r['name']:r for r in report['records']}
    outputs=[r for r in assessment['outputs'] if r['condition']!='same']
    limits=exp['quality_screen'];groups={};screens=[]
    def score(rows):
        valid=[r for r in rows if r['apparent_age'] is not None and r['source_cosine'] is not None]
        return dict(portraits=len({r['name'] for r in rows}),outputs=len(rows),valid=len(valid),
            independent_mae=avg([abs(r['apparent_age']-r['target']) for r in valid]),
            source_cosine=avg([r['source_cosine'] for r in valid]),
            proxy_under18=sum(r['apparent_age']<18 for r in valid))
    for split in ['controller_validation','known_development']:
        groups[split]={}
        for route in exp['routes']:
            local=[r for r in outputs if r['split']==split and r['route']==route]
            lookup={(r['name'],r['condition']):r for r in local}
            def gaps(a,b,older=False):
                result=[]
                for name in sorted({r['name'] for r in local}):
                    if older and meta[name]['age_interval'][0]<50:continue
                    x=lookup[name,str(a)]['apparent_age'];y=lookup[name,str(b)]['apparent_age']
                    if x is not None and y is not None:result.append(y-x)
                return result
            curves=[c for c in assessment['curves'] if c['split']==split and c['route']==route]
            groups[split][route]=dict(all_targets=score(local),
                older_to_adult=score([r for r in local if meta[r['name']]['age_interval'][0]>=50 and r['target'] in [20,40]]),
                high_targets=score([r for r in local if r['target'] in [60,75]]),
                mean_gap60to75=avg(gaps(60,75)),mean_gap20to75=avg(gaps(20,75)),
                older_gap20to40=dict(values=gaps(20,40,True),mean=avg(gaps(20,40,True))),
                publisher_asian=score([r for r in local if meta[r['name']].get('published_demographic_label')=='Asian']),
                publisher_female_high=score([r for r in local if meta[r['name']].get('publisher_gender')=='female' and r['target'] in [60,75]]),
                reversed_pairs=sum(p['proxy_gap']<0 for c in curves for p in c['adjacent'] if p['proxy_gap'] is not None),
                repeated_outputs=sum(c['target_count']-c['unique_pngs'] for c in curves))
        base=groups[split][exp['baseline_route']]
        candidate=groups[split][exp['routes'][1]]
        checks=dict(primary_age=base['older_to_adult']['independent_mae']-candidate['older_to_adult']['independent_mae']>=limits['primary_age_mae_improvement_min'],
            primary_identity=candidate['older_to_adult']['source_cosine']-base['older_to_adult']['source_cosine']>=-limits['identity_drop_max'],
            all_target_age=candidate['all_targets']['independent_mae']-base['all_targets']['independent_mae']<=limits['all_target_age_mae_increase_max'],
            all_target_identity=candidate['all_targets']['source_cosine']-base['all_targets']['source_cosine']>=-limits['identity_drop_max'],
            high_age=candidate['high_targets']['independent_mae']-base['high_targets']['independent_mae']<=limits['high_target_age_mae_increase_max'],
            high_identity=candidate['high_targets']['source_cosine']-base['high_targets']['source_cosine']>=-limits['identity_drop_max'],
            high_span=candidate['mean_gap60to75']>=base['mean_gap60to75']*limits['high_target_span_ratio_min'],
            total_span=candidate['mean_gap20to75']>=base['mean_gap20to75']*limits['total_span_ratio_min'],
            missing_faces=candidate['all_targets']['outputs']-candidate['all_targets']['valid']<=base['all_targets']['outputs']-base['all_targets']['valid'])
        screens.append(dict(split=split,checks=checks,numeric_pass=all(checks.values()),
            primary_mae_improvement=base['older_to_adult']['independent_mae']-candidate['older_to_adult']['independent_mae'],
            high_response_ratio=candidate['mean_gap60to75']/base['mean_gap60to75'],
            total_response_ratio=candidate['mean_gap20to75']/base['mean_gap20to75'],automatic_promotion=False))
    paired=[];lookup={(r['name'],r['route'],r['condition']):r for r in outputs}
    for r in outputs:
        if r['route']==exp['baseline_route']:continue
        b=lookup[r['name'],exp['baseline_route'],r['condition']]
        if any(x[k] is None for x in [r,b] for k in ['apparent_age','source_cosine']):continue
        paired.append(dict(name=r['name'],split=r['split'],condition=r['condition'],
            age_error_change=abs(r['apparent_age']-r['target'])-abs(b['apparent_age']-b['target']),
            identity_change=r['source_cosine']-b['source_cosine']))
    paired_screens={}
    for split in ['controller_validation','known_development']:
        rows=[r for r in paired if r['split']==split]
        paired_screens[split]=dict(outputs=len(rows),
            age_error_increase_over1=sum(r['age_error_change']>1 for r in rows),
            identity_drop_over02=sum(r['identity_change']<-.02 for r in rows),
            worst_age=sorted(rows,key=lambda r:r['age_error_change'],reverse=True)[:3],
            worst_identity=sorted(rows,key=lambda r:r['identity_change'])[:3])
    result=dict(groups=groups,screens=screens,paired=paired,paired_screens=paired_screens,
        validation_primary=True,note='Repeated development/regression sources, not independent blind evaluation. MiVOLO/SFace are diagnostic proxies, not true ages. Native adult stages, identity and attributes required; no automatic promotion.')
    write_json(run/'p0-summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='paired'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();main(a.run.resolve())
