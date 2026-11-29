"""Summarize matched feature-retention diagnostics; never auto-promote."""
import argparse
import json
from pathlib import Path
import statistics

from e4e_controller_study import write_json


def mean(values):
    values=[v for v in values if v is not None]
    return statistics.mean(values) if values else None


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);run=p.parse_args().run.resolve()
    exp=json.loads((run/'experiment.json').read_text());a=json.loads((run/'assessment.json').read_text())
    rows=[r for r in a['outputs'] if r['condition']!='same']
    report=json.loads((run/'evaluation/report.json').read_text());meta={r['name']:r for r in report['records']}
    def cohort(selected):
        valid=[r for r in selected if r['apparent_age'] is not None and r['source_cosine'] is not None]
        return dict(outputs=len(selected),valid=len(valid),independent_mae=mean([abs(r['apparent_age']-r['target']) for r in valid]),
                    source_cosine=mean([r['source_cosine'] for r in valid]))
    groups={};paired={};screens=[]
    lookup={(r['name'],r['route'],r['condition']):r for r in rows}
    for route in exp['routes']:
        local=[r for r in rows if r['route']==route]
        gaps=[]
        for name in meta:
            x=lookup[name,route,'60']['apparent_age'];y=lookup[name,route,'75']['apparent_age']
            if x is not None and y is not None:gaps.append(y-x)
        groups[route]=dict(all_targets=cohort(local),
            older_to_adult=cohort([r for r in local if meta[r['name']]['age_interval'][0]>=50 and r['target'] in [20,40]]),
            high_targets=cohort([r for r in local if r['target'] in [60,75]]),high60to75_mean_gap=mean(gaps))
    baseline=groups[exp['baseline_route']];limits=exp['quality_screen']
    for route in exp['routes'][1:]:
        group=groups[route];deltas=[]
        for row in [r for r in rows if r['route']==route]:
            before=lookup[row['name'],exp['baseline_route'],row['condition']]
            if any(x[k] is None for x in [before,row] for k in ['apparent_age','source_cosine']):continue
            deltas.append(dict(name=row['name'],condition=row['condition'],
                independent_error_change=abs(row['apparent_age']-row['target'])-abs(before['apparent_age']-before['target']),
                identity_change=row['source_cosine']-before['source_cosine']))
        paired[route]=deltas
        checks=dict(age_error=group['all_targets']['independent_mae']-baseline['all_targets']['independent_mae']<=limits['age_mae_increase_max'],
            identity=group['all_targets']['source_cosine']-baseline['all_targets']['source_cosine']>=-limits['identity_drop_max'],
            high_response=group['high60to75_mean_gap']>=baseline['high60to75_mean_gap']*limits['high_response_retained_min'],
            missing_faces=group['all_targets']['outputs']-group['all_targets']['valid']<=baseline['all_targets']['outputs']-baseline['all_targets']['valid'])
        screens.append(dict(route=route,checks=checks,numeric_pass=all(checks.values()),
            identity_losses_over02=sum(r['identity_change']<-.02 for r in deltas),
            age_error_regressions_over1=sum(r['independent_error_change']>1 for r in deltas),
            native_attribute_review_required=True,automatic_promotion=False))
    result=dict(groups=groups,screens=screens,paired=paired,
        note='Fixed seven repeated development cases. Frozen generator/controller; intervention='+exp['mode']+'. Only eyewear mode trains a separate eye-patch classifier on the existing split. Age and identity are diagnostic proxies; source glasses, added beard/glasses and seams need native visual review. No automatic promotion or numeric-age-completion claim.')
    write_json(run/'feature-summary.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
