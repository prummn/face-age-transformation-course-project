"""Independent fixed-case fitting diagnostics, never a generalization claim."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image

from e4e_controller_study import ROOT, write_json


def mean(values):
    values=[v for v in values if v is not None]
    return statistics.mean(values) if values else None


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('run',type=Path)
    run=parser.parse_args().run.resolve()
    exp=json.loads((run/'experiment.json').read_text()); report=json.loads((run/'evaluation/report.json').read_text())
    assessment=json.loads((run/'assessment.json').read_text()); meta={r['name']:r for r in report['records']}
    outputs=[r for r in assessment['outputs'] if r['condition']!='same']
    rows={(r['name'],r['route'],r['condition']):r for r in outputs}
    def cohort(selected):
        valid=[r for r in selected if r['apparent_age'] is not None and r['source_cosine'] is not None]
        return dict(outputs=len(selected),valid=len(valid),portraits=len({r['name'] for r in selected}),
            independent_mae=mean([abs(r['apparent_age']-r['target']) for r in valid]),
            source_cosine=mean([r['source_cosine'] for r in valid]),
            optimization_head_mae=mean([abs(r['optimization_head_age']-r['target']) for r in valid]),
            optimization_minus_independent=mean([r['optimization_head_age']-r['apparent_age'] for r in valid]),
            estimated_under18=sum(r['apparent_age']<18 for r in valid))
    groups={};curves=[]
    for route in exp['routes']:
        local=[r for r in outputs if r['route']==route]
        groups[route]=dict(all_targets=cohort(local),
            older_to_adult=cohort([r for r in local if meta[r['name']]['age_interval'][0]>=50 and r['target'] in [20,40]]),
            high_targets=cohort([r for r in local if r['target'] in [60,75]]))
        high_gaps=[];adult_pairs=0;reverse_pairs=0
        for name in meta:
            by_target={t:rows[name,route,str(t)] for t in exp['targets']}
            ages={t:by_target[t]['apparent_age'] for t in exp['targets']}
            gap=lambda first,second:ages[second]-ages[first] if ages[first] is not None and ages[second] is not None else None
            adult_gap=gap(20,40); high_gap=gap(60,75)
            if high_gap is not None:high_gaps.append(high_gap)
            older=meta[name]['age_interval'][0]>=50
            if older and adult_gap is not None and adult_gap>=exp['quality_screen']['older_adult_minimum_gap']:adult_pairs+=1
            inversions=sum(gap(first,second) is not None and gap(first,second)<0 for first,second in zip(exp['targets'],exp['targets'][1:]))
            reverse_pairs+=inversions
            curves.append(dict(name=name,route=route,older_source=older,independent_ages=ages,
                optimization_ages={t:by_target[t]['optimization_head_age'] for t in exp['targets']},
                source_cosines={t:by_target[t]['source_cosine'] for t in exp['targets']},adult20to40_gap=adult_gap,
                high60to75_gap=high_gap,span20to75=gap(20,75),reversed_adjacent_pairs=inversions))
        groups[route].update(high60to75_mean_gap=mean(high_gaps),older_adult_pairs_over_gap=adult_pairs,reversed_adjacent_pairs=reverse_pairs)
    baseline=groups[exp['baseline_route']]; limits=exp['quality_screen'];screens=[];paired=[]
    for route in exp['arms']:
        g=groups[route]; checks={}
        for label,key,tolerance in [('all_targets','all_target_mae_increase_max',limits['all_target_mae_increase_max']),
                                    ('high_targets','high_target_mae_increase_max',limits['high_target_mae_increase_max'])]:
            x=g[label]['independent_mae'];b=baseline[label]['independent_mae']
            checks[key]=x is not None and b is not None and x-b<=tolerance
        primary=g['older_to_adult'];bp=baseline['older_to_adult']
        improvement=bp['independent_mae']-primary['independent_mae'] if primary['independent_mae'] is not None and bp['independent_mae'] is not None else None
        identity=primary['source_cosine']-bp['source_cosine'] if primary['source_cosine'] is not None and bp['source_cosine'] is not None else None
        checks['older_adult_age']=improvement is not None and improvement>=limits['older_adult_mae_improvement_min']
        checks['older_adult_identity']=identity is not None and identity>=-limits['identity_drop_max']
        checks['high_response']=g['high60to75_mean_gap'] is not None and baseline['high60to75_mean_gap'] is not None and g['high60to75_mean_gap']>=baseline['high60to75_mean_gap']*limits['high_response_ratio_min']
        checks['older_adult_gap']=g['older_adult_pairs_over_gap']>=limits['older_adult_pairs_required']
        checks['missing_faces']=g['all_targets']['outputs']-g['all_targets']['valid']<=baseline['all_targets']['outputs']-baseline['all_targets']['valid']
        checks['all_target_identity']=g['all_targets']['source_cosine'] is not None and g['all_targets']['source_cosine']-baseline['all_targets']['source_cosine']>=-limits['identity_drop_max']
        checks['high_target_identity']=g['high_targets']['source_cosine'] is not None and g['high_targets']['source_cosine']-baseline['high_targets']['source_cosine']>=-limits['identity_drop_max']
        deltas=[]
        for row in [r for r in outputs if r['route']==route]:
            before=rows[row['name'],exp['baseline_route'],row['condition']]
            if any(x[k] is None for x in [before,row] for k in ['apparent_age','source_cosine']):continue
            deltas.append(dict(name=row['name'],condition=row['condition'],
                independent_error_change=abs(row['apparent_age']-row['target'])-abs(before['apparent_age']-before['target']),
                identity_change=row['source_cosine']-before['source_cosine']))
        paired.append(dict(route=route,identity_losses_over02=sum(x['identity_change']<-.02 for x in deltas),
            age_error_regressions_over1=sum(x['independent_error_change']>1 for x in deltas),outputs=deltas))
        # All/high identity are retained as diagnostics; the preregistered hard
        # identity gate is specifically the older-to-adult cohort.
        gates={k:v for k,v in checks.items() if k not in ['all_target_identity','high_target_identity']}
        screens.append(dict(route=route,checks=checks,numeric_pass=all(gates.values()),older_adult_mae_improvement=improvement,
                            older_adult_identity_change=identity,automatic_promotion=False))
    out=dict(groups=groups,curves=curves,screens=screens,paired=paired,fitting=report['fitting'],
        note='These exact six cases and targets were optimized. Independent scorers supply no gradients or checkpoint/output selection, but these are intentionally selected, repeatedly inspected development failures. Not a held-out test or a general model. Only final240-step codes are scored. Native stage, texture, glasses and facial-hair review remains mandatory; no automatic promotion.')
    if exp.get('paired_fair_fit'):
        previous=ROOT/'deployment/training-runs'/exp['paired_fair_fit']
        old=json.loads((previous/'probe-summary.json').read_text())
        old_report=json.loads((previous/'evaluation/report.json').read_text())
        old_assessment=json.loads((previous/'assessment.json').read_text())
        old_exp=json.loads((previous/'experiment.json').read_text())
        assert exp['targets']==old_exp['targets'] and exp['cases']==old_exp['cases']
        assert exp['learning_rate']==old_exp['learning_rate'] and exp['steps_per_case_arm']==old_exp['steps_per_case_arm']
        assert report['source_ages']==old_report['source_ages'], 'Changed source anchors'
        frozen=json.loads((run/'frozen-verification.json').read_text())
        old_frozen=json.loads((previous/'frozen-verification.json').read_text())
        assert frozen['before']==old_frozen['before'], 'Changed frozen network states'
        lookup={(r['name'],r['condition']):r for r in old_assessment['outputs'] if r['route']=='free_all18' and r['condition']!='same'}
        paired_effects=[]
        for row in [r for r in outputs if r['route']=='free_all18']:
            first=lookup[row['name'],row['condition']]
            if any(x[k] is None for x in [first,row] for k in ['apparent_age','source_cosine']):continue
            paired_effects.append(dict(name=row['name'],condition=row['condition'],
                independent_error_change=abs(row['apparent_age']-row['target'])-abs(first['apparent_age']-first['target']),
                identity_change=row['source_cosine']-first['source_cosine']))
        old_baseline={(r['name'],r['condition']):r for r in old_report['outputs'] if r['route']=='controller'}
        parity=[]
        for row in [r for r in report['outputs'] if r['route']=='controller']:
            first=old_baseline[row['name'],row['condition']]
            with Image.open(previous/'evaluation'/first['native']) as im:before=np.asarray(im,dtype=np.float32)
            with Image.open(run/'evaluation'/row['native']) as im:after=np.asarray(im,dtype=np.float32)
            difference=np.abs(after-before)
            parity.append(dict(name=row['name'],condition=row['condition'],maximum=float(difference.max()),mean=float(difference.mean())))
        assert max(x['maximum'] for x in parity)<=8 and max(x['mean'] for x in parity)<=.1
        old_initial={r['name']:r['initial'] for r in old_report['fitting'] if r['route']=='free_all18'}
        initial_differences=[abs(r['initial'][key]-old_initial[r['name']][key]) for r in report['fitting']
                             for key in ['identity_error','identity_budget','lpips','extra_wplus_rms']]
        assert max(initial_differences)<=1e-6, 'Changed non-age initial objective'
        out['supervision_pair']=dict(before=previous.name,after=run.name,source_anchors_exact=True,frozen_networks_exact=True,
            initial_nonage_maximum_difference=max(initial_differences),baseline_parity=dict(count=len(parity),maximum_pixel_error=max(x['maximum'] for x in parity),maximum_mean_pixel_error=max(x['mean'] for x in parity)),
            independent_after_minus_before={cohort:{metric:groups['free_all18'][cohort][metric]-old['groups']['free_all18'][cohort][metric]
                for metric in ['independent_mae','source_cosine']} for cohort in ['all_targets','older_to_adult','high_targets']},
            high_gap_change=groups['free_all18']['high60to75_mean_gap']-old['groups']['free_all18']['high60to75_mean_gap'],
            paired_outputs=paired_effects,
            note='Supervision package contrast: frozen network/binning/sigma differs; keep old FairFace anchors and all18 budget. Different supervisor losses/ages are not directly comparable as if one calibrated scale. No fresh cases or automatic promotion.')
    if exp.get('paired_continuous_fit'):
        previous=ROOT/'deployment/training-runs'/exp['paired_continuous_fit']
        old=json.loads((previous/'probe-summary.json').read_text())
        old_report=json.loads((previous/'evaluation/report.json').read_text())
        old_assessment=json.loads((previous/'assessment.json').read_text())
        old_exp=json.loads((previous/'experiment.json').read_text())
        for key in ['targets','cases','learning_rate','steps_per_case_arm','retained_stylespace_channels']:
            assert exp[key]==old_exp[key], 'Changed paired setting: '+key
        assert report['source_ages']==old_report['source_ages'], 'Changed source anchors'
        frozen=json.loads((run/'frozen-verification.json').read_text())
        old_frozen=json.loads((previous/'frozen-verification.json').read_text())
        assert frozen['before']==old_frozen['before'], 'Changed frozen network states'
        old_baseline={(r['name'],r['condition']):r for r in old_report['outputs'] if r['route']=='controller'}
        parity=[]
        for row in [r for r in report['outputs'] if r['route']=='controller']:
            before=np.asarray(Image.open(previous/'evaluation'/old_baseline[row['name'],row['condition']]['native']),dtype=np.float32)
            after=np.asarray(Image.open(run/'evaluation'/row['native']),dtype=np.float32)
            diff=np.abs(after-before)
            parity.append(dict(name=row['name'],condition=row['condition'],maximum=float(diff.max()),mean=float(diff.mean())))
        assert max(x['maximum'] for x in parity)<=8 and max(x['mean'] for x in parity)<=.1
        old_initial={r['name']:r['initial'] for r in old_report['fitting'] if r['route']=='free_all18'}
        initial_diff=[abs(r['initial'][k]-old_initial[r['name']][k]) for r in report['fitting']
                      for k in ['identity_error','identity_budget','lpips','extra_wplus_rms']]
        assert max(initial_diff)<=1e-6, 'Changed non-age initial objective'
        lookup={(r['name'],r['condition']):r for r in old_assessment['outputs'] if r['route']=='free_all18' and r['condition']!='same'}
        pairs={}
        for route in exp['arms']:
            changes=[]
            for row in [r for r in outputs if r['route']==route]:
                before=lookup[row['name'],row['condition']]
                if any(x[k] is None for x in [before,row] for k in ['apparent_age','source_cosine']):continue
                changes.append(dict(name=row['name'],condition=row['condition'],
                    independent_error_change=abs(row['apparent_age']-row['target'])-abs(before['apparent_age']-before['target']),
                    identity_change=row['source_cosine']-before['source_cosine']))
            pairs[route]=dict(independent_after_minus_before={label:{metric:groups[route][label][metric]-old['groups']['free_all18'][label][metric]
                for metric in ['independent_mae','source_cosine']} for label in ['all_targets','older_to_adult','high_targets']},
                high_gap_change=groups[route]['high60to75_mean_gap']-old['groups']['free_all18']['high60to75_mean_gap'],paired_outputs=changes)
        out['robust_pair']=dict(before=previous.name,after=run.name,source_anchors_exact=True,frozen_networks_exact=True,
            initial_nonage_maximum_difference=max(initial_diff),
            baseline_parity=dict(count=len(parity),maximum_pixel_error=max(x['maximum'] for x in parity),maximum_mean_pixel_error=max(x['mean'] for x in parity)),
            before_groups=old['groups'],effects=pairs,source_view_diagnostics=report['source_view_diagnostics'],
            note='Four-view age supervision and optional regional perceptual retention. Same frozen head, start, cap, optimizer, budget and final step. Previous single-view fit is a completed paired control, not rerun. These codes are fitted to the six development cases and are not a universal age controller.')
    if exp.get('paired_robust_fit'):
        previous=ROOT/'deployment/training-runs'/exp['paired_robust_fit']
        old=json.loads((previous/'probe-summary.json').read_text())
        old_report=json.loads((previous/'evaluation/report.json').read_text())
        old_exp=json.loads((previous/'experiment.json').read_text())
        for key in ['targets','cases','learning_rate','steps_per_case_arm','retained_stylespace_channels','robust_views','regional_lpips_weights']:
            assert exp[key]==old_exp[key], 'Changed semantic paired setting: '+key
        assert report['source_ages']==old_report['source_ages']
        out['semantic_pair']=dict(before=previous.name,baseline='multiview_regions',candidate='semantic_regions',
            independent_after_minus_before={label:{metric:groups['semantic_regions'][label][metric]-old['groups']['multiview_regions'][label][metric]
                for metric in ['independent_mae','source_cosine']} for label in ['all_targets','older_to_adult','high_targets']},
            high_gap_change=groups['semantic_regions']['high60to75_mean_gap']-old['groups']['multiview_regions']['high60to75_mean_gap'],
            before_groups=old['groups']['multiview_regions'],
            semantic_gradient_preflight=report['semantic_preflight'],
            note='Only an additional frozen language/image age-stage loss, weight.5. The age prompts are auxiliary supervision, not calibrated ages. Both fits start from the same controller; no score-guided image search or GAN replacement.')
    write_json(run/'probe-summary.json',out); print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
