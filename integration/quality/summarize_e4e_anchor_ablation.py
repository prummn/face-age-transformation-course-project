"""Report all fixed 2x2 contrasts; no model selection or promotion."""
import argparse
import json
from pathlib import Path

from e4e_controller_study import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    run=args.run.resolve()
    exp=json.loads((run/'experiment.json').read_text())
    screen=json.loads((run/'numeric-screen.json').read_text())
    groups=screen['groups']
    metrics=['proxy_mae','source_cosine','child_proxy_count','critic_child_probability']
    contrasts=[]
    for anchor in ['fair','ldl']:
        first,second=anchor+'_anchor_fair',anchor+'_anchor_ldl'
        contrasts.append(dict(factor='supervision',fixed_anchor=anchor,before=first,after=second))
    for supervision in ['fair','ldl']:
        first,second='fair_anchor_'+supervision,'ldl_anchor_'+supervision
        contrasts.append(dict(factor='anchor',fixed_supervision=supervision,before=first,after=second))
    for item in contrasts:
        first,second=groups[item['before']],groups[item['after']]
        item['after_minus_before']={cohort:{m:second[cohort][m]-first[cohort][m] for m in metrics}
                                    for cohort in ['all_targets','older_to_adult','high_targets']}
        item['high_target_gap_change']=second['high_target_mean_gap']-first['high_target_mean_gap']
    factorial={}
    for cohort in ['all_targets','older_to_adult','high_targets']:
        factorial[cohort]={}
        for metric in metrics:
            ff=groups['fair_anchor_fair'][cohort][metric]
            fl=groups['fair_anchor_ldl'][cohort][metric]
            lf=groups['ldl_anchor_fair'][cohort][metric]
            ll=groups['ldl_anchor_ldl'][cohort][metric]
            factorial[cohort][metric]=dict(
                supervision_average_effect=((fl-ff)+(ll-lf))/2,
                anchor_average_effect=((lf-ff)+(ll-fl))/2,
                interaction_difference_of_differences=(ll-lf)-(fl-ff))
    result=dict(run=run.name,arms=exp['arms'],contrasts=contrasts,factorial=factorial,
                numeric_screen=screen['screens'],repeat=json.loads((run/'repeat-weights.json').read_text()),
                note='Effects are after-minus-before; negative age error and positive identity are favorable proxies. Same requested targets do not match attained age or edit strength. All ten controller-validation portraits are reused regression/development evidence, not fresh confirmation. No automatic promotion; native adult-stage, attribute and texture review is required.')
    write_json(run/'factorial-summary.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
