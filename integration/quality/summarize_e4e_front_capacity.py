"""Paired front-capacity effects alongside unchanged original quality gates."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image

from e4e_controller_study import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args();run=args.run.resolve()
    screen=json.loads((run/'numeric-screen.json').read_text())
    assessment=json.loads((run/'assessment.json').read_text())
    report=json.loads((run/'evaluation/report.json').read_text())
    groups=screen['groups'];comparisons=[]
    for before,after in [('frozen_fair','front_group4'),('frozen_fair','front_layer16'),('front_group4','front_layer16')]:
        first,second=groups[before],groups[after]
        contrasts={cohort:{m:second[cohort][m]-first[cohort][m] for m in ['proxy_mae','source_cosine','child_proxy_count']}
                   for cohort in ['all_targets','older_to_adult','high_targets']}
        pairs={}
        for row in assessment['outputs']:
            if row['split']!='controller_validation' or row['condition']=='same' or row['route'] not in [before,after]:continue
            pairs.setdefault((row['name'],row['condition']),{})[row['route']]=row
        deltas=[]
        for (name,condition),pair in pairs.items():
            a,b=pair[before],pair[after]
            if any(x[k] is None for x in [a,b] for k in ['apparent_age','source_cosine']):continue
            deltas.append(dict(name=name,condition=condition,
                age_error_change=abs(b['apparent_age']-b['target'])-abs(a['apparent_age']-a['target']),
                identity_change=b['source_cosine']-a['source_cosine']))
        comparisons.append(dict(before=before,after=after,after_minus_before=contrasts,
            high_target_gap_change=second['high_target_mean_gap']-first['high_target_mean_gap'],
            identity_drops_over02=sum(r['identity_change']<-.02 for r in deltas),
            age_error_worse_over1=sum(r['age_error_change']>1 for r in deltas),paired_outputs=deltas))
        # Quantify whether the correction changed native images at all. This is
        # a post-generation diagnostic, not a new selection/acceptance rule.
        native={(r['name'],r['condition'],r['route']):r for r in report['outputs']}
        differences=[]
        for (name,condition),pair in pairs.items():
            images=[]
            for route in [before,after]:
                with Image.open(run/'evaluation'/native[name,condition,route]['native']) as im:
                    images.append(np.asarray(im.convert('RGB'),dtype=np.float32))
            differences.append(float(np.abs(images[1]-images[0]).mean()))
        comparisons[-1]['native_pixel_mae_0_255']=dict(
            outputs=len(differences),mean=statistics.mean(differences),
            minimum=min(differences),maximum=max(differences))
    usage={}
    for route in ['front_group4','front_layer16']:
        rows=[r for r in report['outputs'] if r['route']==route and r['condition']!='same']
        # The worker's legacy field averages the complete18-layer residual,
        # including the10 unchanged layers, rather than the front8 alone.
        usage[route]=dict(mean_extra_wplus_rms=statistics.mean(r['front_residual_rms'] for r in rows),
                          maximum_extra_wplus_rms=max(r['front_residual_rms'] for r in rows),
                          scope='All18 W+ layers, including10 zero tail layers')
    output=dict(comparisons=comparisons,extra_branch_usage=usage,numeric_screen=screen['screens'],
        frozen_base_checks=json.loads((run/'base-editor-protection.json').read_text()),
        note='Paired deltas are diagnostics, not adjusted acceptance gates. Original old_layer age/span/identity limits stay fixed. Same requests and displacement caps do not match attained age, actual displacement or identity difficulty. All people are reused development/regression evidence; native adult-stage/attribute/texture review is mandatory. No automatic promotion.')
    write_json(run/'capacity-summary.json',output)
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
