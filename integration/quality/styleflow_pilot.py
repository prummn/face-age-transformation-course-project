"""Internal StyleFlow compatibility pilot, never imported by the demo backend.

Upstream: RameenAbdal/StyleFlow, ACM TOG 2021, CC BY-NC-SA 4.0.
No TensorFlow GUI, new GAN training, age-score retrieval or live promotion.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time

from native_age_pilot import sha256, write_json, submit, validate

ROOT = Path(os.environ.get('FACE_AGE_REPO', Path(__file__).resolve().parents[2]))
REV = '53a8c54c7f93fc97e1a8dc5893947e4c9df77d58'
PARENT = ROOT/'deployment/training-runs/e4e-age-attribute-20261129-020952'
RUNTIME = ROOT/'deployment/training-runs/e4e-glasses-20261128-074728/upstream'
NAMES = ['ffhq_67140', 'ffhq_60764', 'ffhq_64376']
TARGETS = [20, 40, 60, 65, 75]
ATTRIBUTES = ['gender', 'glasses', 'yaw', 'pitch', 'baldness', 'beard', 'age', 'expression']


def fit_context(upstream, output):
    """Fixed compatibility probe, not a new trained aging model."""
    import numpy as np
    with (upstream/'data/sg2latents.pickle').open('rb') as f:
        w = np.asarray(pickle.load(f)['Latent'], dtype=np.float64).reshape(1000, 18, 512)
    attrs = np.load(upstream/'data/attributes.npy').reshape(1000, 8)
    lights = np.load(upstream/'data/light.npy').reshape(1000, 9)
    x = w.mean(1); y = np.concatenate([lights, attrs], axis=1)
    order = np.random.default_rng(20261129).permutation(len(x)); tr, va = order[:800], order[800:]
    def fit(xx, yy):
        mean, std, ym = xx.mean(0), xx.std(0).clip(1e-6), yy.mean(0)
        z = (xx-mean)/std
        coef = np.linalg.solve(z.T@z+10*np.eye(512), z.T@(yy-ym))
        return mean, std, ym, coef
    mean, std, ym, coef = fit(x[tr], y[tr])
    pred = ((x[va]-mean)/std)@coef+ym
    pred = np.clip(pred, y[tr].min(0), y[tr].max(0))
    fields = ['light'+str(i) for i in range(9)]+ATTRIBUTES
    metrics = dict(train=800, validation=200, alpha=10, seed=20261129,
        mean_layer_spread=float(np.abs(w-w[:, :1]).max()),
        mae=dict(zip(fields, np.abs(pred-y[va]).mean(0).tolist())),
        age_r2=float(1-((pred[:, 15]-y[va, 15])**2).sum()/((y[va, 15]-y[va, 15].mean())**2).sum()),
        age_null_mae=float(np.abs(y[va, 15]-y[tr, 15].mean()).mean()),
        age_demo_range=[float(y[:, 15].min()), float(y[:, 15].max())],
        note='Held-out synthetic source-context estimate only. Real e4e W+ is a distribution shift; this is not an official real-image reproduction or editing result.')
    write_json(output/'context-probe.json', metrics)
    mean, std, ym, coef = fit(x, y)
    np.savez(output/'context-ridge.npz', mean=mean, std=std, ym=ym, coef=coef,
             minimum=y.min(0), maximum=y.max(0))
    return w, attrs, metrics


def prepare(parent=None):
    upstream = ROOT/'deployment/StyleFlow'
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=upstream, text=True).strip() != REV:
        raise ValueError('Wrong upstream revision')
    # A partial clone may need promised blobs even for status. Use the known
    # network route and a bounded timeout instead of silently hanging offline.
    if subprocess.check_output(['bash', str(ROOT/'integration/with_yicloud_network.sh'),
                                'git', 'status', '--porcelain'], cwd=upstream, text=True, timeout=90):
        raise ValueError('Preserve clean upstream checkout')
    if parent:
        validate(parent)
        if not (parent/'DONE').exists(): raise ValueError('Parent not complete')
    run = ROOT/'deployment/training-runs'/(('styleflow-adaptation-' if parent else 'styleflow-')+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True, exist_ok=False)
    for name in ['styleflow_pilot.py', 'native_age_pilot.py', 'run_styleflow.sh']:
        shutil.copy2(Path(__file__).with_name(name), run/'source'/name)
    shutil.copytree(upstream/'module', run/'flow/module', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(upstream/'README.md', run/'flow/UPSTREAM_README.md')
    # normalization imports only reduce_tensor. Preserve that function exactly
    # and avoid loading unrelated SVM/point-cloud plotting training utilities.
    utils = run/'flow/module/utils.py'; original = utils.read_text()
    shutil.copy2(utils, run/'flow/utils.py.original')
    reduce = next(n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef) and n.name=='reduce_tensor')
    utils.write_text('import torch.distributed as dist\n\n'+ast.get_source_segment(original, reduce)+'\n')
    if ast.dump(ast.parse(utils.read_text()).body[-1])!=ast.dump(reduce): raise ValueError('Changed reduce_tensor')
    shutil.copytree(RUNTIME, run/'upstream', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(PARENT/'model-specs.json', run/'model-specs.json')
    if parent:
        for name in ['context-ridge.npz', 'context-probe.json']: shutil.copy2(parent/name, run/name)
        import numpy as np
        attrs = np.load(upstream/'data/attributes.npy').reshape(1000, 8)
    else:
        _, attrs, _ = fit_context(upstream, run)
    records = {r['name']: r for r in json.loads((PARENT/'selection.json').read_text())}
    write_json(run/'selection.json', [records[n] for n in NAMES])
    assets = [upstream/'flow_weight/modellarge10k.pt']+[upstream/'data'/p for p in ['sg2latents.pickle', 'attributes.npy', 'light.npy']]
    manifest = [dict(path=str(p), bytes=p.stat().st_size, sha256=sha256(p),
        git_blob=subprocess.check_output(['git', 'rev-parse', 'HEAD:'+str(p.relative_to(upstream))], cwd=upstream, text=True).strip(),
        url='https://raw.githubusercontent.com/RameenAbdal/StyleFlow/'+REV+'/'+str(p.relative_to(upstream))) for p in assets]
    write_json(run/'styleflow-assets.json', dict(repository='https://github.com/RameenAbdal/StyleFlow',
        revision=REV, license='CC BY-NC-SA 4.0; academic research only (upstream README)', assets=manifest))
    # Two frontal, no-glasses controls chosen by upstream attributes before decoding.
    import numpy as np
    synthetic = []
    for gender, age in [(0, 25), (1, 55)]:
        valid = np.flatnonzero((abs(attrs[:, 2])<=15)&(abs(attrs[:, 3])<=15)&(attrs[:, 1]<.1)&(attrs[:, 0]==gender))
        i = int(valid[np.argmin(abs(attrs[valid, 6]-age))])
        synthetic.append(dict(name='official_'+str(i), index=i, attributes=attrs[i].tolist()))
    frozen = {str(p): sha256(p) for d in ['source', 'flow', 'upstream'] for p in (run/d).rglob('*') if p.is_file()}
    for p in [run/'selection.json', run/'model-specs.json', run/'styleflow-assets.json', run/'context-ridge.npz', run/'context-probe.json']+assets:
        frozen[str(p)] = sha256(p)
    for spec in json.loads((run/'model-specs.json').read_text()):
        p = ROOT/'deployment/gan-models/stylefeatureeditor'/spec['name']
        if p.stat().st_size != spec['bytes'] or sha256(p) != spec['sha256']: raise ValueError('Wrong '+spec['name'])
        frozen[str(p)] = spec['sha256']
    prior = json.loads((PARENT/'evaluation/report.json').read_text())
    for n in NAMES:
        r = records[n]
        if sha256(r['reference_path']) != r['reference_sha256']: raise ValueError('Changed source')
        frozen[r['reference_path']] = r['reference_sha256']
        zero = next(o for o in prior['outputs'] if o['name']==n and o['route']=='smooth_minus12' and o['scale']==0)
        path = PARENT/'evaluation'/zero['native']; frozen[str(path)] = sha256(path)
    routes = ['direct_keep_w23', 'mean_transport', 'mean_transport_keep_w23'] if parent else ['official_4_8', 'all_layers_control']
    if parent:
        parent_report = json.loads((parent/'evaluation/report.json').read_text())
        frozen[str(parent/'evaluation/report.json')] = sha256(parent/'evaluation/report.json')
        for row in parent_report['outputs']:
            if row['condition']=='20' and row['layer_route']=='all_layers_control':
                path = parent/'evaluation'/row['native']
                if sha256(path)!=row['sha256']: raise ValueError('Changed parent output')
                frozen[str(path)] = row['sha256']
    write_json(run/'experiment.json', dict(profile='styleflow_internal_compatibility', frozen_inputs=frozen,
        worker_launcher='run_styleflow.sh', training=False, gpu=1, upstream_revision=REV,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        real_names=NAMES, synthetic=synthetic, targets=TARGETS, routes=routes,
        parent_run=str(parent) if parent else None,
        contexts=['ridge', 'source_assisted'], expected_outputs=(len(NAMES)*2+len(synthetic))*len(routes)*(len(TARGETS)+1),
        protocol=[
            'Internal gate only; no automatic gallery, default checkpoint change, training or output selection.',
            'First decode two official latents with exact upstream conditions. Real images reuse the verified e4e/config-F baseline.',
            'Ridge source context uses only official synthetic latent/condition pairs, fixed split/alpha/seed; no validation-image fitting.',
            'Source-assisted diagnostic overrides reference FairFace pseudo age, published gender (male=1) and manually known no-glasses. It is not an automatic production pipeline.',
            'All other attributes and lighting stay fixed; no beard removal or per-image target routing.',
            'Each target independently starts at the same source W+ and source context. Target context age is exactly requested, without the UI .93 gain.',
            'Official age edit changes W+ indices4..7. Full18-layer control tests whether that mask hides age structure.',
            'Follow-up only: direct_keep_w23 restores indices2..3, the official glasses-edit layers. mean_transport computes the nonlinear age delta on broadcast mean W and adds it to source W+, preserving its layer residual. Combined control applies both. Same settings for everyone; no fitted age map or age-score selection.',
            '65 is the official UI maximum; 75 is an explicitly extrapolated stress test, not demonstrated training coverage.',
            'Native1024 raw GAN outputs only. No restoration, pixel compositing, upsampling or age-estimator selection.',
            'Frozen weights and running statistics checked before/after; only upstream ODE _num_evals diagnostic buffers excluded.',
            'Minimal module.utils import retains the original reduce_tensor function AST exactly; unused SVM/plotting utilities are archived separately.',
            'Same-condition forward/reverse, baseline reconstruction parity and deterministic repeat checked before promotion.',
            'Three previously seen development portraits, not holdout; unseen41 untouched.']))
    print(run, flush=True)


def worker(run):
    started = time.monotonic(); exp = validate(run)
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION') != '1' or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated GPU required')
    torch.set_num_threads(4); torch.manual_seed(20261129)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(run/'upstream')); sys.path.insert(0, str(run/'flow'))
    from inference_only import InferenceOnly
    from module.flow import build_model, count_nfe
    write_json(run/'device.json', dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), device_count=1, memory_bytes=torch.cuda.get_device_properties(0).total_memory))
    load_tick = time.monotonic()
    weights = {s['name']: ROOT/'deployment/gan-models/stylefeatureeditor'/s['name'] for s in json.loads((run/'model-specs.json').read_text())}
    model = InferenceOnly(weights['sfe_editor_light.pt'], weights['e4e_ffhq_encode.pt'], weights['stylegan2-ffhq-config-f.pt'])
    flow = build_model(512, (512,)*5, 17, 1, True).cuda().eval().requires_grad_(False)
    flow.load_state_dict(torch.load(ROOT/'deployment/StyleFlow/flow_weight/modellarge10k.pt', map_location='cpu', weights_only=True), strict=True)
    torch.cuda.synchronize(); load_seconds = time.monotonic()-load_tick
    def fingerprint():
        h = hashlib.sha256(); excluded = []
        for prefix, m in [('gan', model), ('flow', flow)]:
            for k, v in m.state_dict().items():
                if prefix=='flow' and k.endswith('._num_evals'):
                    excluded.append(prefix+'.'+k); continue
                h.update((prefix+'.'+k).encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        h.update(model.latent_avg.detach().cpu().numpy().tobytes())
        return h.hexdigest(), excluded
    before, excluded = fingerprint()
    ridge = np.load(run/'context-ridge.npz', allow_pickle=False)
    upstream = ROOT/'deployment/StyleFlow'
    with (upstream/'data/sg2latents.pickle').open('rb') as f:
        official_w = np.asarray(pickle.load(f)['Latent'], dtype=np.float32).reshape(1000, 18, 512)
    attributes = np.load(upstream/'data/attributes.npy').reshape(1000, 8)
    lighting = np.load(upstream/'data/light.npy').reshape(1000, 9)
    def estimate(w):
        x = w.detach().cpu().numpy().mean((0, 1))
        y = ((x-ridge['mean'])/ridge['std'])@ridge['coef']+ridge['ym']
        return np.clip(y, ridge['minimum'], ridge['maximum']).astype(np.float32)
    @torch.inference_mode()
    def decode(w):
        y, _ = model.decoder([w], input_is_latent=True, randomize_noise=False)
        if tuple(y.shape)!=(1, 3, 1024, 1024) or not torch.isfinite(y).all(): raise ValueError('Bad native1024')
        return ((y[0].clamp(-1, 1)+1)*127.5).permute(1, 2, 0).byte().cpu().numpy()
    def solve(w, c, reverse=False):
        # odeint_adjoint performs its own autograd for divergence even at eval.
        # torch.inference_mode would break this. Model parameters remain frozen.
        torch.manual_seed(20261129)
        with torch.no_grad():
            out, _ = flow(w.clone(), c.clone(), torch.zeros(1, 18, 1, device='cuda'), reverse)
        return out.detach(), count_nfe(flow)
    outdir = run/'evaluation'; outdir.mkdir(exist_ok=False)
    real = json.loads((run/'selection.json').read_text())
    records = [dict(**s, kind='synthetic', source_age=s['attributes'][6]) for s in exp['synthetic']]+[dict(**r, kind='real') for r in real]
    report = dict(records=records, outputs=[], controls=[], model_load_seconds=load_seconds,
        native_size=1024, training=False, source_contexts=[], excluded_diagnostic_buffers=excluded)
    prior = json.loads((PARENT/'evaluation/report.json').read_text())
    for record in records:
        name = record['name']; folder = outdir/name; folder.mkdir()
        if record['kind']=='real':
            rgb = np.array(Image.open(record['reference_path']).convert('RGB'), copy=True)
            Image.fromarray(rgb).save(folder/'reference.png')
            with torch.inference_mode():
                x = torch.from_numpy(rgb).permute(2, 0, 1)[None].cuda().float()/127.5-1
                w = model.e4e_encoder(F.interpolate(x, (256, 256), mode='bilinear', align_corners=False))+model.latent_avg
            w = w.clone(); recon = decode(w)
            baseline = next(o for o in prior['outputs'] if o['name']==name and o['route']=='smooth_minus12' and o['scale']==0)
            expected = np.array(Image.open(PARENT/'evaluation'/baseline['native']))
            diff = np.abs(recon.astype(float)-expected.astype(float))
            report['controls'].append(dict(name=name, kind='baseline_reconstruction', max_pixel_error=float(diff.max()), mean_pixel_error=float(diff.mean())))
            if diff.max()>8 or diff.mean()>.1: raise ValueError('Baseline reconstruction changed')
            context = estimate(w); assisted = context.copy()
            assisted[9] = float(record['publisher_gender']=='male')
            assisted[10] = float(record['reference_glasses'])
            assisted[15] = record['source_age']
            contexts = [('ridge', context), ('source_assisted', assisted)]
        else:
            i = record['index']; w = torch.from_numpy(official_w[i:i+1].copy()).cuda()
            recon = decode(w); Image.fromarray(recon).save(folder/'reference.png')
            contexts = [('official', np.concatenate([lighting[i], attributes[i]]).astype(np.float32))]
        Image.fromarray(recon).save(folder/'reconstruction.png')
        np.save(folder/'source_w.npy', w.detach().cpu().numpy(), allow_pickle=False)
        for context_kind, values in contexts:
            report['source_contexts'].append(dict(name=name, context_kind=context_kind, values=values.tolist()))
            source_c = torch.from_numpy(values.copy()).reshape(1, 17, 1, 1).cuda()
            torch.cuda.synchronize(); tick = time.monotonic()
            z, forward_nfe = solve(w, source_c)
            torch.cuda.synchronize(); forward_seconds = time.monotonic()-tick
            back, back_nfe = solve(z, source_c, True)
            delta = back-w
            rms = float(delta.square().mean().sqrt()); maximum = float(delta.abs().max())
            relative = rms/(float(w.square().mean().sqrt())+1e-12)
            roundtrip = decode(back)
            pix = float(np.abs(roundtrip.astype(float)-recon.astype(float)).mean())
            report['controls'].append(dict(name=name, context_kind=context_kind, kind='same_context_roundtrip',
                latent_rmse=rms, latent_max=maximum, latent_relative_rmse=relative, pixel_mae=pix,
                forward_nfe=forward_nfe, reverse_nfe=back_nfe, forward_seconds=forward_seconds))
            if not np.isfinite(relative) or relative>.01 or pix>1: raise ValueError('Flow roundtrip failed numerical gate')
            if exp.get('parent_run'):
                mean_w = w.mean(1, keepdim=True).expand_as(w).clone()
                mean_z, _ = solve(mean_w, source_c)
                mean_back, _ = solve(mean_z, source_c, True)
                mean_error = float((mean_back-mean_w).square().mean().sqrt())
                report['controls'].append(dict(name=name, context_kind=context_kind, kind='mean_w_roundtrip', latent_rmse=mean_error))
                if not np.isfinite(mean_error) or mean_error>.005: raise ValueError('Mean W roundtrip failed')
            for condition, target in [('same', float(values[15]))]+[(str(t), t) for t in TARGETS]:
                torch.cuda.synchronize(); tick = time.monotonic()
                target_c = source_c.clone(); target_c[0, 15, 0, 0] = target
                edited, nfe = solve(z, target_c, True)
                if exp.get('parent_run'):
                    mean_edited, mean_nfe = solve(mean_z, target_c, True)
                    transported = w+mean_edited-mean_w
                    if condition=='20':
                        parent = Path(exp['parent_run'])
                        old = np.array(Image.open(parent/'evaluation'/name/(context_kind+'_all_layers_control_20.png')))
                        error = np.abs(decode(edited).astype(float)-old.astype(float))
                        report['controls'].append(dict(name=name,context_kind=context_kind,kind='parent_direct_parity',maximum=float(error.max()),mean=float(error.mean())))
                        if error.max()>1 or error.mean()>.01: raise ValueError('Parent direct control changed')
                torch.cuda.synchronize(); reverse_seconds = time.monotonic()-tick
                for route in exp['routes']:
                    latent = (transported if route.startswith('mean_transport') else edited).clone()
                    if route=='official_4_8':
                        latent[:, :4] = w[:, :4]; latent[:, 8:] = w[:, 8:]
                    if route.endswith('keep_w23'):
                        latent[:, 2:4] = w[:, 2:4]
                    torch.cuda.synchronize(); decode_tick = time.monotonic()
                    rgbout = decode(latent)
                    torch.cuda.synchronize(); decode_seconds = time.monotonic()-decode_tick
                    filename = context_kind+'_'+route+'_'+condition+'.png'
                    path = folder/filename; Image.fromarray(rgbout).save(path)
                    with Image.open(path) as check:
                        check.load()
                        if check.format!='PNG' or check.size!=(1024, 1024): raise ValueError('Invalid PNG')
                    report['outputs'].append(dict(name=name, kind=record['kind'], context_kind=context_kind,
                        route=context_kind+'_'+route, layer_route=route, condition=condition, target=target,
                        extrapolated=target>65, source_age=float(values[15]), native=str(path.relative_to(outdir)),
                        sha256=sha256(path), reverse_nfe=nfe, reverse_seconds=reverse_seconds,
                        forward_seconds=forward_seconds, decode_seconds=decode_seconds,
                        request_seconds=time.monotonic()-tick, latent_edit_rmse=float((latent-w).square().mean().sqrt())))
                if name==NAMES[0] and context_kind=='ridge' and condition=='20':
                    again, _ = solve(z, target_c, True)
                    equal = torch.equal(edited, again)
                    report['controls'].append(dict(name=name, kind='deterministic_repeat', exact=equal))
                    if not equal: raise ValueError('Non-deterministic repeat')
            write_json(outdir/'report.partial.json', report)
            print('GENERATED', name, context_kind, 'outputs', len(report['outputs']), flush=True)
    after, _ = fingerprint()
    write_json(run/'frozen-verification.json', dict(before=before, after=after, equal=before==after, excluded=excluded))
    if before!=after: raise ValueError('Frozen model state changed')
    if len(report['outputs'])!=exp['expected_outputs']: raise ValueError('Incomplete experiment')
    report.update(total_seconds=time.monotonic()-started, peak_memory_bytes=torch.cuda.max_memory_allocated())
    write_json(outdir/'report.json', report); (run/'DONE').write_text('ok\n')
    print('STYLEFLOW_DONE', report['total_seconds'], flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'adapt', 'submit', 'worker']); p.add_argument('run', nargs='?', type=Path)
    a = p.parse_args()
    if a.action=='prepare': prepare()
    elif a.run is None: p.error('run required')
    elif a.action=='adapt': prepare(a.run.resolve())
    else: globals()[a.action](a.run.resolve())
