"""Bounded e4e diagnostic: dense age response and source facial-hair handles.

The apparent-age nearest-neighbour display is a calibration diagnostic, not a
numerical age-conditioned model. All settings and failures remain available.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from probe_inversion import sha256, write_json
from sfe_study import ROOT, REV, submit, validate

PARENT = ROOT/'deployment/training-runs/e4e-schedule-cpu-20261128-094856'
RUNTIME = ROOT/'deployment/training-runs/e4e-glasses-20261128-074728'
NAMES = ['ffhq_61580', 'ffhq_67140', 'ffhq_60764', 'ffhq_68335',
         'ffhq_64376', 'ffhq_64919']
SCALES = [i/4 for i in range(-24, 1)] + [2.5, 5., 7.5, 10.]
ROUTES = ['smooth_minus12', 'source_beard', 'source_beard_presentation']
TARGETS = [20, 30, 40, 50, 60, 70, 75]


def prepare():
    upstream = ROOT/'deployment/StyleFeatureEditor'
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=upstream, text=True).strip() != REV:
        raise ValueError('Wrong upstream revision')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=upstream, text=True):
        raise ValueError('Preserve clean upstream')
    code = ast.parse((upstream/'editings/latent_editor.py').read_text())
    mapping = ast.literal_eval(next(n.value for n in code.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'STYLESPACE_IDX' for t in n.targets)))
    assignment = next(n for n in ast.walk(code) if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == 'stylespace_directions' for t in n.targets))
    handles = ast.literal_eval(assignment.value)
    channels = {k: [[mapping[layer], channel] for layer, channel in handles[k]]
                for k in ['goatee', 'sideburns', 'gender']}
    records = {r['name']: r for r in json.loads((PARENT/'selection.json').read_text())}
    run = ROOT/'deployment/training-runs'/('e4e-age-attribute-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True, exist_ok=False)
    for name in ['e4e_age_attribute_pilot.py', 'sfe_study.py', 'probe_inversion.py']:
        shutil.copy2(Path(__file__).with_name(name), run/'source'/name)
    shutil.copy2(ROOT/'integration/source_color.py', run/'source/source_color.py')
    shutil.copytree(RUNTIME/'upstream', run/'upstream', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(PARENT/'model-specs.json', run/'model-specs.json')
    write_json(run/'selection.json', [records[n] for n in NAMES])
    (run/'source/run_sfe.sh').write_text('''#!/usr/bin/env bash
set -euo pipefail
repo="$1"
run="$2"
cd "$repo"
exec >> "$run/worker.log" 2>&1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export FACE_AGE_REPO="$repo" FACE_AGE_EXPERIMENT_ALLOCATION=1 HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -m venv --system-site-packages /tmp/face-age-e4e-age-attribute
py=/tmp/face-age-e4e-age-attribute/bin/python
"$py" -m pip install --no-index --no-deps "$repo"/deployment/wheels/opencv_python_headless-4.11.0.86-*.whl
"$py" "$run/source/e4e_age_attribute_pilot.py" worker "$run"
''')
    frozen = {str(p): sha256(p) for d in ['source', 'upstream'] for p in (run/d).rglob('*') if p.is_file()}
    for p in [run/'selection.json', run/'model-specs.json', PARENT/'evaluation/report.json', PARENT/'summary.json']:
        frozen[str(p)] = sha256(p)
    for n in NAMES:
        r = records[n]
        if sha256(r['reference_path']) != r['reference_sha256']:
            raise ValueError('Source changed')
        frozen[r['reference_path']] = r['reference_sha256']
    write_json(run/'experiment.json', dict(profile='e4e_age_attribute_diagnostic', gpu=1,
        device='cuda:0', training=False, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        upstream_commit=REV, parent_run=str(PARENT), cases=len(NAMES), scales=SCALES,
        routes=ROUTES, channels=channels, frozen_inputs=frozen, targets=TARGETS,
        expected_outputs=len(NAMES)*(len(SCALES)+2*5),
        recipe='Frozen e4e + norm-preserved eyeglass-orthogonal age direction + smooth -12. Dense quarter-step younger scan; positive controls retain two official facial-hair StyleSpace handles, with/without one additional gender-presentation handle. Retention follows the same smooth age gate; no sex classifier, source-based routing, pixel blending, training, or age boost.',
        criteria=dict(reconstruction_exact=True, identity_drop_limit=.02, age_abs_change_limit=2.,
                      target_proxy_tolerance=5., no_automatic_promotion=True),
        limitations=['Six already inspected development portraits, not independent evaluation.',
            'The source age and output scores are appearance proxies, not chronological ages.',
            'Nearest-age selection and evaluation use the same estimator; resulting error is an in-sample retrieval diagnostic, not validated numerical age control.',
            'Published semantic channels are incomplete and entangled, especially moustache vs goatee. The extra gender handle may change identity and valid aging.',
            'Source channel preservation protects reconstructed attributes, which may already differ from the input.',
            'No confirmed bearded-source preservation control in this small pilot; no universal facial-hair claim.',
            'Unseen41 reserve untouched; default application and research recipe preserved.']))
    print('PREPARED', run, flush=True)


def worker(run):
    exp, weights = validate(run)
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    from source_color import preserve_source_chroma
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION') != '1' or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated GPU required')
    torch.set_num_threads(4); cv2.setNumThreads(2); torch.manual_seed(20261127)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(run/'upstream'))
    from inference_only import InferenceOnly
    from stylespace import get_stylespace_from_w
    started = time.monotonic()
    model = InferenceOnly(weights['sfe_editor_light.pt'], weights['e4e_ffhq_encode.pt'], weights['stylegan2-ffhq-config-f.pt'])
    age = torch.load(run/'upstream/age.pt', map_location='cuda', weights_only=False).reshape(1, 1, 512).expand(1, 18, 512).clone()
    glasses = torch.from_numpy(np.load(run/'upstream/eyeglasses.npy', allow_pickle=False)).reshape(1, 18, 512).cuda()
    direction = age-(age*glasses).sum()/glasses.square().sum()*glasses
    direction *= age.norm()/direction.norm()
    def fingerprint():
        h = hashlib.sha256()
        for k, v in model.state_dict().items():
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        h.update(model.latent_avg.cpu().numpy().tobytes()); h.update(direction.cpu().numpy().tobytes())
        return h.hexdigest()
    before = fingerprint()
    det = cv2.FaceDetectorYN.create(str(ROOT/'deployment/model-files/face-age/models/yunet/face_detection_yunet_2023mar.onnx'), '', (256, 256), .6, .3, 100)
    rec = cv2.FaceRecognizerSF.create(str(ROOT/'deployment/gan-research/face_recognition_sface_2021dec.onnx'), '')
    def feature(rgb):
        bgr = cv2.cvtColor(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        _, faces = det.detect(bgr)
        if faces is None: return None
        f = rec.feature(rec.alignCrop(bgr, max(faces, key=lambda x: x[2]*x[3]))).ravel()
        return f/(np.linalg.norm(f)+1e-12)
    @torch.inference_mode()
    def infer(w, source, scale, route):
        t = min(1., max(0., scale/7.5)); gate = t*t*(3-2*t)
        edited = w+scale/2*direction-12*gate*glasses
        if route == ROUTES[0]:
            y, _ = model.decoder([edited], input_is_latent=True, randomize_noise=False)
        else:
            styles, rgb = get_stylespace_from_w(edited, model.decoder)
            keys = ['goatee', 'sideburns']+(['gender'] if route == ROUTES[2] else [])
            for key in keys:
                for layer, channel in exp['channels'][key]:
                    styles[layer][:, channel] = styles[layer][:, channel]*(1-gate)+source[0][layer][:, channel]*gate
            y, _ = model.decoder((styles, rgb), is_stylespace=True, input_is_latent=True, randomize_noise=False)
        if tuple(y.shape) != (1, 3, 1024, 1024) or not torch.isfinite(y).all():
            raise ValueError('Invalid native output')
        return ((y[0].clamp(-1, 1)+1)*127.5).permute(1, 2, 0).byte().cpu().numpy()
    prior = json.loads((PARENT/'evaluation/report.json').read_text())
    lookup = {(o['name'], o['scale']): o for o in prior['outputs'] if o['route'] == ROUTES[0]}
    out = run/'evaluation'; out.mkdir(exist_ok=False)
    records = json.loads((run/'selection.json').read_text())
    report = dict(records=records, routes=ROUTES, scales=SCALES, outputs=[], timings=[])
    parity = []; protected = []; repeats = []
    for record in records:
        name = record['name']; folder = out/name; folder.mkdir()
        shutil.copy2(record['reference_path'], folder/'reference.png')
        source = np.array(Image.open(folder/'reference.png').convert('RGB'), copy=True)
        source_id = feature(source)
        torch.cuda.synchronize(); tick = time.monotonic()
        with torch.inference_mode():
            x = torch.from_numpy(source).permute(2, 0, 1)[None].cuda().float()/127.5-1
            w = model.e4e_encoder(F.interpolate(x, (256, 256), mode='bilinear', align_corners=False))+model.latent_avg
            ss = get_stylespace_from_w(w, model.decoder)
        torch.cuda.synchronize()
        report['timings'].append(dict(name=name, inversion_seconds=time.monotonic()-tick))
        for scale in SCALES:
            baseline = None
            for route in (ROUTES if scale >= 0 else ROUTES[:1]):
                torch.cuda.synchronize(); tick = time.monotonic()
                y = infer(w, ss, scale, route)
                torch.cuda.synchronize(); seconds = time.monotonic()-tick
                if route == ROUTES[0]: baseline = y
                elif scale == 0:
                    equal = np.array_equal(y, baseline); protected.append(dict(name=name, route=route, exact=equal))
                    if not equal: raise ValueError('Source retention changes zero reconstruction')
                if route == ROUTES[0] and (name, scale) in lookup:
                    previous = np.array(Image.open(PARENT/'evaluation'/lookup[name, scale]['native']))
                    diff = np.abs(y.astype(int)-previous.astype(int))
                    parity.append(dict(name=name, scale=scale, max_pixel_error=int(diff.max()), mean_pixel_error=float(diff.mean())))
                    if diff.max() > 8 or diff.mean() > .1: raise ValueError('Baseline changed beyond cross-device tolerance')
                if name == NAMES[0] and scale == 10:
                    equal = np.array_equal(y, infer(w, ss, scale, route)); repeats.append(dict(route=route, exact=equal))
                    if not equal: raise ValueError('Non-deterministic inference')
                path = folder/(route+'_scale_'+format(scale, 'g')+'.png')
                Image.fromarray(y).save(path)
                color = path.with_name(path.stem+'_color.png')
                c, _ = preserve_source_chroma(source, y); Image.fromarray(c).save(color)
                f = feature(y)
                report['outputs'].append(dict(name=name, route=route, scale=scale, native=str(path.relative_to(out)),
                    preserved=str(color.relative_to(out)), sha256=sha256(path),
                    source_cosine=float(source_id@f) if source_id is not None and f is not None else None,
                    detected=f is not None, model_inference_seconds=seconds))
        write_json(out/'report.partial.json', report); print('CASE', name, len(report['outputs']), flush=True)
    after = fingerprint()
    if before != after: raise ValueError('Frozen model changed')
    if len(report['outputs']) != exp['expected_outputs']: raise ValueError('Incomplete output set')
    write_json(run/'frozen-verification.json', dict(before=before, after=after, equal=True))
    write_json(run/'parity.json', dict(checks=parity, cross_device=True))
    write_json(run/'protected.json', dict(checks=protected, exact=True))
    write_json(run/'repeatability.json', dict(checks=repeats, exact=True))
    write_json(run/'device.json', dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), device_count=1, peak_bytes=torch.cuda.max_memory_allocated()))
    report['total_seconds'] = time.monotonic()-started; write_json(out/'report.json', report)
    (run/'DONE').write_text('success\n'); print('DIAGNOSTIC_DONE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'submit', 'worker'])
    p.add_argument('run', nargs='?', type=Path); a = p.parse_args()
    if a.action == 'prepare': prepare()
    elif a.run is None: p.error('run required')
    elif a.action == 'submit': submit(a.run.resolve())
    else: worker(a.run.resolve())
