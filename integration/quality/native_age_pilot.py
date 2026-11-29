"""Bounded native numerical-age GAN pilot; no fitting or target retrieval."""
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

ROOT = Path(os.environ.get('FACE_AGE_REPO', Path(__file__).resolve().parents[2]))
PARENT = ROOT/'deployment/training-runs/e4e-age-attribute-20261129-020952'
VARIANTS = ['training_norm_eval', 'space_norm_eval', 'space_norm_batchstats']
TARGETS = [20, 40, 60, 75]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path); tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); tmp.replace(path)


def prepare():
    upstream = ROOT/'deployment/FRAN'
    spec = json.loads((ROOT/'integration/models/fran-public.json').read_text())
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=upstream, text=True).strip() != spec['revision']:
        raise ValueError('Wrong upstream revision')
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=upstream, text=True):
        raise ValueError('Keep upstream checkout clean')
    app = ROOT/'deployment/model-review-20261129/fran-hf-app.raw'
    def classes(path):
        return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef)}
    a, b = classes(upstream/'models/generator.py'), classes(app)
    if not a or any(b.get(k) != v for k, v in a.items()):
        raise ValueError('Published Space and current repo generator architecture differ')
    run = ROOT/'deployment/training-runs'/('native-age-fran-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True, exist_ok=False)
    for name in ['native_age_pilot.py', 'run_native_age.sh']:
        shutil.copy2(Path(__file__).with_name(name), run/'source'/name)
    shutil.copy2(ROOT/'integration/source_color.py', run/'source/source_color.py')
    shutil.copy2(upstream/'models/generator.py', run/'source/generator.py')
    shutil.copy2(upstream/'LICENSE', run/'source/FRAN_LICENSE')
    shutil.copy2(app, run/'source/published-app.txt')
    shutil.copy2(ROOT/'integration/models/fran-public.json', run/'model-spec.json')
    records = json.loads((PARENT/'selection.json').read_text())
    write_json(run/'selection.json', records)
    weight = ROOT/'deployment/gan-models/fran'/spec['name']
    if weight.stat().st_size != spec['bytes'] or sha256(weight) != spec['sha256']:
        raise ValueError('Wrong checkpoint')
    frozen = {str(p): sha256(p) for p in (run/'source').iterdir() if p.is_file()}
    for p in [run/'selection.json', run/'model-spec.json', weight]: frozen[str(p)] = sha256(p)
    for row in records:
        if sha256(row['reference_path']) != row['reference_sha256']: raise ValueError('Changed reference')
        frozen[row['reference_path']] = row['reference_sha256']
    write_json(run/'experiment.json', dict(profile='native_numeric_age_fran', frozen_inputs=frozen,
        code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        variants=VARIANTS, primary_variant=VARIANTS[0], targets=TARGETS, cases=len(records),
        expected_outputs=len(records)*(1+len(TARGETS))*len(VARIANTS), training=False, gpu=1,
        input_size=512, output_size=512, source_ages='Fixed shared FairFace pseudo ages from prior selection; not chronological ages',
        protocol=['All targets passed directly as target_age/100 map. No estimator-guided selection, fitting or interpolation.',
                  'Primary uses current upstream training normalization [-1,1], frozen eval BatchNorm.',
                  'Compatibility: published Space [0,1] with frozen eval BatchNorm.',
                  'Reproduction control: Space [0,1], per-image training BatchNorm without buffer updates. No optimization.',
                  'Published checkpoint normalization is unrecorded. Controls are all retained, not chosen by an age score.',
                  'All models strictly loaded. CV2 linear512 resize used consistently for model input and residual base.',
                  'Clip before uint8 to prevent published app overflow wrapping; retain clipping statistics.',
                  'Native512 raw PNG and separate optional source chroma; no repair, upscaling, parsing or compositing.',
                  'Previously seen six development cases, not independent holdout; no auto live replacement.']))
    print(run, flush=True)


def validate(run):
    exp = json.loads((run/'experiment.json').read_text())
    for path, digest in exp['frozen_inputs'].items():
        if sha256(path) != digest: raise ValueError('Changed frozen input: '+path)
    return exp


def submit(run):
    exp = validate(run)
    if (run/'receipt.json').exists(): raise ValueError('Already submitted')
    sys.path.insert(0, str(ROOT/'integration'))
    from deploy_yicloud import client, IMAGE
    job, ctx = client()
    active = job.list_jobs(ctx, job.models.ListJobsReq(Project='fdj-infra', ZoneId='cn-shanghai-a',
        JobNames='face-age', Self=True, Limit=100, Phases='Pending,Running,Inqueue,Starting,Stopping'))
    if active.Items: raise RuntimeError('One-card limit: existing face-age job')
    name = 'face-age-'+run.name
    payload = dict(Name=name, Project='fdj-infra', ZoneId='cn-shanghai-a', QuotaGroup='fdj_gpu_taskpool',
        Priority='3', UsePrivateMachine=False, AutoDeleteDuration='168h', TaskSpecs={'compare': dict(
            Command=['bash', str(run/'source'/exp.get('worker_launcher', 'run_native_age.sh')), str(ROOT), str(run)],
            Env={}, Image=IMAGE, Replicas=1, CPU='4', Memory='16Gi', GPU='1', Internet=False,
            MaxRunningDuration='15m', MaxWaitDuration='10m', RestartPolicy='Never',
            MountGPFS='gpfs://gpfs2/haobinzhang:/root')})
    write_json(run/'request.json', payload)
    req = payload | {'TaskSpecs': {k: job.models.CreateJobReqTaskSpec(**v) for k, v in payload['TaskSpecs'].items()}}
    try: result = job.create_job(ctx, job.models.CreateJobReq(**req))
    except Exception:
        found = job.list_jobs(ctx, job.models.ListJobsReq(Project='fdj-infra', ZoneId='cn-shanghai-a', JobNames=name, Self=True, Limit=100))
        exact = [x for x in found.Items or [] if x.Name == name]
        if not exact: raise
        result = exact[0]
    receipt = dict(job_id=result.JobId, name=name, run_dir=str(run), gpus=1,
        submitted_at=datetime.now(timezone.utc).isoformat())
    write_json(run/'receipt.json', receipt); print(json.dumps(receipt), flush=True)


def worker(run):
    started = time.monotonic(); exp = validate(run)
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from generator import Generator
    from source_color import preserve_source_chroma
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION') != '1' or torch.cuda.device_count() != 1:
        raise ValueError('Expected one dedicated GPU')
    torch.set_num_threads(4); cv2.setNumThreads(2); torch.manual_seed(20261129)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    write_json(run/'device.json', dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), device_count=torch.cuda.device_count(),
        memory_bytes=torch.cuda.get_device_properties(0).total_memory))
    load_started = time.monotonic()
    model = Generator().cuda().eval().requires_grad_(False)
    spec = json.loads((run/'model-spec.json').read_text())
    ckpt = torch.load(ROOT/'deployment/gan-models/fran'/spec['name'], map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt, strict=True); del ckpt
    torch.cuda.synchronize(); load_seconds = time.monotonic()-load_started
    write_json(run/'checkpoint-info.json', dict(strict=True, parameters=sum(p.numel() for p in model.parameters())))
    def fingerprint():
        h = hashlib.sha256()
        for k, v in model.state_dict().items():
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before = fingerprint(); records = json.loads((run/'selection.json').read_text()); outputs = []; repeats = []; warmups = []
    outdir = run/'evaluation'; outdir.mkdir()
    def configure(variant):
        model.eval()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.track_running_stats = variant != 'space_norm_batchstats'
                m.train(variant == 'space_norm_batchstats')
    @torch.inference_mode()
    def infer(rgb, source_age, target_age, variant):
        x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].cuda().float()
        denom = 127.5 if variant == 'training_norm_eval' else 255.
        offset = 1. if variant == 'training_norm_eval' else 0.
        x = x/denom-offset
        maps = torch.empty((1, 2, 512, 512), device='cuda')
        maps[:, 0].fill_(source_age/100); maps[:, 1].fill_(target_age/100)
        assert float(maps[0, 1, 0, 0]) == float(torch.tensor(target_age/100, dtype=torch.float32))
        torch.cuda.synchronize(); t = time.monotonic()
        y = (model(torch.cat((x, maps), 1))+x+offset)*denom
        torch.cuda.synchronize(); seconds = time.monotonic()-t
        if y.shape != (1, 3, 512, 512) or not torch.isfinite(y).all(): raise ValueError('Bad native output')
        stats = dict(minimum=float(y.min()), maximum=float(y.max()), clipped_fraction=float(((y<0)|(y>255)).float().mean()))
        rgbout = y[0].permute(1, 2, 0).clamp(0, 255).round().byte().cpu().numpy()
        return rgbout, seconds, stats
    for variant in VARIANTS:
        configure(variant)
        rgb = cv2.resize(np.array(Image.open(records[0]['reference_path']).convert('RGB')), (512, 512), interpolation=cv2.INTER_LINEAR)
        _, secs, _ = infer(rgb, records[0]['source_age'], 40, variant)
        warmups.append(dict(variant=variant, seconds=secs))
        for record in records:
            name = record['name']; folder = outdir/name; folder.mkdir(exist_ok=True)
            rgb = cv2.resize(np.array(Image.open(record['reference_path']).convert('RGB')), (512, 512), interpolation=cv2.INTER_LINEAR)
            if not (folder/'reference.png').exists(): Image.fromarray(rgb).save(folder/'reference.png')
            for condition, target in [('same', record['source_age'])]+[(str(t), t) for t in TARGETS]:
                tick = time.monotonic(); result, secs, stats = infer(rgb, record['source_age'], target, variant)
                path = folder/(variant+'_'+condition+'.png'); Image.fromarray(result).save(path)
                color, metadata = preserve_source_chroma(rgb, result)
                metadata['output_kind'] = 'colour_corrected_native512'
                colorpath = path.with_name(path.stem+'_color.png'); Image.fromarray(color).save(colorpath)
                outputs.append(dict(name=name, variant=variant, condition=condition, source_age=record['source_age'],
                    target=target, native=str(path.relative_to(outdir)), preserved=str(colorpath.relative_to(outdir)),
                    sha256=sha256(path), inference_seconds=secs, request_seconds=time.monotonic()-tick,
                    clipping=stats, source_mae=float(np.abs(result.astype(float)-rgb).mean()), color=metadata))
                if record is records[0] and condition == '40':
                    again, _, _ = infer(rgb, record['source_age'], target, variant)
                    equal = bool(np.array_equal(again, result)); repeats.append(dict(variant=variant, equal=equal))
                    if not equal: raise ValueError('Non-deterministic repeat')
            write_json(run/'report.partial.json', dict(records=records, outputs=outputs))
            print('GENERATED', variant, name, flush=True)
    after = fingerprint()
    write_json(run/'frozen-verification.json', dict(before=before, after=after, equal=before == after, repeats=repeats))
    if before != after: raise ValueError('Model state mutated')
    if len(outputs) != exp['expected_outputs']: raise ValueError('Incomplete experiment')
    write_json(run/'evaluation/report.json', dict(records=records, outputs=outputs, warmups=warmups, model_load_seconds=load_seconds,
        total_seconds=time.monotonic()-started, peak_memory_bytes=torch.cuda.max_memory_allocated(),
        no_training=True, native_size=512))
    (run/'DONE').write_text('ok\n'); print('DONE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=['prepare', 'submit', 'worker'])
    p.add_argument('run', nargs='?', type=Path); a = p.parse_args()
    if a.action == 'prepare': prepare()
    elif a.run is None: p.error('run directory is required')
    else: globals()[a.action](a.run.resolve())
