"""Official HRFAE local academic evaluation. Do not redistribute upstream assets."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from native_age_pilot import ROOT, PARENT, sha256, write_json, validate, submit


def prepare(coverage=False):
    upstream = ROOT/'deployment/HRFAE'
    specpath = ROOT/'integration/models/hrfae-official.json'
    spec = json.loads(specpath.read_text())
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=upstream, text=True).strip() != spec['revision']:
        raise ValueError('Wrong HRFAE revision')
    changes = subprocess.check_output(['git', 'status', '--porcelain'], cwd=upstream, text=True).splitlines()
    if any(not (line.startswith('?? ') and line.endswith('__pycache__/')) for line in changes):
        raise ValueError('Keep HRFAE checkout clean')
    run = ROOT/'deployment/training-runs'/(('native-age-hrfae-coverage-' if coverage else 'native-age-hrfae-')+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    (run/'source').mkdir(parents=True, exist_ok=False)
    for name in ['hrfae_age_pilot.py', 'native_age_pilot.py', 'run_hrfae_age.sh']:
        shutil.copy2(Path(__file__).with_name(name), run/'source'/name)
    shutil.copy2(ROOT/'integration/source_color.py', run/'source/source_color.py')
    shutil.copy2(specpath, run/'model-spec.json')
    records = json.loads((PARENT/'selection.json').read_text()); write_json(run/'selection.json', records)
    weight = ROOT/'deployment/gan-models/hrfae/checkpoint'
    if sha256(weight) != spec['sha256'] or weight.stat().st_size != spec['bytes']: raise ValueError('Checkpoint changed')
    frozen = {str(p): sha256(p) for p in (run/'source').iterdir() if p.is_file()}
    for p in [run/'selection.json', run/'model-spec.json', weight, upstream/'nets.py', upstream/'functions.py', upstream/'trainer.py', upstream/'LICENSE.txt']:
        frozen[str(p)] = sha256(p)
    for row in records:
        if sha256(row['reference_path']) != row['reference_sha256']: raise ValueError('Source changed')
        frozen[row['reference_path']] = row['reference_sha256']
    targets = [30,50,65,69] if coverage else [20,40,60,70,75]
    write_json(run/'experiment.json', dict(profile='native_numeric_age_hrfae', variants=['hrfae_eval'],
        primary_variant='hrfae_eval', variant_labels={'hrfae_eval':'HRFAE 官方权重 · 冻结推理 · 原始输出'}, targets=targets,
        output_size=1024, input_size=1024, cases=len(records), expected_outputs=len(records)*(len(targets)+1),
        documented_target_range=[20,70], actual_code_target_range=[20,69], coverage_diagnostic=coverage,
        gpu=1, training=False, frozen_inputs=frozen, worker_launcher='run_hrfae_age.sh',
        title='HRFAE 原生1024数值目标年龄实测', public_path='/age-hrfae-covered-review/' if coverage else '/age-hrfae-target-review/',
        model_description='模型：HRFAE 官方学术评估权重，原生 <b>1024×1024</b>，目标整数年龄进入 101 维 one-hot 调制网络；训练范围 20–70 岁，<b>75 岁是范围外压力检查</b>',
        control_description='同龄参考使用既有 FairFace 伪标签；超出20–70的同龄参考也不视为受训范围。默认展示未经直方图匹配的模型输出，可单独查看原照保色。',
        attribution='<b>HRFAE is an InterDigital product</b> · <a href="https://github.com/InterDigitalInc/HRFAE">官方代码与受限学术评估许可</a> · 本页仅为受控结果展示，不提供该模型在线推理或软件／权重下载。',
        protocol=['Same six previously seen development1024 portraits; no unseen holdout use.',
                  'Official RGB means, strict Encoder/Decoder/Mod_Net loads, target one-hot at every requested age.',
                  'Call original forward modules directly, omit unused VGG/discriminator/optimizers.',
                  'Use eval to freeze spectral-normalization buffers; verify complete state fingerprint.',
                  'Save raw native1024, optional source-chroma output and separate official histogram output.',
                  '75 is extrapolation outside documented20–70. Never clamp or report it as supported.',
                  'No training, restoration, superresolution, source compositing or estimator-based selection.',
                  'Upstream source/weights remain ignored and are not redistributed; local academic evaluation only.']))
    print(run, flush=True)


def worker(run):
    started = time.monotonic(); exp = validate(run)
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from source_color import preserve_source_chroma
    sys.path.insert(0, str(ROOT/'deployment/HRFAE'))
    from nets import Encoder, Decoder, Mod_Net
    from functions import hist_transform
    if os.environ.get('FACE_AGE_EXPERIMENT_ALLOCATION') != '1' or torch.cuda.device_count() != 1:
        raise ValueError('Expected exactly one dedicated GPU')
    torch.set_num_threads(4); cv2.setNumThreads(2); torch.manual_seed(20261129)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    write_json(run/'device.json', dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), device_count=1, memory_bytes=torch.cuda.get_device_properties(0).total_memory))
    tick = time.monotonic()
    model = torch.nn.ModuleDict({'enc':Encoder(), 'dec':Decoder(), 'age':Mod_Net()})
    ckpt = torch.load(ROOT/'deployment/gan-models/hrfae/checkpoint', map_location='cpu', weights_only=True)
    keys = list(ckpt)
    for key, field in [('enc', 'enc_state_dict'), ('dec', 'dec_state_dict'), ('age', 'mlp_style_state_dict')]:
        model[key].load_state_dict(ckpt[field], strict=True)
    del ckpt; model.cuda().eval().requires_grad_(False); torch.cuda.synchronize()
    load_seconds = time.monotonic()-tick
    write_json(run/'checkpoint-info.json', dict(strict=True, keys=keys, parameters=sum(p.numel() for p in model.parameters())))
    columns=model['age'].fc_mix.weight.detach().cpu().numpy()
    chosen=[19,20,30,40,50,60,65,69,70,75,90]
    write_json(run/'age-conditioning.json',dict(columns={str(a):dict(l2=float(np.linalg.norm(columns[:,a])),minimum=float(columns[:,a].min()),maximum=float(columns[:,a].max())) for a in chosen},
        untrained_pair_distance=float(np.linalg.norm(columns[:,70]-columns[:,75])),
        trained_to_untrained_distance=float(np.linalg.norm(columns[:,69]-columns[:,70]))))
    def fingerprint():
        h = hashlib.sha256()
        for k, v in model.state_dict().items():
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before = fingerprint(); mean = torch.tensor([.48501961,.45795686,.40760392], device='cuda')[None,:,None,None]
    records = json.loads((run/'selection.json').read_text()); outdir = run/'evaluation'; outdir.mkdir()
    outputs = []; warmups = []; repeats = []
    def pixels(y):
        if y.shape != (1,3,1024,1024) or not torch.isfinite(y).all(): raise ValueError('Invalid native output')
        return ((y+mean).clamp(0,1)*255).round()[0].permute(1,2,0).byte().cpu().numpy()
    @torch.inference_mode()
    def infer(x, target):
        t = torch.tensor([target], device='cuda', dtype=torch.long)
        torch.cuda.synchronize(); tick = time.monotonic()
        content, s1, s2 = model['enc'](x); style = model['age'](t)
        y = model['dec'](content, style, s1, s2)
        torch.cuda.synchronize(); secs = time.monotonic()-tick
        if not torch.isfinite(y).all(): raise ValueError('Non-finite output')
        rgb = (y+mean)*255
        stats = dict(minimum=float(rgb.min()), maximum=float(rgb.max()), clipped_fraction=float(((rgb<0)|(rgb>255)).float().mean()))
        hist = hist_transform(y[0].clone(), x[0]).unsqueeze(0)
        return pixels(y), pixels(hist), secs, stats
    for record in records:
        name = record['name']; folder = outdir/name; folder.mkdir()
        rgb = np.array(Image.open(record['reference_path']).convert('RGB'))
        if rgb.shape != (1024,1024,3): raise ValueError('Expected native1024 reference')
        Image.fromarray(rgb).save(folder/'reference.png')
        x = torch.from_numpy(rgb.copy()).permute(2,0,1)[None].cuda().float()/255-mean
        if record is records[0]:
            _, _, secs, _ = infer(x, 40); warmups.append(dict(variant='hrfae_eval', seconds=secs))
        for condition, target in [('same', record['source_age'])]+[(str(t),t) for t in exp['targets']]:
            tick = time.monotonic(); result, hist, secs, stats = infer(x, target)
            path = folder/('hrfae_eval_'+condition+'.png'); Image.fromarray(result).save(path)
            color, meta = preserve_source_chroma(rgb, result); colorpath = path.with_name(path.stem+'_color.png'); Image.fromarray(color).save(colorpath)
            histpath = path.with_name(path.stem+'_histogram.png'); Image.fromarray(hist).save(histpath)
            outputs.append(dict(name=name, variant='hrfae_eval', condition=condition, source_age=record['source_age'], target=target,
                extrapolation=not 20 <= target <= 69, native=str(path.relative_to(outdir)), preserved=str(colorpath.relative_to(outdir)),
                official_histogram=str(histpath.relative_to(outdir)), sha256=sha256(path), inference_seconds=secs,
                request_seconds=time.monotonic()-tick, clipping=stats, source_mae=float(np.abs(result.astype(float)-rgb).mean()), color=meta))
            if record is records[0] and condition == '40':
                again, _, _, _ = infer(x, target); equal = bool(np.array_equal(again,result)); repeats.append(dict(variant='hrfae_eval', equal=equal))
                if not equal: raise ValueError('Repeat changed')
        write_json(run/'report.partial.json', dict(records=records,outputs=outputs)); print('GENERATED',name,flush=True)
    after = fingerprint(); write_json(run/'frozen-verification.json',dict(before=before,after=after,equal=before==after,repeats=repeats))
    if before != after or len(outputs) != exp['expected_outputs']: raise ValueError('Frozen state or count changed')
    write_json(outdir/'report.json',dict(records=records,outputs=outputs,warmups=warmups,model_load_seconds=load_seconds,
        total_seconds=time.monotonic()-started,peak_memory_bytes=torch.cuda.max_memory_allocated(),no_training=True,native_size=1024))
    (run/'DONE').write_text('ok\n'); print('DONE',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit','worker']);p.add_argument('run',nargs='?',type=Path);p.add_argument('--coverage',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare(a.coverage)
    elif a.run is None:p.error('run is required')
    else:globals()[a.action](a.run.resolve())
