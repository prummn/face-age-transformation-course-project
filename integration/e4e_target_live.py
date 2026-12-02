"""Serve the comparison page's frozen e4e low-rank target-age recipe.

Numeric age conditions the trained editor directly. This preview does not
claim that the resulting face accurately reaches the requested age.
"""
import hashlib
import json
import os
from pathlib import Path
import time

from e4e_live import E4ELiveMixin, LOG, ROOT

RESEARCH = ROOT / 'deployment/training-runs/e4e-p0-adapter-20261130-014754'
CHANNELS = [(1,97), (1,175), (2,120), (2,288), (6,421), (8,237)]


def verify_target_assets():
    portable = ROOT / 'integration/models/e4e-delivery-20261202.json'
    if portable.is_file():
        specs = {ROOT / name: digest for name, digest in
                 json.loads(portable.read_text())['target_checks'].items()}
    else:
        specs = legacy_target_specs()
    checks = {}
    for path, wanted in specs.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != wanted:
            raise ValueError('Target-age asset changed: ' + str(path))
        checks[str(path.relative_to(ROOT))] = actual
    return checks


def legacy_target_specs():
    expected = json.loads((RESEARCH/'experiment.json').read_text())['frozen_inputs']
    evidence = json.loads((ROOT/'integration/quality/evidence/e4e-p0-age-control-20261130.json').read_text())
    specs = {RESEARCH/'front_layer16.pt': expected[str(RESEARCH/'front_layer16.pt')],
             RESEARCH/'lowrank_adapter.pt': evidence['runs']['adapter']['checkpoint']['sha256']}
    for name in ['e4e_age_controller.py','e4e_conditional_editor.py','e4e_front_editor.py','e4e_target_adapters.py']:
        specs[ROOT/'integration'/name] = expected[str(RESEARCH/'source'/name)]
    return specs


class E4ETargetLiveMixin(E4ELiveMixin):
    def initialize(self):
        super().initialize()
        if not self.ready:
            return
        self.ready = False
        try:
            verify_target_assets()
            from e4e_front_editor import FrontStructureEditor
            from e4e_target_adapters import LowRankTargetAdapter
            from stylespace import get_stylespace_from_w
            self.styles_from_w = get_stylespace_from_w
            self.age_editor = FrontStructureEditor(8,16).to(self.dev).eval().requires_grad_(False)
            self.age_adapter = LowRankTargetAdapter().to(self.dev).eval().requires_grad_(False)
            for model, name in [(self.age_editor,'front_layer16.pt'),(self.age_adapter,'lowrank_adapter.pt')]:
                model.load_state_dict(self.torch.load(RESEARCH/name,map_location='cpu',weights_only=True)['state_dict'],strict=True)
            # Check the exact old recipe on a known reference before serving
            # arbitrary uploaded photos, including source styles and anchors.
            import numpy as np
            from PIL import Image
            reference = RESEARCH/'evaluation/ffhq_64376'
            rgb = np.array(Image.open(reference/'reference.png').convert('RGB'))
            checks = []
            with self.torch.inference_mode():
                state = self.target_inversion(rgb)
                for target in [40,75]:
                    actual = self.target_pixels(state,target)
                    expected = np.array(Image.open(reference/f'lowrank_adapter_{target}.png').convert('RGB'))
                    difference = np.abs(actual.astype(float)-expected.astype(float))
                    check = dict(target_age=target,maximum=float(difference.max()),mean=float(difference.mean()))
                    checks.append(check)
                    if difference.max()>8 or difference.mean()>.1:
                        raise RuntimeError('Target-age serving differs from the published comparison: '+str(check))
            run = os.environ.get('FACE_AGE_RUN_DIR')
            if run:
                Path(run,'target-age-parity.json').write_text(json.dumps(dict(checks=checks,route='lowrank_adapter',target_enters_editor=True),indent=2)+'\n')
            self.ready = True
            LOG.info('e4e low-rank target-age preview ready; targets directly condition the editor')
        except Exception:
            self.error = '目标年龄模型启动失败，请检查本次部署日志。'
            LOG.exception('Target-age preview initialization failed')

    def reference_age(self, image):
        import torch.nn.functional as F
        image = F.interpolate(image,(256,256),mode='area')
        mean = image.new_tensor([.485,.456,.406])[None,:,None,None]
        std = image.new_tensor([.229,.224,.225])[None,:,None,None]
        features = self.attr.b((F.interpolate((image+1)/2,(224,224),mode='bilinear',align_corners=False)-mean)/std)
        centers = image.new_tensor([1,6,15,25,35,45,55,65,75.])
        return float(self.attr.age(features).softmax(1) @ centers)

    def target_inversion(self, rgb):
        image = self.tensor(rgb)
        w = self.invert_reference(rgb)
        reconstruction = self.model.decoder([w],input_is_latent=True,randomize_noise=False)[0]
        return dict(w=w,source=self.reference_age(reconstruction),original=self.reference_age(image),
                    styles=self.styles_from_w(w,self.model.decoder)[0])

    def target_pixels(self, state, target):
        code, _ = self.age_editor(state['w'],state['source'],state['original'],[target],self.direction,self.glasses)
        residual, _ = self.age_adapter(state['w'],state['source'],state['original'],[target],self.direction,self.glasses)
        styles, rgb = self.styles_from_w(code+residual,self.model.decoder)
        for layer,channel in CHANNELS:
            styles[layer] = styles[layer].clone()
            styles[layer][:,channel] = state['styles'][layer][:,channel]
        output = self.model.decoder((styles,rgb),is_stylespace=True,input_is_latent=True,randomize_noise=False)[0]
        if tuple(output.shape)!=(1,3,1024,1024) or not self.torch.isfinite(output).all():
            raise RuntimeError('Invalid target-age native output')
        return ((output[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()

    def transform(self, item, age, enhanced, assert_active):
        self.ensure_ready()
        with self.lock, self.torch.inference_mode():
            assert_active()
            self.set_device()
            started = time.monotonic()
            if item.quality_state is None:
                item.quality_state = self.target_inversion(item.reference_rgb if item.reference_rgb is not None else item.aligned)
            native = self.target_pixels(item.quality_state,age)
            self.synchronize()
            assert_active()
            return native,native,time.monotonic()-started,'native',None
