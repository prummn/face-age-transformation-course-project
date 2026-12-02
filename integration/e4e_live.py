"""Explicit live adapter for the accepted frozen e4e strength recipe.

Reuse the API's selected-face alignment and memory-only cancellation lifecycle.
No target-age mapping, SFE feature injection, training or image restoration.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

LOG = logging.getLogger("face_age_api")
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "deployment/training-runs/e4e-glasses-20261128-074728/upstream"
WEIGHTS = ROOT / "deployment/gan-models/stylefeatureeditor"


def verify_assets():
    """Check reused weights and adapted runtime before allocating a GPU."""
    checks = {}
    def check(path, expected):
        path = Path(path)
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8*1024*1024), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError("Changed e4e asset: " + str(path))
        checks[str(path.relative_to(ROOT))] = expected
    portable = ROOT / 'integration/models/e4e-delivery-20261202.json'
    if portable.is_file():
        for relative, expected in json.loads(portable.read_text())['runtime_checks'].items():
            check(ROOT / relative, expected)
        return checks
    for name in ["e4e_ffhq_encode.pt", "sfe_editor_light.pt", "stylegan2-ffhq-config-f.pt"]:
        spec = json.loads((ROOT/"integration/models"/("sfe-"+name+".json")).read_text())
        check(WEIGHTS/name, spec["sha256"])
    frozen = json.loads((RUNTIME.parent/"experiment.json").read_text())["frozen_inputs"]
    for path, expected in frozen.items():
        if Path(path).is_relative_to(RUNTIME):
            check(path, expected)
    for spec in json.loads((ROOT/"deployment/assets-ready.json").read_text())["weights"]:
        if Path(spec["path"]).name in ["convnext_t_fairface.pt", "face_detection_yunet_2023mar.onnx"]:
            check(ROOT/"deployment/model-files"/spec["path"], spec["sha256"])
    return checks


class E4ELiveMixin:
    def initialize(self):
        try:
            started = time.monotonic()
            import cv2
            import numpy as np
            import torch
            import torch.nn.functional as F
            if self.dev != "cuda:0" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Live e4e expects one dedicated CUDA device")
            self.cv2, self.torch, self.accelerator = cv2, torch, torch.cuda
            self.device_label = torch.cuda.get_device_name(0)
            self.set_device()
            torch.manual_seed(20261127)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            sys.path.insert(0, str(RUNTIME))
            from inference_only import InferenceOnly
            self.model = InferenceOnly(WEIGHTS/"sfe_editor_light.pt", WEIGHTS/"e4e_ffhq_encode.pt", WEIGHTS/"stylegan2-ffhq-config-f.pt", device=self.dev)
            age = torch.load(RUNTIME/"age.pt", map_location=self.dev, weights_only=False).reshape(1,1,512).expand(1,18,512).clone()
            self.glasses = torch.from_numpy(np.load(RUNTIME/"eyeglasses.npy", allow_pickle=False)).reshape(1,18,512).to(self.dev)
            direction = age - (age*self.glasses).sum()/self.glasses.square().sum()*self.glasses
            self.direction = direction * (age.norm()/direction.norm())
            base = Path(os.environ["FACE_AGE_BASE"])
            sys.path.insert(0, str(base/"src"))
            from faceattr import Net
            self.attr = Net().to(self.dev).eval().requires_grad_(False)
            self.attr.load_state_dict(torch.load(base/"models/faceattr/convnext_t_fairface.pt", map_location="cpu", weights_only=True))
            centers = torch.tensor([1,6,15,25,35,45,55,65,75.], device=self.dev)/100
            mean = torch.tensor([.485,.456,.406], device=self.dev)[None,:,None,None]
            std = torch.tensor([.229,.224,.225], device=self.dev)[None,:,None,None]
            def estimate(x):
                x = F.interpolate((x+1)/2, (224,224), mode="bilinear", align_corners=False)
                return self.attr((x-mean)/std)[2].softmax(1)@centers, None
            self.age_net = estimate
            self.yunet = str(base/"models/yunet/face_detection_yunet_2023mar.onnx")
            self.quality_refiner = None
            # Exact serving generator path against the already-published CPU
            # trajectory, with the previously declared CPU/CUDA tolerance.
            reference = ROOT/"deployment/training-runs/e4e-schedule-cpu-20261128-094856/evaluation/ffhq_64376"
            from PIL import Image
            rgb = np.array(Image.open(reference/"reference.png").convert("RGB"))
            checks = []
            with torch.inference_mode():
                w = self.invert_reference(rgb)
                for scale in [0, 7.5]:
                    out = self.decode_strength(w, scale)
                    expected = np.array(Image.open(reference/f"smooth_minus12_scale_{scale:g}.png").convert("RGB"))
                    diff = np.abs(out.astype(float)-expected.astype(float))
                    check = dict(scale=scale, maximum=float(diff.max()), mean=float(diff.mean()))
                    checks.append(check)
                    if diff.max()>8 or diff.mean()>.1:
                        raise RuntimeError("Live model differs from the verified e4e trajectory")
                estimate(self.tensor(rgb))
                self.synchronize()
            run = os.environ.get("FACE_AGE_RUN_DIR")
            if run:
                Path(run,"e4e-parity.json").write_text(json.dumps(dict(checks=checks, exact=False, note="CPU/CUDA tolerance; no upload/alignment parity claim"),indent=2)+"\n")
            self.ready = True
            LOG.info("e4e minus12 ready after %.1fs; native1024, strength only", time.monotonic()-started)
        except Exception:
            self.error = "e4e启动失败，请检查本次部署日志。"
            LOG.exception("e4e initialization failed")

    def invert_reference(self, rgb):
        import torch.nn.functional as F
        return self.model.e4e_encoder(F.interpolate(self.tensor(rgb),(256,256),mode="bilinear",align_corners=False))+self.model.latent_avg

    def decode_strength(self, w, scale):
        t = max(0., min(float(scale)/7.5, 1.))
        offset = -12*t*t*(3-2*t)
        y, _ = self.model.decoder([w+float(scale)/2*self.direction+offset*self.glasses], input_is_latent=True, randomize_noise=False)
        if tuple(y.shape)!=(1,3,1024,1024) or not self.torch.isfinite(y).all():
            raise RuntimeError("Invalid native e4e output")
        return ((y[0].clamp(-1,1)+1)*127.5).permute(1,2,0).byte().cpu().numpy()

    def transform(self, item, scale, enhanced, assert_active):
        self.ensure_ready()
        with self.lock, self.torch.inference_mode():
            assert_active()
            self.set_device()
            started = time.monotonic()
            if item.quality_state is None:
                rgb = item.reference_rgb if item.reference_rgb is not None else item.aligned
                item.quality_state = self.invert_reference(rgb)
            assert_active()
            native = self.decode_strength(item.quality_state, scale)
            self.synchronize()
            assert_active()
            return native, native, time.monotonic()-started, "native", None
