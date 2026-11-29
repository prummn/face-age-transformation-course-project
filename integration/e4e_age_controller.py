"""Small numerical-age controller for the frozen e4e/StyleGAN2 research path.

This learns age-conditioned coefficients of an existing age direction, never a
free W+ residual or new pixels. Increasing requested age makes every layer's
coefficient nondecreasing; perceived age still requires independent validation.
"""
import torch
from torch import nn


class MonotoneAgeController(nn.Module):
    def __init__(self, groups=3):
        super().__init__()
        if groups not in (1, 3): raise ValueError('Use scalar or three layer groups')
        self.groups = groups
        self.register_buffer('knots', torch.arange(0., 101., 10.))
        self.body = nn.Sequential(nn.Linear(514, 128), nn.LeakyReLU(.2), nn.Linear(128, 64), nn.LeakyReLU(.2))
        self.out = nn.Linear(64, groups*10)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, w, source_age, original_age, targets):
        if w.shape[0]!=1: raise ValueError('One source, several independent targets')
        source = w.new_tensor(float(source_age)); original = w.new_tensor(float(original_age))
        features = torch.cat([w.mean(1), torch.stack([source/75, original/75])[None]], 1)
        raw = self.out(self.body(features)).reshape(self.groups, 10)
        # Fixed bounds on positive slopes; zero initialization is 0.1 strength/year.
        slopes = .1*torch.exp(1.5*torch.tanh(raw))
        targets = torch.as_tensor(targets, device=w.device, dtype=w.dtype).flatten()
        basis = (targets[:, None]-self.knots[:-1]).clamp(0, 10)
        anchor = (source-self.knots[:-1]).clamp(0, 10)
        coefficients = ((basis-anchor)@slopes.T).clamp(-10, 10)
        if self.groups==1: layers=coefficients.expand(-1, 18)
        else: layers=torch.cat([coefficients[:, 0:1].expand(-1, 4), coefficients[:, 1:2].expand(-1, 4), coefficients[:, 2:3].expand(-1, 10)], 1)
        return layers, dict(coefficients=coefficients, slopes=slopes)


def edit_e4e_latent(w, layer_strengths, age_direction, eyeglasses_boundary):
    """Retain the accepted smooth -12 schedule, using mean layer strength."""
    strength=layer_strengths.mean(1)
    t=(strength/7.5).clamp(0, 1); gate=t*t*(3-2*t)
    return w+layer_strengths[:, :, None]/2*age_direction-12*gate[:, None, None]*eyeglasses_boundary
