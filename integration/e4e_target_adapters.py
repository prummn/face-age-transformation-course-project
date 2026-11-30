"""Bounded target-age research adapters; no source pixels or output retrieval."""
import torch
from torch import nn


def context(w, source, original, targets):
    targets = torch.as_tensor(targets, device=w.device, dtype=w.dtype).flatten()
    n = len(targets)
    return torch.cat([w.mean(1).expand(n, -1),
                      w.new_tensor([source/75, original/75])[None].expand(n, -1),
                      targets[:, None]/75, (targets-source)[:, None]/75], 1)


def expand_groups(group):
    return torch.cat([group[:, 0:1].expand(-1, 4, -1),
                      group[:, 1:2].expand(-1, 4, -1),
                      group[:, 2:3].expand(-1, 10, -1)], 1)


class LowRankTargetAdapter(nn.Module):
    """Three rank-8 groups over all18 layers, on an existing frozen editor.

    Unlike earlier front8-only branches this can also alter fine layers, with
    half the age-vector norm as a bound. It is still a limited pilot and does
    not assume that a larger rank fixes generated-domain age supervision.
    """
    def __init__(self, rank=8):
        super().__init__()
        self.rank = rank
        self.condition = nn.Sequential(nn.Linear(516, 128), nn.LeakyReLU(.2), nn.Linear(128, 3*rank))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)
        self.basis = nn.Parameter(torch.randn(3, rank, 512)*.02)

    def forward(self, w, source, original, targets, age_direction, glasses):
        targets = torch.as_tensor(targets, device=w.device, dtype=w.dtype).flatten()
        requested = self.condition(context(w, source, original, targets)).tanh()
        anchor = self.condition(context(w, source, original, [source])).tanh()
        coef = (requested-anchor).reshape(-1, 3, self.rank)
        coef = coef/coef.norm(dim=2, keepdim=True).clamp(min=1)
        basis = self.basis/self.basis.norm(dim=2, keepdim=True).clamp(min=1e-8)
        residual = expand_groups(torch.einsum('bgr,grc->bgc', coef, basis))
        age_unit = age_direction/age_direction.norm().clamp(min=1e-8)
        glass = glasses-(glasses*age_unit).sum()*age_unit
        glass_unit = glass/glass.norm().clamp(min=1e-8)
        residual = residual-(residual*age_unit).sum((1, 2), keepdim=True)*age_unit
        residual = residual-(residual*glass_unit).sum((1, 2), keepdim=True)*glass_unit
        cap = (targets-source).abs().div(30).clamp(0, 1)[:, None, None]*age_direction.norm(dim=2, keepdim=True)*.5
        # One uniform scale per output preserves both projection constraints.
        scale = (cap/residual.norm(dim=2, keepdim=True).clamp(min=1e-8)).amin(1, keepdim=True).clamp(max=1)
        return residual*scale, dict(coefficients=coef, cap=cap)


class SAMDeltaGate(nn.Module):
    """Convex per-group blend of existing e4e edit and true SAM age delta.

    The anchor is always the same e4e reconstruction. Both endpoints have
    explicit target-age input; the gate does not stack two complete age edits.
    """
    def __init__(self):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(516, 128), nn.LeakyReLU(.2), nn.Linear(128, 3))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.constant_(self.condition[-1].bias, -1.7346010553881064)

    def forward(self, w, source, original, targets, base_latent, sam_delta):
        gate = self.condition(context(w, source, original, targets)).sigmoid()
        layers = expand_groups(gate[:, :, None])
        latent = base_latent+layers*(sam_delta-(base_latent-w))
        return latent, dict(gate=gate, residual=latent-base_latent)
