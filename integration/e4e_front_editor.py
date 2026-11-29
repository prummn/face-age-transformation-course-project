"""Bounded front-eight W+ correction on a frozen conditional e4e editor."""
import torch
from torch import nn

from e4e_conditional_editor import ConditionalAgeEditor


class FrontStructureEditor(nn.Module):
    def __init__(self, groups, rank):
        super().__init__()
        if (groups, rank) not in ((2, 4), (8, 16)):
            raise ValueError('Use the preregistered grouped4 or layer16 pilot')
        self.groups, self.rank = groups, rank
        self.base = ConditionalAgeEditor(True)
        self.base.eval().requires_grad_(False)
        self.condition = nn.Sequential(nn.Linear(515, 128), nn.LeakyReLU(.2), nn.Linear(128, groups*rank))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)
        self.basis = nn.Parameter(torch.randn(groups, rank, 512)*.02)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, w, source_age, original_age, targets, age_direction, glasses):
        latent, info = self.base(w, source_age, original_age, targets, age_direction, glasses)
        targets = torch.as_tensor(targets, device=w.device, dtype=w.dtype).flatten()
        source = w.new_tensor(float(source_age))
        original = w.new_tensor(float(original_age))
        context = torch.cat([w.mean(1), torch.stack([source/75, original/75])[None]], 1)
        requested = torch.cat([context.expand(len(targets), -1), targets[:, None]/80], 1)
        anchor = torch.cat([context, source.reshape(1, 1)/80], 1)
        coef = (self.condition(requested).tanh()-self.condition(anchor).tanh()).reshape(-1, self.groups, self.rank)
        coef = coef/coef.norm(dim=-1, keepdim=True).clamp(min=1)
        basis = self.basis/(self.basis.norm(dim=-1, keepdim=True)+1e-8)
        group = torch.einsum('bgk,gkc->bgc', coef, basis)
        group = group/group.norm(dim=-1, keepdim=True).clamp(min=1)
        front = group.repeat_interleave(8//self.groups, dim=1)
        # Project in the front-eight space. The second vector is explicitly
        # orthogonalized first; one uniform rescaling preserves both dot zeros.
        age = age_direction[:, :8]
        age_unit = age/age.flatten().norm().clamp(min=1e-8)
        glass = glasses[:, :8]
        glass = glass-(glass*age_unit).sum()*age_unit
        glass_unit = glass/glass.flatten().norm().clamp(min=1e-8)
        front = front-(front*age_unit).sum((1,2), keepdim=True)*age_unit
        front = front-(front*glass_unit).sum((1,2), keepdim=True)*glass_unit
        bound = (targets-source).abs().div(20).clamp(0,1)[:,None,None]*age.norm(dim=2,keepdim=True)*.75
        scale = (bound/front.norm(dim=2,keepdim=True).clamp(min=1e-8)).amin(dim=1,keepdim=True).clamp(max=1)
        front = front*scale
        residual = torch.cat([front, front.new_zeros(len(targets),10,512)], dim=1)
        info['base_residual'] = info['residual']
        info['residual'] = residual
        info['front_coefficients'] = coef
        return latent+residual, info
