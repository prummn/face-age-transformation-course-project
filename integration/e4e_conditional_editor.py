"""Bounded source/target-dependent directions on the frozen e4e latent space."""
import torch
from torch import nn

from e4e_age_controller import MonotoneAgeController


class ContinuousAgeHead(nn.Sequential):
    def __init__(self, features=768):
        super().__init__(nn.LayerNorm(features), nn.Linear(features,192), nn.GELU(),
                         nn.Dropout(.25), nn.Linear(192,91))


class ConditionalAgeEditor(nn.Module):
    def __init__(self, learn_direction=False):
        super().__init__()
        self.control=MonotoneAgeController(3)
        self.learn_direction=learn_direction
        if learn_direction:
            self.condition=nn.Sequential(nn.Linear(515,128),nn.LeakyReLU(.2),nn.Linear(128,12))
            nn.init.zeros_(self.condition[-1].weight);nn.init.zeros_(self.condition[-1].bias)
            self.basis=nn.Parameter(torch.randn(3,4,512)*.02)

    def forward(self,w,source_age,original_age,targets,age_direction,glasses):
        layers,info=self.control(w,source_age,original_age,targets)
        strength=layers.mean(1);t=(strength/7.5).clamp(0,1);gate=t*t*(3-2*t)
        latent=w+layers[:,:,None]/2*age_direction-12*gate[:,None,None]*glasses
        residual=torch.zeros_like(latent)
        if self.learn_direction:
            targets=torch.as_tensor(targets,device=w.device,dtype=w.dtype).flatten()
            source=w.new_tensor(float(source_age));original=w.new_tensor(float(original_age))
            context=torch.cat([w.mean(1),torch.stack([source/75,original/75])[None]],1)
            target_features=torch.cat([context.expand(len(targets),-1),targets[:,None]/80],1)
            anchor_features=torch.cat([context,source.reshape(1,1)/80],1)
            coefficients=(self.condition(target_features).tanh()-self.condition(anchor_features).tanh()).reshape(-1,3,4)
            coefficients=coefficients/coefficients.norm(dim=-1,keepdim=True).clamp(min=1)
            basis=self.basis/(self.basis.norm(dim=-1,keepdim=True)+1e-8)
            group=torch.einsum('bgk,gkc->bgc',coefficients,basis)
            group=group/group.norm(dim=-1,keepdim=True).clamp(min=1)
            residual=torch.cat([group[:,0:1].expand(-1,4,-1),group[:,1:2].expand(-1,4,-1),group[:,2:3].expand(-1,10,-1)],1)
            # The additive departure cannot exceed .75 direction units/layer,
            # scaled down for nearby ages. Project out existing age/glasses
            # directions so this is not an extra unconstrained strength knob.
            unit_age=age_direction/age_direction.flatten().norm()
            unit_glasses=glasses/glasses.flatten().norm()
            residual=residual-(residual*unit_age).sum((1,2),keepdim=True)*unit_age
            residual=residual-(residual*unit_glasses).sum((1,2),keepdim=True)*unit_glasses
            residual=residual/residual.norm(dim=2,keepdim=True).clamp(min=1)
            bound=(targets-source).abs().div(20).clamp(0,1)[:,None,None]*age_direction.norm(dim=2,keepdim=True)*.75
            residual=residual*bound
            latent=latent+residual
            info['direction_coefficients']=coefficients
        info['residual']=residual
        return latent,info
