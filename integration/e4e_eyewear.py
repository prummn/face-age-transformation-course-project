"""Source-aware eyeglass control without copying source age features."""
import torch
from torch import nn
from torch.nn import functional as F


class EyewearHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(768),nn.Linear(768,64),nn.LeakyReLU(.2),nn.Linear(64,1))

    def forward(self, features):
        return self.net(features).flatten()


def eye_features(attributes, image):
    small=F.interpolate(image,(256,256),mode='area')
    return attributes.features(small[:,:,68:148,28:228])


@torch.no_grad()
def correct_eyewear(latent, direction, source_logit, render, score):
    """Bounded scalar search along an existing eyeglass latent boundary.

    No age estimator or source label is consulted. Ambiguous source scores and
    unreachable endpoints keep the unchanged output. Bisection maintains a
    checked feasible endpoint; global monotonicity is not assumed/proven.
    """
    count=len(latent);zero=latent.new_zeros(count)
    baseline=render(latent);initial=score(baseline)
    source=float(source_logit)
    if not torch.isfinite(initial).all() or not torch.isfinite(latent.new_tensor(source)):
        raise ValueError('Non-finite eyewear source or generated score')
    if abs(source)<1:
        return zero,dict(source_logit=source,initial=initial.cpu().tolist(),final=initial.cpu().tolist(),
                         coefficients=zero.cpu().tolist(),status=['ambiguous_source']*count,trace=[])
    sign=1. if source>0 else -1.
    needs=initial*sign<1
    if not bool(needs.any()):
        return zero,dict(source_logit=source,initial=initial.cpu().tolist(),final=initial.cpu().tolist(),
                         coefficients=zero.cpu().tolist(),status=['already_matches']*count,trace=[])
    bound=zero+16*sign
    end=score(render(latent+bound[:,None,None]*direction))
    reachable=needs&(end*sign>=1)
    low=zero.clone();high=bound.clone();trace=[]
    for _ in range(6):
        middle=(low+high)/2
        value=score(render(latent+middle[:,None,None]*direction))
        feasible=value*sign>=1
        high=torch.where(feasible,middle,high)
        low=torch.where(feasible,low,middle)
        trace.append(dict(coefficients=middle.cpu().tolist(),logits=value.cpu().tolist()))
    chosen=torch.where(reachable,high,zero)
    final=score(render(latent+chosen[:,None,None]*direction))
    if not torch.isfinite(end).all() or not torch.isfinite(final).all():
        raise ValueError('Non-finite eyewear correction score')
    bad=reachable&(final*sign<1)
    chosen=torch.where(bad,zero,chosen)
    final=torch.where(bad,initial,final)
    status=['already_matches' if not bool(needs[i]) else 'unreachable' if not bool(reachable[i]) else
            'final_check_failed' if bool(bad[i]) else 'corrected' for i in range(count)]
    return chosen,dict(source_logit=source,initial=initial.cpu().tolist(),endpoint=end.cpu().tolist(),
        final=final.cpu().tolist(),coefficients=chosen.cpu().tolist(),status=status,trace=trace)
