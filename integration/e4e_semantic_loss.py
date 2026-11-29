"""Frozen language/image age-stage supervision for an e4e diagnostic.

This supplements numeric supervision; CLIP scores are not age estimates and
the module never selects an output or changes source pixels.
"""
import sys

import torch
from torch import nn
from torch.nn import functional as F


class SemanticAgeLoss(nn.Module):
    AGES = [5, 10, 20, 30, 40, 50, 60, 75, 85]
    STAGES = [
        'a five year old child', 'a ten year old child',
        'a young adult in their twenties', 'an adult in their thirties',
        'a middle-aged adult in their forties', 'an adult in their fifties',
        'an older adult in their sixties', 'an elderly adult in their seventies',
        'an elderly adult in their eighties',
    ]

    def __init__(self, upstream, checkpoint, device):
        super().__init__()
        sys.path.insert(0, str(upstream))
        import clip
        self.model, _ = clip.load(str(checkpoint), device=device, jit=False)
        self.model.float().eval().requires_grad_(False)
        templates = [
            'a close-up portrait photo of a {} year old person.',
            'a face photograph of a person aged {}.',
        ]
        prompts = [[t.format(age) for t in templates]+['a portrait photo of '+stage+'.']
                   for age, stage in zip(self.AGES, self.STAGES)]
        with torch.no_grad():
            texts = self.model.encode_text(clip.tokenize([p for group in prompts for p in group]).to(device))
            texts = F.normalize(texts, dim=1).reshape(len(self.AGES), 3, -1)
            self.register_buffer('text', F.normalize(texts.mean(1), dim=1))
        self.register_buffer('mean', torch.tensor([.48145466,.4578275,.40821073],device=device)[None,:,None,None])
        self.register_buffer('std', torch.tensor([.26862954,.26130258,.27577711],device=device)[None,:,None,None])
        self.prompts = prompts

    def forward(self, image, targets):
        rgb = F.interpolate((image+1)/2, (224,224), mode='bicubic', align_corners=False, antialias=True).clamp(0,1)
        embedding = F.normalize(self.model.encode_image((rgb-self.mean)/self.std), dim=1)
        logits = (embedding@self.text.T)/.05
        # All four registered targets are exact members, with no output search.
        indices = [self.AGES.index(int(t)) for t in targets.detach().cpu().tolist()]
        goal = torch.tensor(indices, device=logits.device)
        loss = F.cross_entropy(logits, goal)
        return loss, logits.softmax(1)
