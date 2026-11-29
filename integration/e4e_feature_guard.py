"""Retain source GAN eye/mouth features before the 128px synthesis stage.

The retained tensor comes from the same frozen generator's reconstruction,
not from original image pixels or a face-restoration model. This may attenuate
valid aging and needs matched-control age/identity/attribute evaluation.
"""
import torch
from torch.nn import functional as F


def region_mask(device, dtype, include_mouth=False):
    coordinates = (torch.arange(64, device=device, dtype=dtype)+.5)*4
    y, x = torch.meshgrid(coordinates, coordinates, indexing='ij')

    def smooth(value):
        value = value.clamp(0, 1)
        return value.square()*(3-2*value)

    def box(y0, y1, x0, x1):
        return smooth((y-y0)/8)*smooth((y1-y)/8)*smooth((x-x0)/8)*smooth((x1-x)/8)

    mask = box(72, 137, 38, 218)
    if include_mouth:
        mask = torch.maximum(mask, box(147, 224, 65, 191))
    return mask[None, None]


def decode_guarded(decoder, styles_and_rgb, source_feature, include_mouth=False, enabled=True, highpass=False):
    if source_feature.shape != (1, 512, 64, 64) or not torch.isfinite(source_feature).all():
        raise ValueError('Expected a finite source GAN feature at64px')
    mask = region_mask(source_feature.device, source_feature.dtype, include_mouth)
    if not enabled:
        mask = torch.zeros_like(mask)
    features = [None]*17
    if highpass:
        _, edited = decoder(styles_and_rgb, is_stylespace=True, input_is_latent=True,
                            randomize_noise=False, return_features=True, early_stop=64)
        delta = source_feature-edited[9]
        low = F.avg_pool2d(delta, kernel_size=7, stride=1, padding=3, count_include_pad=False)
        features[9] = edited[9]+delta-low
    else:
        features[9] = source_feature
    # Upstream inserts feature9 into the64px activation immediately before
    # upsampling to128. The rest of the generator and edited ToRGB stay active.
    return decoder(styles_and_rgb, is_stylespace=True, input_is_latent=True,
                   randomize_noise=False, new_features=features, feature_scale=mask)[0]
