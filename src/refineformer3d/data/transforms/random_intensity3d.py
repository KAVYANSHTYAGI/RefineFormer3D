"""Random per-modality contrast / brightness change."""
import random

import torch


class RandomIntensity3D:
    """With probability ``p`` map brain voxels ``x -> x * (1 + a) + b`` per modality.

    ``a`` is uniform in ``[-scale, scale]`` and ``b`` in ``[-shift, shift]`` (z-score units). Background voxels
    (exactly zero) are left untouched.
    """

    def __init__(self, p: float = 0.3, scale: float = 0.1, shift: float = 0.1):
        self.p, self.scale, self.shift = p, scale, shift

    def __call__(self, image: torch.Tensor, label: torch.Tensor):
        if random.random() >= self.p:
            return image, label
        image = image.clone()
        for c in range(image.shape[0]):
            mask = image[c] != 0
            a = random.uniform(-self.scale, self.scale)
            b = random.uniform(-self.shift, self.shift)
            image[c][mask] = image[c][mask] * (1.0 + a) + b
        return image, label
