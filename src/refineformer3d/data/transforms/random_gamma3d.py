"""Random gamma (contrast) augmentation."""
import random
from typing import Sequence

import torch


class RandomGamma3D:
    """With probability ``p`` apply a random gamma curve to every modality independently.

    Only brain voxels (non-zero) are modified, rescaled to ``[0, 1]`` for the power and mapped back,
    so the zero background of the preprocessed volumes stays exactly zero.
    """

    def __init__(self, p: float = 0.3, gamma_range: Sequence[float] = (0.7, 1.5)):
        self.p = p
        self.gamma_range = tuple(gamma_range)

    def __call__(self, image: torch.Tensor, label: torch.Tensor):
        if random.random() >= self.p:
            return image, label
        image = image.clone()
        for c in range(image.shape[0]):
            channel = image[c]
            mask = channel != 0
            if mask.sum() < 2:
                continue
            lo, hi = channel[mask].min(), channel[mask].max()
            span = (hi - lo).clamp_min(1e-6)
            gamma = random.uniform(*self.gamma_range)
            channel[mask] = ((channel[mask] - lo) / span).pow(gamma) * span + lo
        return image, label
