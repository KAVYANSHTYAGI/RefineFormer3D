"""Random axis flips."""
import random
from typing import Sequence

import torch


class RandomFlip3D:
    """Independently flip each spatial axis (D, H, W) with probability ``p``."""

    def __init__(self, p: float = 0.5, axes: Sequence[int] = (0, 1, 2)):
        self.p = p
        self.axes = tuple(axes)

    def __call__(self, image: torch.Tensor, label: torch.Tensor):
        for axis in self.axes:
            if random.random() < self.p:
                image = torch.flip(image, dims=[axis + 1])
                label = torch.flip(label, dims=[axis])
        return image, label
