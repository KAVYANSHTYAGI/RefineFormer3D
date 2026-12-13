"""Chain several (image, label) transforms."""
from typing import Callable, Sequence, Tuple

import torch

Transform = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


class Compose3D:
    """Apply ``transforms`` in order to an ``(image, label)`` pair."""

    def __init__(self, transforms: Sequence[Transform]):
        self.transforms = list(transforms)

    def __call__(self, image: torch.Tensor, label: torch.Tensor):
        for transform in self.transforms:
            image, label = transform(image, label)
        return image, label
