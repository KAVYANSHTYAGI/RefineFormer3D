"""Random 90-degree rotations."""
import random

import torch


class RandomRotation3D:
    """With probability ``p`` rotate by 90/180/270 degrees in a random anatomical plane.

    Only planes whose two axes have equal length are used, so the volume shape is preserved.
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: torch.Tensor, label: torch.Tensor):
        if random.random() >= self.p:
            return image, label
        spatial = image.shape[1:]
        planes = [(a, b) for a, b in ((0, 1), (0, 2), (1, 2)) if spatial[a] == spatial[b]]
        if not planes:
            return image, label
        a, b = random.choice(planes)
        k = random.randint(1, 3)
        return torch.rot90(image, k, dims=(a + 1, b + 1)), torch.rot90(label, k, dims=(a, b))
