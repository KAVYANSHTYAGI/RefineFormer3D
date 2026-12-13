"""Additive Gaussian noise."""
import random

import torch


class RandomNoise3D:
    """With probability ``p`` add zero-mean Gaussian noise of std ``noise_std`` to the image."""

    def __init__(self, p: float = 0.3, noise_std: float = 0.01):
        self.p = p
        self.noise_std = noise_std

    def __call__(self, image: torch.Tensor, label: torch.Tensor):
        if random.random() < self.p:
            image = image + torch.randn_like(image) * self.noise_std
        return image, label
