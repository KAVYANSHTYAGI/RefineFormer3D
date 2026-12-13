"""Anti-aliased max pooling."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blur_pool3d import BlurPool3D


class MaxBlurPool3D(nn.Module):
    """``max-pool (k=2, stride 1)`` then a stride-2 binomial blur, halving every spatial size."""

    def __init__(self, channels: int):
        super().__init__()
        self.blur = BlurPool3D(channels, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool3d(F.pad(x, (0, 1, 0, 1, 0, 1), mode="replicate"), kernel_size=2, stride=1)
        return self.blur(x)
