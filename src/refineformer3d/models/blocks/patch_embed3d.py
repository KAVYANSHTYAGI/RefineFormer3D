"""Overlapping strided patch embedding (stride 2)."""
from typing import Tuple

import torch
import torch.nn as nn

from .ghost_conv3d import GhostConv3D


class PatchEmbed3D(nn.Module):
    """Strided 3x3x3 (Ghost)conv, positional depth-wise conv, then LayerNorm over tokens."""

    def __init__(self, in_ch: int, embed_dim: int, ghost: bool = True):
        super().__init__()
        if ghost:
            self.proj = GhostConv3D(in_ch, embed_dim, ratio=2, kernel_size=3, stride=2, padding=1)
        else:
            self.proj = nn.Conv3d(in_ch, embed_dim, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.pos_conv = nn.Conv3d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        x = self.proj(x)
        _, _, D, H, W = x.shape
        x = self.pos_conv(x).flatten(2).transpose(1, 2)
        return self.norm(x), (D, H, W)
