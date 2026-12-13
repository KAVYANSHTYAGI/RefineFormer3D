"""Pre-norm (shifted-)window transformer block."""
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

from ..functional import get_attention_mask, window_partition, window_reverse
from .drop_path import DropPath
from .mix_ffn3d import MixFFN3D
from .window_attention3d import WindowAttention3D


class TransformerBlock3D(nn.Module):
    """``x + DropPath(W-MSA(LN(x)))`` followed by ``x + DropPath(MixFFN(LN(x)))``."""

    def __init__(self, dim: int, num_heads: int, window_size: Tuple[int, int, int],
                 shift_size: Tuple[int, int, int], mlp_ratio: float = 4.0, drop: float = 0.0,
                 attn_drop: float = 0.0, drop_path: float = 0.1):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(dim, window_size, num_heads, qkv_bias=True,
                                      attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = nn.Identity() if drop_path == 0 else DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MixFFN3D(dim, mlp_ratio, drop)
        self._mask_cache: Dict[tuple, torch.Tensor] = {}

    def _mask(self, D: int, H: int, W: int, device) -> torch.Tensor:
        key = (D, H, W, str(device))
        if key not in self._mask_cache:
            self._mask_cache[key] = get_attention_mask(D, H, W, self.window_size, self.shift_size, device)
        return self._mask_cache[key]

    def forward(self, x: torch.Tensor, D: int, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        shifted = any(s > 0 for s in self.shift_size)

        y = self.norm1(x).view(B, D, H, W, C)
        if shifted:
            y = torch.roll(y, shifts=tuple(-s for s in self.shift_size), dims=(1, 2, 3))
        windows = window_partition(y, self.window_size).view(-1, math.prod(self.window_size), C)
        windows = self.attn(windows, mask=self._mask(D, H, W, x.device))
        y = window_reverse(windows.view(-1, *self.window_size, C), self.window_size, D, H, W)
        if shifted:
            y = torch.roll(y, shifts=self.shift_size, dims=(1, 2, 3))

        x = x + self.drop_path(y.reshape(B, N, C))
        return x + self.drop_path(self.mlp(self.norm2(x), D, H, W))
