"""Pre-norm (shifted-)window transformer block."""
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

from ..functional import get_attention_mask, window_partition, window_reverse
from .drop_path import DropPath
from .linear_attention3d import LinearAttention3D, linear_attention_mix
from .mix_ffn3d import MixFFN3D
from .window_attention3d import WindowAttention3D


ATTENTION_MODES = ("window", "linear", "window_linear")


class TransformerBlock3D(nn.Module):
    """``x + DropPath(Attn(LN(x)))`` followed by ``x + DropPath(MixFFN(LN(x)))``.

    ``attention`` selects the token mixer and is interchangeable per block:

    * ``"window"`` -- (shifted-)window softmax attention with relative position bias (the paper model).
    * ``"linear"`` -- global linear attention over the whole volume; no windows, no shift.
    * ``"window_linear"`` -- the window attention plus a global linear-attention branch, added through a learnable
      gate that starts at zero, so the block initially computes exactly what ``"window"`` computes. With
      ``share_projections`` (default) the global branch reuses the window attention's q/k/v and output projections, so
      it adds a single scalar per block; otherwise it gets its own projections (about ``4 * dim^2`` extra weights).
    """

    def __init__(self, dim: int, num_heads: int, window_size: Tuple[int, int, int],
                 shift_size: Tuple[int, int, int], mlp_ratio: float = 4.0, drop: float = 0.0,
                 attn_drop: float = 0.0, drop_path: float = 0.1, attention: str = "window", share_projections: bool = True):
        super().__init__()
        if attention not in ATTENTION_MODES:
            raise ValueError(f"attention must be one of {ATTENTION_MODES}, got '{attention}'")
        self.attention = attention
        self.window_size = window_size
        self.shift_size = (0, 0, 0) if attention == "linear" else shift_size
        self.norm1 = nn.LayerNorm(dim)
        if attention == "linear":
            self.attn = LinearAttention3D(dim, num_heads, qkv_bias=True, proj_drop=drop)
        else:
            self.attn = WindowAttention3D(dim, window_size, num_heads, qkv_bias=True,
                                          attn_drop=attn_drop, proj_drop=drop)
        self.share_projections = share_projections
        if attention == "window_linear":
            if not share_projections:
                self.global_attn = LinearAttention3D(dim, num_heads, qkv_bias=True, proj_drop=drop)
            self.global_gate = nn.Parameter(torch.zeros(1))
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
        if self.attention == "linear":
            x = x + self.drop_path(self.attn(self.norm1(x)))
            return x + self.drop_path(self.mlp(self.norm2(x), D, H, W))

        shifted = any(s > 0 for s in self.shift_size)
        normed = self.norm1(x)
        y = normed.view(B, D, H, W, C)
        if shifted:
            y = torch.roll(y, shifts=tuple(-s for s in self.shift_size), dims=(1, 2, 3))
        windows = window_partition(y, self.window_size).view(-1, math.prod(self.window_size), C)
        windows = self.attn(windows, mask=self._mask(D, H, W, x.device))
        y = window_reverse(windows.view(-1, *self.window_size, C), self.window_size, D, H, W)
        if shifted:
            y = torch.roll(y, shifts=self.shift_size, dims=(1, 2, 3))

        y = y.reshape(B, N, C)
        if self.attention == "window_linear":
            if self.share_projections:
                g = self.attn.proj(linear_attention_mix(self.attn.qkv(normed), self.attn.num_heads))
            else:
                g = self.global_attn(normed)
            y = y + torch.tanh(self.global_gate) * g
        x = x + self.drop_path(y)
        return x + self.drop_path(self.mlp(self.norm2(x), D, H, W))
