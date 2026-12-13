"""Windowed multi-head self-attention with relative position bias."""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...kernels import fused_window_attention, triton_available


class WindowAttention3D(nn.Module):
    """Self-attention inside local 3D windows (Swin-style), cost linear in volume size."""

    def __init__(self, dim: int, window_size: Tuple[int, int, int], num_heads: int,
                 qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        wd, wh, ww = window_size
        coords = torch.stack(torch.meshgrid(
            torch.arange(wd), torch.arange(wh), torch.arange(ww), indexing="ij")).flatten(1)
        relative = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        relative += torch.tensor([wd - 1, wh - 1, ww - 1])
        relative[:, :, 0] *= (2 * wh - 1) * (2 * ww - 1)
        relative[:, :, 1] *= 2 * ww - 1
        self.register_buffer("rel_idx", relative.sum(-1))
        self.relative_bias = nn.Parameter(
            torch.zeros((2 * wd - 1) * (2 * wh - 1) * (2 * ww - 1), num_heads))
        self.use_fused_kernel = False      # inference only: one fused Triton kernel (see ``refineformer3d.inference``)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``x``: ``[B * nW, N, C]``; ``mask``: ``[nW, N, N]`` additive mask or ``None``."""
        B_, N, C = x.shape
        if self.use_fused_kernel and not torch.is_grad_enabled() and x.is_cuda and triton_available():
            bias = self.relative_bias[self.rel_idx.view(-1)].view(N, N, -1).permute(2, 0, 1)
            return self.proj(fused_window_attention(self.qkv(x), bias, mask, self.num_heads, self.scale))
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_bias[self.rel_idx.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0).to(attn.dtype)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.to(attn.dtype)[None, :, None]
            attn = attn.view(B_, self.num_heads, N, N)

        attn = self.attn_drop(F.softmax(attn, dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))
