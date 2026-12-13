"""One decoder stage: upsample, fuse with skip, refine."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import GhostConv3D
from ..functional import dynamic_group_norm
from .cross_fuse import CrossFuse


class DecoderBlock3D(nn.Module):
    """Trilinear-upsample ``x`` to the skip's size, fuse, then a 3x3x3 refinement conv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, ghost: bool = True):
        super().__init__()
        self.attn_fuse = CrossFuse(in_ch, skip_ch, out_ch, ghost=ghost)
        conv = (GhostConv3D(out_ch, out_ch, ratio=2, kernel_size=3, padding=1) if ghost
                else nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False))
        self.conv = nn.Sequential(conv, dynamic_group_norm(out_ch), nn.SiLU(), nn.Dropout3d(p=0.1))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.conv(self.attn_fuse(x, skip))
