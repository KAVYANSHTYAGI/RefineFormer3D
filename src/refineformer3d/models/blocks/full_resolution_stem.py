"""Full-resolution detail branch."""
import torch
import torch.nn as nn

from .ghost_conv3d import GhostConv3D
from .group_norm_silu import GroupNormSiLU


class FullResolutionStem(nn.Module):
    """``[B, C_in, D, H, W] -> [B, C_out, D, H, W]``: one stride-1 3x3x3 (Ghost)conv + GroupNorm + SiLU.

    The main network starts with a stride-2 stem, so the finest detail (thin enhancing rims, one-voxel
    boundaries) is only seen at half resolution. This branch keeps it at full resolution and hands it to the
    final decoder stage.
    """

    def __init__(self, in_channels: int, out_channels: int, ghost: bool = True):
        super().__init__()
        if ghost:
            self.conv = GhostConv3D(in_channels, out_channels, kernel_size=3, padding=1)
        else:
            self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm = GroupNormSiLU(num_groups=min(4, out_channels), num_channels=out_channels)   # GroupNorm + SiLU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x))
