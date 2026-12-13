"""Skip-connection fusion block."""
import torch
import torch.nn as nn

from ..blocks import GhostConv3D


class CrossFuse(nn.Module):
    """Fuse decoder features with an encoder skip.

    Implemented as ``concat -> 1x1x1 (Ghost)conv -> GroupNorm -> SiLU -> squeeze-excite``.
    (The paper calls this stage "cross-attention fusion"; the trained code uses this
    gated-concatenation form.)
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, ratio: int = 2, ghost: bool = True):
        super().__init__()
        if ghost:
            self.fuse = GhostConv3D(in_ch + skip_ch, out_ch, ratio=ratio, kernel_size=1)
        else:
            self.fuse = nn.Conv3d(in_ch + skip_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(16, out_ch), num_channels=out_ch)
        self.act = nn.SiLU()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(out_ch, out_ch // 4, kernel_size=1),
            nn.SiLU(),
            nn.Conv3d(out_ch // 4, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.act(self.norm(self.fuse(torch.cat([x, skip], dim=1))))
        return x * self.se(x)
