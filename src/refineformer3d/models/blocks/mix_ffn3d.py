"""Mix-FFN with a 3D depth-wise convolution and low-rank projections."""
import torch
import torch.nn as nn

from .low_rank_linear import LowRankLinear


class MixFFN3D(nn.Module):
    """Token MLP whose hidden layer is mixed spatially by a 3x3x3 depth-wise conv."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = LowRankLinear(dim, hidden, rank=max(hidden // 2, 64))
        self.fc2 = LowRankLinear(hidden, dim, rank=max(dim // 2, 64))
        self.dw = nn.Conv3d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(drop)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, D: int, H: int, W: int) -> torch.Tensor:
        x = self.fc1(x)
        B, N, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, D, H, W)
        x = self.act(self.dw(x))
        x = x.flatten(2).transpose(1, 2)
        x = self.drop1(x)
        return self.drop2(self.fc2(x))
