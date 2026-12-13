"""GhostNet-style cheap 3D convolution."""
import torch
import torch.nn as nn


class GhostConv3D(nn.Module):
    """A primary convolution plus a cheap depth-wise "ghost" convolution on its output.

    Half of the output channels come from the dense primary conv; the other half are
    generated from them with a depth-wise conv, roughly halving parameters and FLOPs.
    """

    def __init__(self, in_channels: int, out_channels: int, ratio: int = 2, kernel_size: int = 1,
                 dw_kernel_size: int = 3, stride: int = 1, padding: int = 0):
        super().__init__()
        init_channels = out_channels // ratio
        new_channels = out_channels - init_channels
        self.primary_conv = nn.Conv3d(in_channels, init_channels, kernel_size, stride, padding, bias=False)
        self.cheap_operation = nn.Conv3d(init_channels, new_channels, dw_kernel_size, 1,
                                         dw_kernel_size // 2, groups=init_channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        primary = self.primary_conv(x)
        return torch.cat([primary, self.cheap_operation(primary)], dim=1)
