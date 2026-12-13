"""Fixed low-pass filter used for anti-aliased down-sampling."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BlurPool3D(nn.Module):
    """Depth-wise binomial ``[1, 2, 1]^3 / 64`` blur followed by an optional stride.

    The filter is a non-persistent buffer: it adds no parameters and no ``state_dict`` entries.
    A stride of 1 gives a plain low-pass filter; a stride of 2 gives anti-aliased down-sampling, which makes
    the result far less sensitive to a one-voxel shift of the input (Zhang, "Making CNNs shift-invariant again").
    """

    def __init__(self, channels: int, stride: int = 2):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        kernel = k[:, None, None] * k[None, :, None] * k[None, None, :]
        kernel = (kernel / kernel.sum())[None, None].repeat(channels, 1, 1, 1, 1)
        self.register_buffer("kernel", kernel, persistent=False)
        self.channels, self.stride = channels, stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")
        return F.conv3d(x, self.kernel.to(x.dtype), stride=self.stride, groups=self.channels)
