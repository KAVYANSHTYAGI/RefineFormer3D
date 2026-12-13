"""Split a feature volume into non-overlapping 3D windows."""
from typing import Tuple

import torch


def window_partition(x: torch.Tensor, window_size: Tuple[int, int, int]) -> torch.Tensor:
    """``[B, D, H, W, C] -> [B * num_windows, Wd, Wh, Ww, C]`` (windows are batch-major)."""
    B, D, H, W, C = x.shape
    wd, wh, ww = window_size
    x = x.view(B, D // wd, wd, H // wh, wh, W // ww, ww, C)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wd, wh, ww, C)
