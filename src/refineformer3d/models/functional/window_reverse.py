"""Inverse of :func:`window_partition`."""
from typing import Tuple

import torch


def window_reverse(windows: torch.Tensor, window_size: Tuple[int, int, int],
                   D: int, H: int, W: int) -> torch.Tensor:
    """``[B * num_windows, Wd, Wh, Ww, C] -> [B, D, H, W, C]``."""
    wd, wh, ww = window_size
    B = int(windows.shape[0] / (D // wd * H // wh * W // ww))
    x = windows.view(B, D // wd, H // wh, W // ww, wd, wh, ww, -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, -1)
