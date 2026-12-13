"""Attention mask for shifted-window self-attention."""
from typing import Tuple

import torch

from .window_partition import window_partition


def get_attention_mask(D: int, H: int, W: int, window_size: Tuple[int, int, int],
                       shift_size: Tuple[int, int, int], device) -> torch.Tensor:
    """Return an additive mask ``[num_windows, N, N]`` (0 = attend, -100 = blocked).

    Tokens that came from different windows before the cyclic shift must not attend to
    each other; without a shift the mask is all zeros.
    """
    wd, wh, ww = window_size
    img_mask = torch.zeros((1, D, H, W, 1), device=device)
    cnt = 0
    for d in range(0, D, wd):
        for h in range(0, H, wh):
            for w in range(0, W, ww):
                img_mask[:, d:d + wd, h:h + wh, w:w + ww, :] = cnt
                cnt += 1
    if any(s > 0 for s in shift_size):
        img_mask = torch.roll(img_mask, shifts=tuple(-s for s in shift_size), dims=(1, 2, 3))
    windows = window_partition(img_mask, window_size).squeeze(-1).view(-1, wd * wh * ww)
    diff = windows.unsqueeze(2) - windows.unsqueeze(1)
    return diff.masked_fill(diff != 0, -100.0).masked_fill(diff == 0, 0.0)
