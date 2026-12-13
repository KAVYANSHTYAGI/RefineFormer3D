"""Pad volumes so every stage's feature map is divisible by its attention window."""
import math
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F


def required_multiple(window_sizes: Sequence[Tuple[int, int, int]]) -> Tuple[int, int, int]:
    """Smallest per-axis multiple a volume must have for all stages to tile into windows.

    Stage ``i`` runs at ``1 / 2**(i + 1)`` of the input resolution.
    """
    return tuple(
        math.lcm(*[(2 ** (i + 1)) * ws[axis] for i, ws in enumerate(window_sizes)])
        for axis in range(3)
    )


def pad_to_multiple(x: torch.Tensor, multiple: Sequence[int]) -> torch.Tensor:
    """Zero-pad the end of each spatial axis of ``[B, C, D, H, W]`` up to ``multiple``."""
    D, H, W = x.shape[2:]
    pad_d = (-D) % multiple[0]
    pad_h = (-H) % multiple[1]
    pad_w = (-W) % multiple[2]
    if pad_d == pad_h == pad_w == 0:
        return x
    return F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))
