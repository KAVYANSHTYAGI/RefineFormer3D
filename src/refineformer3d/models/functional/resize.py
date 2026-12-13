"""Spatial resizing helpers."""
from typing import Sequence

import torch
import torch.nn.functional as F


def resize_logits(logits: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Trilinearly resize ``[B, C, D, H, W]`` logits to ``size`` unless already that size."""
    if tuple(logits.shape[2:]) == tuple(size):
        return logits
    return F.interpolate(logits, size=tuple(size), mode="trilinear", align_corners=False)
