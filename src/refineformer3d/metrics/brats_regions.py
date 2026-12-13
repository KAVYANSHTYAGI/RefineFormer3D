"""WT / TC / ET region masks."""
import torch

from ..data.constants import REGIONS


def region_mask(volume: torch.Tensor, region: str) -> torch.Tensor:
    """Boolean mask of ``region`` ("WT", "TC" or "ET") in a class-index volume."""
    mask = torch.zeros_like(volume, dtype=torch.bool)
    for c in REGIONS[region]:
        mask |= volume == c
    return mask
