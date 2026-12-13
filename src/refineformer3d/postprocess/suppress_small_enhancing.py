"""Remove implausibly small enhancing-tumour predictions."""
import torch

from ..data.constants import REGIONS

_ET_CLASS = REGIONS["ET"][0]
_NECROSIS_CLASS = 2


def suppress_small_enhancing(pred: torch.Tensor, min_voxels: int, replace_with: int = _NECROSIS_CLASS) -> torch.Tensor:
    """If a case has fewer than ``min_voxels`` enhancing voxels, relabel them as ``replace_with``.

    A handful of stray ET voxels in a case that has none scores Dice ~0 (versus 1 for a correctly empty prediction),
    while barely changing WT and TC when the voxels become non-enhancing tumour. ``pred`` is ``[D, H, W]``
    (or ``[B, D, H, W]``, handled per item); a new tensor is returned.
    """
    if min_voxels <= 0:
        return pred
    if pred.ndim == 4:
        return torch.stack([suppress_small_enhancing(p, min_voxels, replace_with) for p in pred])
    out = pred.clone()
    mask = out == _ET_CLASS
    if 0 < int(mask.sum()) < min_voxels:
        out[mask] = replace_with
    return out
