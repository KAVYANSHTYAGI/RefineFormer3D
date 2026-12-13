"""Remove small disconnected tumour fragments."""
import numpy as np
import torch
from scipy import ndimage


def remove_small_islands(pred: torch.Tensor, min_voxels: int) -> torch.Tensor:
    """Set connected components (26-connectivity) of the whole tumour smaller than ``min_voxels`` to background.

    Isolated fragments far from the main lesion are almost always false positives. ``pred`` is ``[D, H, W]``
    (or ``[B, D, H, W]``, handled per item); a new tensor is returned.
    """
    if min_voxels <= 0:
        return pred
    if pred.ndim == 4:
        return torch.stack([remove_small_islands(p, min_voxels) for p in pred])
    arr = pred.cpu().numpy()
    labelled, count = ndimage.label(arr > 0, structure=np.ones((3, 3, 3)))
    if count == 0:
        return pred
    sizes = np.bincount(labelled.ravel())
    small = np.isin(labelled, np.flatnonzero(sizes < min_voxels)) & (labelled > 0)
    if not small.any():
        return pred
    arr = arr.copy()
    arr[small] = 0
    return torch.from_numpy(arr).to(device=pred.device, dtype=pred.dtype)
