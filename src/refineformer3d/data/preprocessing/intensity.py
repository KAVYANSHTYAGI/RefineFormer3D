"""Intensity normalisation."""
import numpy as np


def zscore_nonzero(volume: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score a modality using only non-zero (brain) voxels; background stays exactly 0.

    Statistics come from the image itself (never from the label), so the same transform
    is valid at test time.
    """
    out = np.zeros_like(volume, dtype=np.float32)
    mask = volume != 0
    if not mask.any():
        return out
    vox = volume[mask]
    out[mask] = (vox - vox.mean()) / (vox.std() + eps)
    return out
