"""95th-percentile Hausdorff distance."""
from typing import Sequence, Union

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def hd95(pred: np.ndarray, target: np.ndarray, spacing: Union[float, Sequence[float]] = 1.0) -> float:
    """Symmetric HD95 between two binary volumes, in the units of ``spacing`` (voxels by default).

    Returns ``0.0`` when both masks are empty and ``nan`` when exactly one is empty
    (the distance is undefined); aggregate with ``np.nanmean``.
    """
    pred, target = np.asarray(pred, dtype=bool), np.asarray(target, dtype=bool)
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return float("nan")
    surf_p = pred ^ binary_erosion(pred)
    surf_t = target ^ binary_erosion(target)
    dist_to_t = distance_transform_edt(~surf_t, sampling=spacing)
    dist_to_p = distance_transform_edt(~surf_p, sampling=spacing)
    return float(np.percentile(np.concatenate([dist_to_t[surf_p], dist_to_p[surf_t]]), 95))
