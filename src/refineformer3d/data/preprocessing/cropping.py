"""Fixed-size centre crop / pad."""
from typing import Sequence

import numpy as np


def center_crop_or_pad(volume: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    """Centre-crop (or zero-pad) the **last three** axes of ``volume`` to ``target_shape``.

    The crop start is ``(size - target) // 2``, so a ``240 x 240 x 155`` BraTS volume is
    cropped with ``[56:184, 56:184, 13:141]`` to ``128 x 128 x 128``.
    """
    out = volume
    for axis, target in zip(range(volume.ndim - 3, volume.ndim), target_shape):
        size = out.shape[axis]
        if size > target:
            start = (size - target) // 2
            out = np.take(out, np.arange(start, start + target), axis=axis)
        elif size < target:
            before = (target - size) // 2
            pad = [(0, 0)] * out.ndim
            pad[axis] = (before, target - size - before)
            out = np.pad(out, pad, mode="constant")
    return out
