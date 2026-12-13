"""NIfTI reading in a canonical (RAS+) orientation."""
from pathlib import Path
from typing import Union

import nibabel as nib
import numpy as np


def load_ras(path: Union[str, Path]) -> np.ndarray:
    """Load a NIfTI file reoriented to the closest RAS+ canonical axes, as ``float32`` ``[X, Y, Z]``."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    return np.asarray(img.dataobj, dtype=np.float32)
