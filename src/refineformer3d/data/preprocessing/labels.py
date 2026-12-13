"""Label handling."""
import numpy as np

from ..constants import RAW_ENHANCING_LABEL


def remap_labels(label: np.ndarray) -> np.ndarray:
    """Round to integers, validate the label set, and fold raw class 4 into class 3.

    Accepts BraTS labels ``{0, 1, 2, 3}`` (MSD convention) or ``{0, 1, 2, 4}`` (original).
    """
    label = np.rint(label).astype(np.int64)
    present = set(np.unique(label).tolist())
    if not present <= {0, 1, 2, 3, RAW_ENHANCING_LABEL}:
        raise ValueError(f"Unexpected label values {sorted(present)}; expected a subset of 0,1,2,3,4")
    label[label == RAW_ENHANCING_LABEL] = 3
    return label.astype(np.uint8)
