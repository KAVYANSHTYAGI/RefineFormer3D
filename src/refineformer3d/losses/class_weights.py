"""Inverse-frequency class weights."""
from typing import Iterable

import numpy as np
import torch


def class_weights_from_counts(counts: Iterable[float], eps: float = 1e-6) -> torch.Tensor:
    """Inverse voxel-frequency weights normalised to sum to ``num_classes``."""
    counts = torch.as_tensor(list(counts), dtype=torch.float64)
    weights = 1.0 / (counts + eps)
    return (weights / weights.sum() * len(counts)).float()


def compute_class_weights(label_volumes: Iterable[np.ndarray], num_classes: int) -> torch.Tensor:
    """Class weights from the voxel counts of every label volume in ``label_volumes``.

    Augmentation (flips / 90-degree rotations) never changes class counts, so these
    weights are constant over training and need to be computed only once.
    """
    counts = np.zeros(num_classes, dtype=np.int64)
    for label in label_volumes:
        counts += np.bincount(label.reshape(-1), minlength=num_classes)[:num_classes]
    return class_weights_from_counts(counts)
