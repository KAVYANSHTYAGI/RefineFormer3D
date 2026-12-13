"""Soft Dice on the BraTS evaluation regions."""
import torch
import torch.nn as nn

from ..data.constants import REGIONS
from ._onehot import probs_and_onehot


class RegionDiceLoss(nn.Module):
    """``1 - mean over {WT, TC, ET} of soft Dice``, computed on region probabilities summed from the softmax.

    The class-wise losses optimise the four labels; the challenge metric scores the three nested regions.
    This term optimises the metric directly without changing the model output.
    """

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, onehot = probs_and_onehot(logits, targets)
        total = logits.new_zeros(())
        for classes in REGIONS.values():
            idx = list(classes)
            p, t = probs[:, idx].sum(1), onehot[:, idx].sum(1)
            inter = (p * t).sum()
            total = total + (2.0 * inter + self.smooth) / (p.sum() + t.sum() + self.smooth)
        return 1.0 - total / len(REGIONS)
