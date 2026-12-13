"""Class-weighted (generalised) Dice loss."""
from typing import Optional

import torch
import torch.nn as nn

from ._onehot import probs_and_onehot


class DiceLoss(nn.Module):
    """``1 - sum_c w_c * Dice_c / sum_c w_c`` over the batch.

    With ``class_weights=None`` the weights are the inverse squared GT volume per class.
    """

    def __init__(self, smooth: float = 1e-5, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.smooth = smooth
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, onehot = probs_and_onehot(logits, targets)
        dims = (0, 2, 3, 4)
        if self.class_weights is not None:
            w = self.class_weights.to(logits.device)
        else:
            w = 1.0 / (onehot.sum(dims) ** 2 + self.smooth)
        intersection = (probs * onehot).sum(dims)
        cardinality = (probs + onehot).sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - (w * dice).sum() / w.sum()
