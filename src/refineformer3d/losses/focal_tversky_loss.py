"""Focal Tversky loss."""
import torch
import torch.nn as nn

from ._onehot import probs_and_onehot


class FocalTverskyLoss(nn.Module):
    """``mean_c (1 - Tversky_c) ** gamma``; ``alpha`` weighs false positives, ``beta`` false negatives."""

    def __init__(self, alpha: float = 0.8, beta: float = 0.2, gamma: float = 0.95, smooth: float = 1e-5):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, onehot = probs_and_onehot(logits, targets)
        dims = (0, 2, 3, 4)
        tp = (probs * onehot).sum(dims)
        fp = (probs * (1 - onehot)).sum(dims)
        fn = ((1 - probs) * onehot).sum(dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return torch.pow(1 - tversky, self.gamma).mean()
