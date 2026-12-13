"""Dice coefficient."""
import torch


def dice_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
    """Dice of two binary masks. Two empty masks score 1 (``smooth`` in numerator and denominator)."""
    pred, target = pred.float(), target.float()
    return (2.0 * (pred * target).sum() + smooth) / (pred.sum() + target.sum() + smooth)
