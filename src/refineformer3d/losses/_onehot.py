"""Shared helper: softmax probabilities and one-hot targets."""
from typing import Tuple

import torch
import torch.nn.functional as F


def probs_and_onehot(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``logits [B, C, D, H, W]``, ``targets [B, D, H, W]`` -> softmax probs and one-hot (both ``[B, C, ...]``)."""
    if targets.ndim == 5:
        targets = targets.squeeze(1)
    num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    onehot = F.one_hot(targets, num_classes).permute(0, 4, 1, 2, 3).float()
    return probs, onehot
