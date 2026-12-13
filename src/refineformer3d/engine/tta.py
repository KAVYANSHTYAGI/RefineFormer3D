"""Test-time augmentation by axis flips."""
from itertools import combinations

import torch

_FLIP_SETS = [()] + [c for r in (1, 2, 3) for c in combinations((2, 3, 4), r)]  # 8 flip combinations


@torch.no_grad()
def flip_tta_probabilities(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Average softmax over the 8 flip combinations of D/H/W. Returns ``[B, C, D, H, W]`` probabilities."""
    model.eval()
    acc = None
    for dims in _FLIP_SETS:
        dims = list(dims)
        x = torch.flip(images, dims) if dims else images
        probs = torch.softmax(model(x), dim=1)
        probs = torch.flip(probs, dims) if dims else probs
        acc = probs if acc is None else acc + probs
    return acc / len(_FLIP_SETS)
