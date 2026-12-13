"""Spatial smoothness (total-variation) regulariser on the softmax output."""
import torch


def smoothness_loss(logits: torch.Tensor) -> torch.Tensor:
    """Mean absolute difference of neighbouring softmax probabilities along D, H and W.

    This is the term the original code calls ``boundary loss``; it penalises noisy,
    fragmented predictions rather than supervising tumour boundaries directly.
    """
    p = torch.softmax(logits, dim=1)
    return (
        (p[:, :, :-1] - p[:, :, 1:]).abs().mean()
        + (p[:, :, :, :-1] - p[:, :, :, 1:]).abs().mean()
        + (p[:, :, :, :, :-1] - p[:, :, :, :, 1:]).abs().mean()
    )
