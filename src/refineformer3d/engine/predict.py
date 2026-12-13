"""Volume-level inference."""
import torch

from .tta import flip_tta_probabilities


@torch.no_grad()
def predict_labels(model: torch.nn.Module, images: torch.Tensor, tta: bool = False) -> torch.Tensor:
    """``[B, C, D, H, W]`` MRI -> ``[B, D, H, W]`` class indices (optionally with flip TTA)."""
    model.eval()
    if tta:
        return flip_tta_probabilities(model, images).argmax(dim=1)
    return model(images).argmax(dim=1)
