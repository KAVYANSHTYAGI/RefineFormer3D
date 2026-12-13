"""Intersection over union."""
import torch


def iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
    """IoU (Jaccard) of two binary masks."""
    pred, target = pred.float(), target.float()
    inter = (pred * target).sum()
    return (inter + smooth) / (pred.sum() + target.sum() - inter + smooth)
