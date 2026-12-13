"""Per-case BraTS metrics."""
from typing import Dict

import torch

from ..data.constants import REGIONS
from .brats_regions import region_mask
from .dice_score import dice_score
from .hd95 import hd95
from .iou_score import iou_score


def evaluate_case(pred: torch.Tensor, label: torch.Tensor, with_hd95: bool = False) -> Dict[str, Dict[str, float]]:
    """Dice / IoU (and optionally HD95) of WT, TC and ET for one class-index volume pair."""
    out: Dict[str, Dict[str, float]] = {}
    for region in REGIONS:
        p, t = region_mask(pred, region), region_mask(label, region)
        out[region] = {"dice": dice_score(p, t).item(), "iou": iou_score(p, t).item()}
        if with_hd95:
            out[region]["hd95"] = hd95(p.cpu().numpy(), t.cpu().numpy())
    return out
