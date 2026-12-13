"""Compound training loss."""
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LossConfig
from .dice_loss import DiceLoss
from .focal_tversky_loss import FocalTverskyLoss
from .region_dice_loss import RegionDiceLoss
from .smoothness_loss import smoothness_loss
from .weighted_cross_entropy import WeightedCrossEntropyLoss


class RefineFormer3DLoss(nn.Module):
    """``w_d * Dice + w_t * FocalTversky + w_c * CE + w_s * Smoothness`` (+ ``w_r * RegionDice``) (+ ``aux_weight * (Dice + CE)`` per aux head)."""

    def __init__(self, cfg: LossConfig, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.cfg = cfg
        self.dice = DiceLoss(smooth=cfg.smooth, class_weights=class_weights)
        self.tversky = FocalTverskyLoss(cfg.tversky_alpha, cfg.tversky_beta, cfg.tversky_gamma, cfg.smooth)
        self.ce = WeightedCrossEntropyLoss(class_weights)
        self.region_dice = RegionDiceLoss(smooth=cfg.smooth)

    def forward(self, outputs: Union[torch.Tensor, Dict[str, torch.Tensor]], targets: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            outputs = {"main": outputs}
        if "main" not in outputs:
            raise KeyError("model outputs must contain a 'main' entry")
        main, c = outputs["main"], self.cfg
        loss = (c.dice_weight * self.dice(main, targets)
                + c.tversky_weight * self.tversky(main, targets)
                + c.ce_weight * self.ce(main, targets)
                + c.smoothness_weight * smoothness_loss(main))
        if c.region_dice_weight > 0:
            loss = loss + c.region_dice_weight * self.region_dice(main, targets)
        aux_loss = 0.0
        for key in ("aux2", "aux3"):
            aux = outputs.get(key)
            if aux is not None:
                aux = F.interpolate(aux, size=targets.shape[1:], mode="trilinear", align_corners=False) \
                    if aux.shape[2:] != targets.shape[1:] else aux
                aux_loss = aux_loss + self.dice(aux, targets) + self.ce(aux, targets)
        return loss + c.aux_weight * aux_loss
