"""Loss-function weights."""
from dataclasses import dataclass


@dataclass
class LossConfig:
    dice_weight: float = 1.8
    tversky_weight: float = 1.0
    ce_weight: float = 1.0
    smoothness_weight: float = 1.0
    region_dice_weight: float = 0.0  # soft Dice on WT / TC / ET (0 = off, as in the reported recipe)
    aux_weight: float = 0.4          # only used when model.deep_supervision is true
    tversky_alpha: float = 0.8
    tversky_beta: float = 0.2
    tversky_gamma: float = 0.95
    smooth: float = 1e-5
