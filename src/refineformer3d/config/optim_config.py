"""Optimiser and learning-rate schedule."""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class OptimConfig:
    lr: float = 2e-4
    weight_decay: float = 1e-5
    betas: Tuple[float, float] = (0.9, 0.999)
    scheduler: str = "cosine"        # "cosine" | "none"
    t_max: Optional[int] = None      # cosine period in epochs; None -> train.epochs (one cosine)
    warmup_epochs: int = 0           # linear LR warm-up before the cosine (0 = none)
    min_lr: float = 1e-9
