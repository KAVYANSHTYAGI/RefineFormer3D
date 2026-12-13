"""Optimiser and LR-scheduler construction."""
from typing import Optional

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR

from ..config import OptimConfig


def build_optimizer(model: torch.nn.Module, cfg: OptimConfig) -> torch.optim.Optimizer:
    """AdamW."""
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=tuple(cfg.betas))


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: OptimConfig, epochs: int) -> Optional[LRScheduler]:
    """Cosine annealing stepped once per epoch (one full cosine over ``t_max`` epochs, default = all epochs).

    With ``cfg.warmup_epochs > 0`` the learning rate first rises linearly from ``lr / 1000`` to ``lr`` over those
    epochs, and the cosine covers the remaining epochs.
    """
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "cosine":
        warmup = cfg.warmup_epochs
        if warmup <= 0:
            return CosineAnnealingLR(optimizer, T_max=cfg.t_max or epochs, eta_min=cfg.min_lr)
        if warmup >= epochs:
            raise ValueError(f"optim.warmup_epochs ({warmup}) must be smaller than train.epochs ({epochs})")
        cosine = CosineAnnealingLR(optimizer, T_max=max((cfg.t_max or epochs) - warmup, 1), eta_min=cfg.min_lr)
        ramp = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup)
        return SequentialLR(optimizer, [ramp, cosine], milestones=[warmup])
    raise ValueError(f"Unknown scheduler '{cfg.scheduler}' (use 'cosine' or 'none')")
