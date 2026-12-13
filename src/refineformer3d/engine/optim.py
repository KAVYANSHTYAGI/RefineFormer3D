"""Optimiser and LR-scheduler construction."""
from typing import Optional

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler

from ..config import OptimConfig


def build_optimizer(model: torch.nn.Module, cfg: OptimConfig) -> torch.optim.Optimizer:
    """AdamW."""
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=tuple(cfg.betas))


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: OptimConfig, epochs: int) -> Optional[LRScheduler]:
    """Cosine annealing stepped once per epoch (one full cosine over ``t_max`` epochs, default = all epochs)."""
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.t_max or epochs, eta_min=cfg.min_lr)
    raise ValueError(f"Unknown scheduler '{cfg.scheduler}' (use 'cosine' or 'none')")
