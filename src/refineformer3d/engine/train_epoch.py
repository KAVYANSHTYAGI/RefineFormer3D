"""One optimisation epoch."""
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .amp import autocast_context
from .ema import ModelEMA


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                    device: torch.device, amp: str = "fp16", grad_clip: float = 0.0,
                    deep_supervision: bool = False, ema: Optional[ModelEMA] = None) -> float:
    """Train for one epoch and return the mean per-sample loss. ``ema`` (if given) is updated after every step."""
    model.train()
    total, seen = 0.0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(amp, device):
            outputs = model(images, return_aux=True) if deep_supervision else model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)

        total += loss.item() * images.size(0)
        seen += images.size(0)
    return total / max(seen, 1)
