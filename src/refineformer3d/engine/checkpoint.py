"""Checkpoint save / load (plain dicts only, so ``weights_only=True`` loading works)."""
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(path: str, model, optimizer, scheduler, scaler, epoch: int, best_dice: float,
                    config: Optional[Dict[str, Any]] = None,
                    extra: Optional[Dict[str, Any]] = None) -> None:
    """Write a checkpoint atomically (temp file + rename) so a crash never leaves a corrupt file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "dice": best_dice,
        "config": config,
    }
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, model, optimizer=None, scheduler=None, scaler=None,
                    map_location="cpu") -> Dict[str, Any]:
    """Restore model (and optionally optimiser / scheduler / scaler) state; returns the raw payload."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("scheduler_state") is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    if scaler is not None and payload.get("scaler_state") is not None:
        scaler.load_state_dict(payload["scaler_state"])
    return payload
