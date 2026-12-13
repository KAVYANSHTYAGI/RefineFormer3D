"""High-level training loop with resume and best-checkpoint tracking."""
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import ExperimentConfig, config_to_dict
from .amp import build_grad_scaler
from .checkpoint import load_checkpoint, save_checkpoint
from .ema import ModelEMA
from .optim import build_optimizer, build_scheduler
from .train_epoch import train_one_epoch
from .validate import validate


class Trainer:
    """Trains ``model`` with ``criterion`` and keeps ``best.pt`` (highest mean WT/TC/ET Dice) and ``last.pt``.

    Everything is written to ``cfg.train.output_dir``: ``best.pt``, ``last.pt`` (for resuming),
    ``history.jsonl`` (one JSON line per epoch) and ``config.json``.
    """

    def __init__(self, model: nn.Module, criterion: nn.Module, train_loader: DataLoader,
                 val_loader: DataLoader, cfg: ExperimentConfig, device: torch.device, logger):
        self.cfg, self.device, self.log = cfg, device, logger
        self.model = model.to(device)
        self.criterion = criterion.to(device)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.optimizer = build_optimizer(self.model, cfg.optim)
        self.scheduler = build_scheduler(self.optimizer, cfg.optim, cfg.train.epochs)
        self.scaler = build_grad_scaler(cfg.train.amp, device)
        self.ema = ModelEMA(self.model, cfg.train.ema_decay) if cfg.train.ema_decay > 0 else None
        self.out_dir = Path(cfg.train.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.start_epoch, self.best_dice = 1, 0.0

    def _maybe_resume(self) -> None:
        last = self.out_dir / "last.pt"
        if self.cfg.train.resume and last.is_file():
            payload = load_checkpoint(str(last), self.model, self.optimizer, self.scheduler, self.scaler,
                                      map_location=self.device)
            if self.ema is not None and "ema_state" in payload:
                self.ema.load_state_dict(payload)
            self.start_epoch = payload["epoch"] + 1
            self.best_dice = payload.get("dice", 0.0)
            self.log.info(f"Resumed from {last} at epoch {payload['epoch']} (best mean Dice {self.best_dice:.4f})")

    def _save(self, name: str, epoch: int) -> None:
        """``last.pt`` keeps the raw weights (plus EMA state) for resuming; ``best.pt`` stores the evaluated weights."""
        if name == "best.pt" and self.ema is not None:
            save_checkpoint(str(self.out_dir / name), self.ema.module, self.optimizer, self.scheduler, self.scaler,
                            epoch, self.best_dice, config_to_dict(self.cfg))
            return
        extra = self.ema.state_dict() if self.ema is not None else None
        save_checkpoint(str(self.out_dir / name), self.model, self.optimizer, self.scheduler, self.scaler,
                        epoch, self.best_dice, config_to_dict(self.cfg), extra=extra)

    def fit(self) -> float:
        """Run training; returns the best mean Dice reached."""
        cfg = self.cfg
        (self.out_dir / "config.json").write_text(json.dumps(config_to_dict(cfg), indent=2))
        self._maybe_resume()

        for epoch in range(self.start_epoch, cfg.train.epochs + 1):
            lr = self.optimizer.param_groups[0]["lr"]
            train_loss = train_one_epoch(self.model, self.train_loader, self.criterion, self.optimizer,
                                         self.scaler, self.device, cfg.train.amp, cfg.train.grad_clip,
                                         getattr(cfg.model, "deep_supervision", False), self.ema)
            eval_model = self.ema.module if self.ema is not None else self.model
            metrics = validate(eval_model, self.val_loader, self.criterion, self.device)
            if self.scheduler is not None:
                self.scheduler.step()

            improved = metrics["mean_dice"] > self.best_dice
            if improved:
                self.best_dice = metrics["mean_dice"]
                self._save("best.pt", epoch)
            self._save("last.pt", epoch)

            self.log.info(
                f"epoch {epoch}/{cfg.train.epochs} lr={lr:.2e} train_loss={train_loss:.4f} "
                f"val_loss={metrics['loss']:.4f} WT={metrics['wt']:.4f} TC={metrics['tc']:.4f} "
                f"ET={metrics['et']:.4f} mean={metrics['mean_dice']:.4f}{'  * best' if improved else ''}")
            with open(self.out_dir / "history.jsonl", "a") as fh:
                fh.write(json.dumps({"epoch": epoch, "lr": lr, "train_loss": train_loss, **metrics}) + "\n")

        self.log.info(f"Training finished. Best mean Dice: {self.best_dice:.4f}")
        return self.best_dice
