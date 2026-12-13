"""DataLoader construction."""
from typing import Tuple

import torch
from torch.utils.data import DataLoader

from ..config import AugmentConfig, DataConfig
from .brats_dataset import BraTSDataset
from .transforms import build_train_transform


def build_dataloaders(data_cfg: DataConfig, augment_cfg: AugmentConfig, in_channels: int,
                      device: torch.device = torch.device("cpu")) -> Tuple[DataLoader, DataLoader]:
    """Return ``(train_loader, val_loader)`` over preprocessed BraTS folders.

    Host memory is pinned only when training on a CUDA ``device``.
    """
    train_ds = BraTSDataset(data_cfg.train_root, transform=build_train_transform(augment_cfg),
                            expected_channels=in_channels, max_cases=data_cfg.max_train_cases)
    val_ds = BraTSDataset(data_cfg.val_root, transform=None, expected_channels=in_channels,
                          max_cases=data_cfg.max_val_cases)
    pin = data_cfg.pin_memory and device.type == "cuda"
    persistent = data_cfg.num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=data_cfg.batch_size, shuffle=True, drop_last=False,
                              num_workers=data_cfg.num_workers, pin_memory=pin, persistent_workers=persistent)
    val_loader = DataLoader(val_ds, batch_size=data_cfg.val_batch_size, shuffle=False,
                            num_workers=data_cfg.num_workers, pin_memory=pin, persistent_workers=persistent)
    return train_loader, val_loader
