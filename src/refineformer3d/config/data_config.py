"""Data loading hyper-parameters."""
from dataclasses import dataclass
from typing import Optional


@dataclass
class DataConfig:
    """Where the preprocessed BraTS cases live and how they are batched."""

    train_root: str = "data/BRATS_SPLIT/train_npy"
    val_root: str = "data/BRATS_SPLIT/val_npy"
    batch_size: int = 4
    val_batch_size: int = 4
    num_workers: int = 4
    pin_memory: bool = True
    max_train_cases: Optional[int] = None  # debugging aid: use only the first N cases
    max_val_cases: Optional[int] = None
