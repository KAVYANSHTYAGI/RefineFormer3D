"""Parameters and multiply-accumulates, in total and per module."""
from collections import defaultdict
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode


def count_macs(fn: Callable[[], object], model: nn.Module, depth: int = 2) -> Tuple[float, Dict[str, float]]:
    """Multiply-accumulates of one call of ``fn()`` (``2 FLOPs = 1 MAC``), in total and per module name.

    Counts convolutions, matrix products and attention that go through PyTorch; custom Triton kernels are invisible
    to the counter, so measure complexity on the reference path (``fused_kernels=False``).
    ``depth`` limits how deep the per-module breakdown goes (``"encoder.stage0"`` has depth 2).
    """
    counter = FlopCounterMode(display=False, depth=depth)
    with counter, torch.no_grad():
        fn()
    per_module: Dict[str, float] = defaultdict(float)
    for name, ops in counter.get_flop_counts().items():
        per_module[name] = sum(ops.values()) / 2.0
    total = per_module.pop("Global", sum(per_module.values()))
    return total, dict(per_module)
