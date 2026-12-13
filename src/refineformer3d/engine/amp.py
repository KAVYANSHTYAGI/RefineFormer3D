"""Mixed-precision helpers (CUDA only; a no-op on CPU)."""
import contextlib
from typing import ContextManager

import torch

_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def amp_enabled(mode: str, device: torch.device) -> bool:
    if mode not in ("fp16", "bf16", "none"):
        raise ValueError(f"amp must be 'fp16', 'bf16' or 'none', got '{mode}'")
    return mode != "none" and device.type == "cuda"


def autocast_context(mode: str, device: torch.device) -> ContextManager:
    """``torch.autocast`` for the requested precision, or a null context when disabled."""
    if not amp_enabled(mode, device):
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=_DTYPES[mode])


def build_grad_scaler(mode: str, device: torch.device) -> torch.amp.GradScaler:
    """Loss scaler; only active for fp16 (bf16 does not need one)."""
    return torch.amp.GradScaler("cuda", enabled=(mode == "fp16" and amp_enabled(mode, device)))
