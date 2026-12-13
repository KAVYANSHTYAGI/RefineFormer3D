"""Compare inference configurations on the same input."""
import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from ..inference import InferenceConfig, prepare_for_inference
from ..kernels import triton_available
from .latency import LatencyStats, measure_latency
from .memory import peak_memory_mb
from .op_profile import profile_ops


@dataclass
class SweepRow:
    label: str
    latency: Optional[LatencyStats] = None      # None when the configuration failed
    speedup: float = 0.0                        # median latency of the first row / this row
    peak_mb: Optional[float] = None
    kernel_launches: Optional[int] = None       # CUDA kernels per forward pass (None on CPU)
    max_abs_diff: float = 0.0                   # largest logit difference to the first row
    agreement: float = 0.0                      # share of voxels with the same predicted class as the first row
    error: Optional[str] = None                 # why it failed (typically an out-of-memory error)


def default_configs(device: torch.device, compile: bool = False) -> List[InferenceConfig]:
    """The usual ladder: fp32 reference, then layout, fused kernels and half precision stacked on top."""
    cuda = device.type == "cuda"
    half = "fp16" if cuda else "bf16"
    configs = [InferenceConfig(),
               InferenceConfig(channels_last=True)]
    if cuda and triton_available():
        configs.append(InferenceConfig(fused_kernels=True))
    configs.append(InferenceConfig(precision=half))
    configs.append(InferenceConfig(precision=half, channels_last=True))
    if cuda and triton_available():
        configs.append(InferenceConfig(precision=half, channels_last=True, fused_kernels=True))
    if cuda:
        configs.append(InferenceConfig(cuda_graphs=True))
        configs.append(InferenceConfig(precision=half, channels_last=True, fused_kernels=triton_available(),
                                       cuda_graphs=True))
    if compile:
        configs.append(InferenceConfig(precision=half, channels_last=True, fused_kernels=cuda and triton_available(),
                                       compile=True))
    return configs


@torch.no_grad()
def run_sweep(model: nn.Module, x: torch.Tensor, configs: Sequence[InferenceConfig], warmup: int = 3,
              repeat: int = 10, forward_kwargs: Optional[Dict[str, object]] = None) -> List[SweepRow]:
    """Run every configuration on a fresh copy of ``model``; the first configuration is the reference."""
    device = x.device
    kwargs = forward_kwargs or {}
    rows: List[SweepRow] = []
    reference_logits, reference_ms = None, None
    for config in configs:
        try:
            wrapped = prepare_for_inference(copy.deepcopy(model).to(device), config)
            call = lambda: wrapped(x, **kwargs)                                 # noqa: E731
            logits = call().float()
            stats = measure_latency(call, device, warmup, repeat)
            if reference_logits is None:
                reference_logits, reference_ms = logits, stats.median_ms
            ops = profile_ops(call, device, top=1)
            rows.append(SweepRow(
                label=config.label(), latency=stats, speedup=reference_ms / stats.median_ms,
                peak_mb=peak_memory_mb(call, device),
                kernel_launches=ops["kernel_launches"] if device.type == "cuda" else None,
                max_abs_diff=(logits - reference_logits).abs().max().item(),
                agreement=(logits.argmax(1) == reference_logits.argmax(1)).float().mean().item()))
        except (RuntimeError, MemoryError) as error:                            # e.g. a cuDNN algorithm that needs GBs
            rows.append(SweepRow(label=config.label(), error=str(error).splitlines()[0][:80]))
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return rows
