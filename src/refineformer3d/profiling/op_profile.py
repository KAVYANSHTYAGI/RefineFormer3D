"""Operator-level profile (and kernel count) from ``torch.profiler``."""
from typing import Callable, Dict, List, Optional

import torch
from torch.profiler import ProfilerActivity, profile


def profile_ops(fn: Callable[[], object], device: torch.device, top: int = 15,
                trace_path: Optional[str] = None) -> Dict[str, object]:
    """Profile one call. Returns ``{"ops": [...], "kernel_launches": int}``.

    ``ops`` are the ``top`` operators by self time (``name, calls, self_ms``; CUDA time on GPU, CPU time otherwise).
    ``kernel_launches`` is the number of CUDA kernels one call launches -- the number to watch for small models,
    which can be limited by launch overhead rather than by arithmetic, and the one fusion (Triton, ``torch.compile``) and
    CUDA graphs reduce. (On a GPU shared with other jobs, latency also includes time spent waiting for them.)
    ``trace_path`` writes a Chrome trace (open in ``chrome://tracing`` or Perfetto).
    """
    cuda = device.type == "cuda"
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    fn()
    if cuda:
        torch.cuda.synchronize(device)
    with profile(activities=activities) as prof:
        fn()
        if cuda:
            torch.cuda.synchronize(device)
    if trace_path:
        prof.export_chrome_trace(trace_path)

    rows: List[Dict[str, object]] = []
    for ev in prof.key_averages():
        self_us = ev.self_device_time_total if cuda else ev.self_cpu_time_total
        if self_us > 0:
            rows.append({"name": ev.key, "calls": ev.count, "self_ms": self_us / 1e3})
    rows.sort(key=lambda r: -r["self_ms"])
    kernels = 0
    if cuda:
        kernels = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    return {"ops": rows[:top], "kernel_launches": kernels}
