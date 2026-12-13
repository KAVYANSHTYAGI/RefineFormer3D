"""Where the time goes, module by module."""
import time
from typing import Callable, Dict, List

import torch
import torch.nn as nn


def time_modules(fn: Callable[[], object], model: nn.Module, device: torch.device, depth: int = 2,
                 repeat: int = 5) -> List[Dict[str, float]]:
    """Inclusive time of every module up to ``depth`` levels below the root, averaged over ``repeat`` calls.

    Uses forward hooks that synchronise CUDA around each module, so it slows the run down and is for attributing
    time, not for measuring latency. Returns rows ``{name, ms, calls, share}`` sorted by time.
    """
    cuda = device.type == "cuda"
    totals: Dict[str, float] = {}
    calls: Dict[str, int] = {}
    starts: Dict[str, float] = {}
    handles = []

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    def make(name):
        def pre(_module, _inputs):
            sync()
            starts[name] = time.perf_counter()

        def post(_module, _inputs, _output):
            sync()
            totals[name] = totals.get(name, 0.0) + (time.perf_counter() - starts[name]) * 1e3
            calls[name] = calls.get(name, 0) + 1
        return pre, post

    for name, module in model.named_modules():
        if name and name.count(".") + 1 <= depth:
            pre, post = make(name)
            handles.append(module.register_forward_pre_hook(pre))
            handles.append(module.register_forward_hook(post))
    try:
        fn()                                                                    # warm-up (not recorded)
        totals.clear(), calls.clear()
        sync()
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn()
        sync()
        wall = (time.perf_counter() - t0) * 1e3 / repeat
    finally:
        for h in handles:
            h.remove()
    rows = [{"name": n, "ms": totals[n] / repeat, "calls": calls[n] // repeat, "share": totals[n] / repeat / wall}
            for n in totals]
    return sorted(rows, key=lambda r: -r["ms"])
