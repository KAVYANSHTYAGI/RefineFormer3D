"""Wall-clock latency with correct GPU timing."""
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List

import torch


@dataclass
class LatencyStats:
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    std_ms: float
    runs: int

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def measure_latency(fn: Callable[[], object], device: torch.device, warmup: int = 5, repeat: int = 20) -> LatencyStats:
    """Time ``fn()``: ``warmup`` untimed calls (compilation, cuDNN autotuning, caches), then ``repeat`` timed calls.

    On CUDA every call is bracketed by events and synchronised, so asynchronous kernel launches are not mistaken for
    speed. Median and p95 are the numbers to compare: a shared or busy machine inflates the tail, not the minimum.
    """
    cuda = device.type == "cuda"
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize(device)
    times: List[float] = []
    for _ in range(repeat):
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize(device)
            times.append(start.elapsed_time(end))
        else:
            t = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    return LatencyStats(mean_ms=statistics.fmean(times), median_ms=statistics.median(times),
                        p95_ms=times[min(len(times) - 1, int(round(0.95 * (len(times) - 1))))], min_ms=times[0],
                        std_ms=statistics.pstdev(times), runs=len(times))
