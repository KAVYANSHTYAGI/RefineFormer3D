"""CUDA-graph replay for small networks that are limited by kernel-launch overhead."""
from collections import OrderedDict
from typing import Callable, Tuple

import torch


def _clone(tree):
    if isinstance(tree, torch.Tensor):
        return tree.clone()
    if isinstance(tree, dict):
        return {k: _clone(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_clone(v) for v in tree)
    return tree


class CudaGraphRunner:
    """Capture ``fn(*tensors)`` once per distinct input signature, then replay it with one launch.

    A network with ~1000 small kernels spends most of its time on the CPU launching them; replaying a captured graph
    submits all of them at once. ``fn`` must be a pure function of its tensor arguments with static shapes and no
    host synchronisation. Inputs are copied into the graph's static buffers and the outputs are cloned out, so the
    caller never sees buffers that the next replay overwrites. At most ``max_graphs`` signatures are kept (the least
    recently used is dropped), which bounds the memory when the input size varies.
    """

    def __init__(self, warmup: int = 2, max_graphs: int = 16):
        self.warmup, self.max_graphs = warmup, max_graphs
        self._graphs: "OrderedDict[Tuple, Tuple]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._graphs)

    @torch.inference_mode()        # always capture and replay in one autograd mode (CUDA generator state is per mode)
    def __call__(self, fn: Callable, *tensors: torch.Tensor):
        key = (getattr(fn, "__qualname__", repr(fn)),) + tuple((t.shape, t.dtype, t.device) for t in tensors)
        entry = self._graphs.pop(key, None)
        if entry is None:
            static_in = [t.clone() for t in tensors]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):                           # lazily built caches and autotuning happen here
                for _ in range(self.warmup):
                    fn(*static_in)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = fn(*static_in)
            entry = (graph, static_in, static_out)
            while len(self._graphs) >= self.max_graphs:
                self._graphs.popitem(last=False)
        self._graphs[key] = entry                                    # most recently used last
        graph, static_in, static_out = entry
        for buffer, t in zip(static_in, tensors):
            buffer.copy_(t)
        graph.replay()
        return _clone(static_out)
