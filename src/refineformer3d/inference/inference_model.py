"""A model wrapped for fast, gradient-free inference."""
import warnings

import torch
import torch.nn as nn

from ..kernels import triton_available
from .cuda_graph_runner import CudaGraphRunner
from .inference_config import InferenceConfig

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


class InferenceModel(nn.Module):
    """Runs ``model`` under ``torch.inference_mode`` with the requested precision, layout, kernels and compilation.

    The weights stay in float32 (precision is applied through autocast, which keeps the normalisations and softmax in
    float32) and the logits are returned in float32. Extra keyword arguments are forwarded to the model.
    """

    def __init__(self, model: nn.Module, config: InferenceConfig):
        super().__init__()
        self.config = config
        self.model = model.eval().requires_grad_(False)
        if config.channels_last:
            self.model.to(memory_format=torch.channels_last_3d)

        fused = [m for m in self.model.modules() if hasattr(m, "use_fused_kernel")]
        if config.fused_kernels and not triton_available():
            warnings.warn("fused_kernels requested but Triton / CUDA is unavailable; using the PyTorch reference path")
        for m in fused:
            m.use_fused_kernel = config.fused_kernels and triton_available()

        self._run = (torch.compile(self.model, mode=config.compile_mode, backend=config.compile_backend)
                     if config.compile else self.model)

        self._graphs = None
        if config.cuda_graphs:
            if not torch.cuda.is_available():
                warnings.warn("cuda_graphs requested but CUDA is unavailable; running eagerly")
            else:
                self._graphs = CudaGraphRunner()
                if hasattr(self.model, "body_executor"):            # models with a data-dependent front end (e.g. LightMedSeg)
                    self.model.body_executor = self._graphs        # graph only their static-shape body

    @torch.inference_mode()
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.config.channels_last:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        whole_graph = self._graphs is not None and not hasattr(self.model, "body_executor") and not kwargs
        run = (lambda t: self._graphs(self._run, t)) if whole_graph else (lambda t: self._run(t, **kwargs))  # noqa: E731
        if self.config.precision == "fp32":
            return run(x)
        # autocast's weight-cast cache must stay off while a CUDA graph is captured
        with torch.autocast(device_type=x.device.type, dtype=_DTYPES[self.config.precision],
                            cache_enabled=self._graphs is None):
            out = run(x)
        return out.float()
