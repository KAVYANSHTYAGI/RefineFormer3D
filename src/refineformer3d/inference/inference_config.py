"""Inference-time switches."""
from dataclasses import dataclass


@dataclass
class InferenceConfig:
    """How to run a trained model fast.

    Attributes:
        precision: ``"fp32"``, ``"bf16"`` or ``"fp16"`` (autocast; the model keeps its fp32 weights).
        channels_last: ``channels_last_3d`` memory layout (usually faster cuDNN 3D convolutions).
        fused_kernels: replace op chains by the fused Triton kernels where the model has one (CUDA + Triton only).
        cuda_graphs: replay the network as a captured CUDA graph (CUDA only; removes the kernel-launch overhead that
            limits small networks at batch size 1; one graph is captured per input size).
        compile: wrap the model in ``torch.compile``.
        compile_mode: ``torch.compile`` mode (``"default"``, ``"max-autotune"``, ``"reduce-overhead"``).
        compile_backend: ``torch.compile`` backend (``"inductor"``; ``"eager"`` only checks the wiring).
    """

    precision: str = "fp32"
    channels_last: bool = False
    fused_kernels: bool = False
    cuda_graphs: bool = False
    compile: bool = False
    compile_mode: str = "default"
    compile_backend: str = "inductor"

    def __post_init__(self):
        if self.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError(f"precision must be 'fp32', 'bf16' or 'fp16', got '{self.precision}'")

    def label(self) -> str:
        parts = [self.precision]
        parts += [name for name, on in (("channels_last", self.channels_last), ("fused", self.fused_kernels),
                                        ("graphs", self.cuda_graphs), ("compile", self.compile)) if on]
        return "+".join(parts)
