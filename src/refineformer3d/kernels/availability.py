"""Whether the fused Triton kernels can run."""
import torch

try:  # Triton ships with the CUDA builds of PyTorch on Linux; it is optional everywhere else.
    import triton  # noqa: F401
    import triton.language  # noqa: F401
    _TRITON = True
except Exception:  # pragma: no cover - depends on the installation
    _TRITON = False


def triton_available() -> bool:
    """``True`` when Triton is importable and a CUDA device is present."""
    return _TRITON and torch.cuda.is_available()
