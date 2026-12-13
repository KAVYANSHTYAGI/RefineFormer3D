"""Device selection."""
import torch


def resolve_device(requested: str = "cuda") -> torch.device:
    """Return the requested device, falling back to CPU when CUDA is unavailable."""
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)
