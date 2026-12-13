"""Low-rank factorised linear layer."""
import torch
import torch.nn as nn


class LowRankLinear(nn.Module):
    """``W ~ B @ A`` with inner rank ``rank``: ``rank * (in + out)`` weights instead of ``in * out``."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))
