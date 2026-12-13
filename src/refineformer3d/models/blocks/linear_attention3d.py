"""Global multi-head linear attention over all voxels."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_attention_mix(qkv: torch.Tensor, num_heads: int, eps: float = 1e-6) -> torch.Tensor:
    """Kernelised linear attention on a packed ``qkv`` tensor ``[B, N, 3C]``; returns the merged heads ``[B, N, C]``.

    ``Attn(Q, K, V) = phi(Q) (phi(K)^T V) / (phi(Q) sum_n phi(K_n))`` with ``phi(x) = elu(x) + 1`` (Katharopoulos et
    al., 2020). The ``d x d`` summary ``phi(K)^T V`` is shared by every query, so the cost is ``O(N d^2)`` rather than
    ``O(N^2 d)``. The arithmetic runs in float32 so it stays stable under fp16 / bf16 autocast.
    """
    B, N, three_c = qkv.shape
    C = three_c // 3
    q, k, v = qkv.reshape(B, N, 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)     # each [B, h, N, d]
    with torch.autocast(device_type=qkv.device.type, enabled=False):
        q, k, v = F.elu(q.float()) + 1.0, F.elu(k.float()) + 1.0, v.float()
        kv = torch.einsum("bhnd,bhne->bhde", k, v)
        norm = torch.einsum("bhnd,bhd->bhn", q, k.sum(dim=2)).clamp_min(eps)
        out = torch.einsum("bhnd,bhde->bhne", q, kv) / norm.unsqueeze(-1)
    return out.to(qkv.dtype).transpose(1, 2).reshape(B, N, C)


class LinearAttention3D(nn.Module):
    """Linear attention in which *every* voxel attends to the whole volume.

    Even at the 1/2-resolution stage (hundreds of thousands of tokens) the cost stays linear in the number of tokens.
    There is no relative-position bias; positional information comes from the depth-wise conv of the patch embedding.
    """

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True, proj_drop: float = 0.0, eps: float = 1e-6):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads, self.eps = num_heads, eps
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``[B, N, C]`` tokens -> ``[B, N, C]``."""
        return self.proj_drop(self.proj(linear_attention_mix(self.qkv(x), self.num_heads, self.eps)))
