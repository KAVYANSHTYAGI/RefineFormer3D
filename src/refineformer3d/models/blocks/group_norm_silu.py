"""GroupNorm followed by SiLU, with a fused inference kernel."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...kernels import fused_group_norm_silu, triton_available


class GroupNormSiLU(nn.GroupNorm):
    """``SiLU(GroupNorm(x))``. Same parameters (and state-dict keys) as ``nn.GroupNorm``; the activation is folded in.

    With ``use_fused_kernel`` (set by :func:`refineformer3d.inference.prepare_for_inference`) and no autograd, CUDA tensors go
    through one Triton kernel pair: a statistics pass and a normalise-affine-SiLU pass, in the tensor's own dtype.
    """

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__(num_groups, num_channels, eps=eps, affine=affine)
        self.use_fused_kernel = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fused_kernel and not torch.is_grad_enabled() and x.is_cuda and self.affine and triton_available():
            return fused_group_norm_silu(x, self.weight, self.bias, self.num_groups, self.eps)
        return F.silu(super().forward(x))
