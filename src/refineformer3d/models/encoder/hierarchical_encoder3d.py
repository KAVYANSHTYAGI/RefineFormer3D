"""Four-stage hierarchical window-transformer encoder."""
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..blocks import PatchEmbed3D, TransformerBlock3D


class HierarchicalEncoder3D(nn.Module):
    """Each stage = stride-2 patch embedding + ``depths[i]`` transformer blocks + LayerNorm.

    Blocks alternate between regular and shifted windows. ``attention`` (``window`` | ``linear`` | ``window_linear``)
    selects the token mixer of the stages listed in ``linear_stages``; the other stages keep window attention. During training the blocks are
    gradient-checkpointed to save memory.
    """

    def __init__(self, in_ch: int, embed_dims: Sequence[int], depths: Sequence[int],
                 num_heads: Sequence[int], window_sizes: Sequence[Tuple[int, int, int]],
                 mlp_ratios: Sequence[float], drop_rate: float = 0.0, attn_drop_rate: float = 0.0,
                 drop_path_rate: float = 0.1, ghost: bool = True, antialias: bool = False,
                 attention: str = "window", linear_stages: Sequence[int] = (0, 1, 2, 3),
                 share_projections: bool = True):
        super().__init__()
        dpr = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cur = 0
        self.embeds = nn.ModuleList()
        self.stages = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i, dim in enumerate(embed_dims):
            # Stage 1 reads the raw MRI (a learned overlapping conv); later stages down-sample features, so filter them first.
            self.embeds.append(PatchEmbed3D(in_ch if i == 0 else embed_dims[i - 1], dim, ghost=ghost,
                                            antialias=antialias and i > 0))
            blocks = nn.ModuleList()
            for j in range(depths[i]):
                shift = tuple(s // 2 for s in window_sizes[i]) if j % 2 == 1 else (0, 0, 0)
                mode = attention if i in linear_stages else "window"
                blocks.append(TransformerBlock3D(
                    dim=dim, num_heads=num_heads[i], window_size=tuple(window_sizes[i]),
                    shift_size=shift, mlp_ratio=mlp_ratios[i], drop=drop_rate,
                    attn_drop=attn_drop_rate, drop_path=dpr[cur + j], attention=mode,
                    share_projections=share_projections))
            self.stages.append(blocks)
            self.norms.append(nn.LayerNorm(dim))
            cur += depths[i]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return the four feature maps ``[B, C_i, D_i, H_i, W_i]`` (1/2, 1/4, 1/8, 1/16 scale)."""
        B = x.shape[0]
        features = []
        use_ckpt = self.training and torch.is_grad_enabled()
        for embed, blocks, norm in zip(self.embeds, self.stages, self.norms):
            x, (D, H, W) = embed(x)
            for blk in blocks:
                x = checkpoint(blk, x, D, H, W, use_reentrant=False) if use_ckpt else blk(x, D, H, W)
            x = norm(x).view(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
            features.append(x)
        return features
