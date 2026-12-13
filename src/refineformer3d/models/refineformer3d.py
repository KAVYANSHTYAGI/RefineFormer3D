"""RefineFormer3D: lightweight hierarchical transformer for 3D medical image segmentation."""
from typing import Dict, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .blocks import FullResolutionStem
from .decoder import RefinedDecoderHead3D
from .encoder import HierarchicalEncoder3D
from .functional import pad_to_multiple, required_multiple


class RefineFormer3D(nn.Module):
    """Encoder-decoder with shifted-window attention, GhostConv3D and low-rank Mix-FFN.

    Inputs of any spatial size are accepted: they are zero-padded internally so every
    stage tiles into attention windows, and the logits are cropped back to the input size.

    Args:
        in_channels: number of input MRI modalities (4 for BraTS).
        num_classes: number of output classes.
        ghost: ``True`` -> GhostConv3D model (~2.94M params); ``False`` -> plain Conv3D (~4.88M).
        deep_supervision: if ``True`` and ``return_aux`` is requested, also expose aux logits.
        full_res_path: add a full-resolution detail branch (``full_res_channels`` wide) fused into the last decoder
            stage, so thin structures are not only seen through the stride-2 patch embedding.
        attention: token mixer, interchangeable: ``"window"`` (paper), ``"linear"`` (global linear attention) or
            ``"window_linear"`` (window attention plus a gated global linear branch).
        linear_share_projections: in ``window_linear`` mode the global branch reuses the window attention's
            projections (default) instead of having its own.
        linear_stages: 0-based encoder stages that use ``attention``; the rest keep window attention.
        antialias: low-pass filter before the stride-2 patch embeddings of stages 2-4 (no extra parameters).
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 4, ghost: bool = True,
                 embed_dims: Sequence[int] = (32, 96, 128, 256),
                 depths: Sequence[int] = (1, 1, 1, 1),
                 num_heads: Sequence[int] = (1, 2, 2, 2),
                 window_sizes: Sequence[Tuple[int, int, int]] = ((4, 4, 4), (2, 4, 4), (2, 2, 2), (1, 2, 2)),
                 mlp_ratios: Sequence[float] = (2, 2, 2, 2),
                 decoder_channels: Sequence[int] = (256, 128, 96, 48),
                 drop_rate: float = 0.0, attn_drop_rate: float = 0.0, drop_path_rate: float = 0.1,
                 full_res_path: bool = False, full_res_channels: int = 16, antialias: bool = False,
                 attention: str = "window", linear_stages: Sequence[int] = (0, 1, 2, 3),
                 linear_share_projections: bool = True):
        super().__init__()
        n = len(embed_dims)
        if not (len(depths) == len(num_heads) == len(window_sizes) == len(mlp_ratios) == n == 4):
            raise ValueError("embed_dims, depths, num_heads, window_sizes and mlp_ratios must all have 4 entries")
        self.pad_multiple = required_multiple(window_sizes)
        self.encoder = HierarchicalEncoder3D(
            in_ch=in_channels, embed_dims=embed_dims, depths=depths, num_heads=num_heads,
            window_sizes=window_sizes, mlp_ratios=mlp_ratios, drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate, drop_path_rate=drop_path_rate, ghost=ghost, antialias=antialias,
            attention=attention, linear_stages=tuple(linear_stages),
            share_projections=linear_share_projections)
        self.full_res_stem = FullResolutionStem(in_channels, full_res_channels, ghost=ghost) if full_res_path else None
        self.decoder = RefinedDecoderHead3D(
            encoder_channels=embed_dims, decoder_channels=decoder_channels,
            num_classes=num_classes, ghost=ghost,
            full_res_channels=full_res_channels if full_res_path else 0)

    def forward(self, x: torch.Tensor,
                return_aux: bool = False) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """``[B, C, D, H, W] -> [B, num_classes, D, H, W]`` (or a dict with aux heads)."""
        D, H, W = x.shape[2:]
        padded = pad_to_multiple(x, self.pad_multiple)
        full_res = self.full_res_stem(padded) if self.full_res_stem is not None else None
        out = self.decoder(self.encoder(padded), out_size=padded.shape[2:], full_res=full_res)
        out = {k: v[..., :D, :H, :W] for k, v in out.items()}
        return out if return_aux else out["main"]
