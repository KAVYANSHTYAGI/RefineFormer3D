"""Model hyper-parameters."""
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelConfig:
    """Architecture of RefineFormer3D.

    Defaults reproduce the 2.94M-parameter GhostConv3D model of the paper.
    Set ``ghost=False`` for the 4.88M-parameter plain-Conv3D variant.
    """

    in_channels: int = 4
    num_classes: int = 4
    ghost: bool = True
    embed_dims: List[int] = field(default_factory=lambda: [32, 96, 128, 256])
    depths: List[int] = field(default_factory=lambda: [1, 1, 1, 1])
    num_heads: List[int] = field(default_factory=lambda: [1, 2, 2, 2])
    window_sizes: List[Tuple[int, int, int]] = field(
        default_factory=lambda: [(4, 4, 4), (2, 4, 4), (2, 2, 2), (1, 2, 2)]
    )
    mlp_ratios: List[float] = field(default_factory=lambda: [2, 2, 2, 2])
    decoder_channels: List[int] = field(default_factory=lambda: [256, 128, 96, 48])
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    deep_supervision: bool = False

    # Optional refinements (all off by default, so the defaults reproduce the paper model exactly).
    full_res_path: bool = False       # full-resolution detail branch fused into the last decoder stage
    full_res_channels: int = 16       # width of that branch
    antialias: bool = False           # low-pass filter before the stride-2 patch embeddings of stages 2-4
    attention: str = "window"         # "window" (paper) | "linear" (global linear attention) | "window_linear" (both, gated)
    linear_stages: List[int] = field(default_factory=lambda: [0, 1, 2, 3])   # stages that use `attention`
    linear_share_projections: bool = True   # window_linear: reuse the window attention's q/k/v/out projections
