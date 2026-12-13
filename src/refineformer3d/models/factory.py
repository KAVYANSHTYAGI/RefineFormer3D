"""Build a model from a :class:`~refineformer3d.config.ModelConfig`."""
from ..config import ModelConfig
from .refineformer3d import RefineFormer3D


def build_model(cfg: ModelConfig) -> RefineFormer3D:
    """Instantiate RefineFormer3D from its config."""
    return RefineFormer3D(
        in_channels=cfg.in_channels, num_classes=cfg.num_classes, ghost=cfg.ghost,
        embed_dims=cfg.embed_dims, depths=cfg.depths, num_heads=cfg.num_heads,
        window_sizes=[tuple(w) for w in cfg.window_sizes], mlp_ratios=cfg.mlp_ratios,
        decoder_channels=cfg.decoder_channels, drop_rate=cfg.drop_rate,
        attn_drop_rate=cfg.attn_drop_rate, drop_path_rate=cfg.drop_path_rate)
