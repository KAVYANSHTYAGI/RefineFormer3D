"""GroupNorm whose group count adapts to narrow layers."""
import torch.nn as nn


def dynamic_group_norm(channels: int, groups: int = 16) -> nn.GroupNorm:
    """``GroupNorm`` with ``min(groups, channels)`` groups."""
    return nn.GroupNorm(num_groups=min(groups, channels), num_channels=channels)
