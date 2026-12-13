"""Training-time augmentation hyper-parameters."""
from dataclasses import dataclass


@dataclass
class AugmentConfig:
    flip_p: float = 0.5
    rotate_p: float = 0.5
    noise_p: float = 0.3
    noise_std: float = 0.01
