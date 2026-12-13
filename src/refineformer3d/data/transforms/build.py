"""Build the training augmentation pipeline from config."""
from ...config import AugmentConfig
from .compose3d import Compose3D
from .random_flip3d import RandomFlip3D
from .random_noise3d import RandomNoise3D
from .random_rotation3d import RandomRotation3D


def build_train_transform(cfg: AugmentConfig) -> Compose3D:
    """Flip -> rotate -> noise, as used for the reported results."""
    return Compose3D([
        RandomFlip3D(p=cfg.flip_p),
        RandomRotation3D(p=cfg.rotate_p),
        RandomNoise3D(p=cfg.noise_p, noise_std=cfg.noise_std),
    ])
