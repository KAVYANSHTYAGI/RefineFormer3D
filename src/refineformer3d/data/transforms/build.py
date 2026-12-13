"""Build the training augmentation pipeline from config."""
from ...config import AugmentConfig
from .compose3d import Compose3D
from .random_flip3d import RandomFlip3D
from .random_gamma3d import RandomGamma3D
from .random_intensity3d import RandomIntensity3D
from .random_noise3d import RandomNoise3D
from .random_rotation3d import RandomRotation3D
from .random_spatial3d import RandomSpatial3D


def build_train_transform(cfg: AugmentConfig) -> Compose3D:
    """Flip -> rotate -> noise (the reported recipe), plus optional spatial / gamma / intensity augmentation.

    The optional transforms are off unless their probability in the config is above zero.
    """
    steps = []
    if cfg.spatial_p > 0:
        steps.append(RandomSpatial3D(p=cfg.spatial_p, scale_range=cfg.scale_range, rotate_deg=cfg.rotate_deg,
                                     translate_vox=cfg.translate_vox, elastic_alpha=cfg.elastic_alpha,
                                     elastic_grid=cfg.elastic_grid))
    steps += [RandomFlip3D(p=cfg.flip_p), RandomRotation3D(p=cfg.rotate_p)]
    if cfg.gamma_p > 0:
        steps.append(RandomGamma3D(p=cfg.gamma_p, gamma_range=cfg.gamma_range))
    if cfg.intensity_p > 0:
        steps.append(RandomIntensity3D(p=cfg.intensity_p, scale=cfg.intensity_scale, shift=cfg.intensity_shift))
    steps.append(RandomNoise3D(p=cfg.noise_p, noise_std=cfg.noise_std))
    return Compose3D(steps)
