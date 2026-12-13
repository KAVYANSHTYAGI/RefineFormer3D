"""Training-time augmentation hyper-parameters."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class AugmentConfig:
    # The reported recipe.
    flip_p: float = 0.5
    rotate_p: float = 0.5
    noise_p: float = 0.3
    noise_std: float = 0.01
    # Optional extras, all off (probability 0) by default.
    spatial_p: float = 0.0            # random scale / rotation / translation (/ elastic) resampling
    scale_range: List[float] = field(default_factory=lambda: [0.85, 1.15])
    rotate_deg: float = 15.0
    translate_vox: float = 4.0
    elastic_alpha: float = 0.0        # elastic displacement in voxels; 0 disables
    elastic_grid: int = 4
    gamma_p: float = 0.0              # random gamma per modality
    gamma_range: List[float] = field(default_factory=lambda: [0.7, 1.5])
    intensity_p: float = 0.0          # random contrast / brightness per modality
    intensity_scale: float = 0.1
    intensity_shift: float = 0.1
