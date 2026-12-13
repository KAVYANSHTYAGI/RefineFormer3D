"""Random scaling / rotation / translation / elastic deformation in a single resampling step."""
import math
import random
from typing import Sequence

import torch
import torch.nn.functional as F


class RandomSpatial3D:
    """With probability ``p`` resample the volume through a random affine map plus optional elastic field.

    The image is resampled trilinearly and the label with nearest neighbour, both with zero padding (background).
    Because ``translate_vox`` may be an odd number of voxels, this augmentation also exposes the network to the
    sub-grid shifts that a stride-2 stem is most sensitive to.

    Args:
        p: probability of applying the transform.
        scale_range: isotropic zoom factor drawn uniformly from this range (>1 zooms in).
        rotate_deg: maximum rotation around each axis in degrees.
        translate_vox: maximum translation along each axis in voxels.
        elastic_alpha: maximum elastic displacement in voxels (0 disables the elastic field).
        elastic_grid: resolution of the random coarse displacement field that is smoothly up-sampled.
    """

    def __init__(self, p: float = 0.3, scale_range: Sequence[float] = (0.85, 1.15), rotate_deg: float = 15.0,
                 translate_vox: float = 4.0, elastic_alpha: float = 0.0, elastic_grid: int = 4):
        self.p = p
        self.scale_range = tuple(scale_range)
        self.rotate_rad = math.radians(rotate_deg)
        self.translate_vox = translate_vox
        self.elastic_alpha = elastic_alpha
        self.elastic_grid = elastic_grid

    def _theta(self, spatial) -> torch.Tensor:
        """Affine matrix ``[1, 3, 4]`` in normalised (x=W, y=H, z=D) coordinates, mapping output -> input."""
        ax, ay, az = (random.uniform(-self.rotate_rad, self.rotate_rad) for _ in range(3))
        cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
        rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
        ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
        rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
        scale = random.uniform(*self.scale_range)
        matrix = (rz @ ry @ rx) / scale                     # zooming in = sampling a smaller input region
        d, h, w = spatial
        shift = torch.tensor([random.uniform(-1, 1) * self.translate_vox * 2.0 / n for n in (w, h, d)])
        return torch.cat([matrix, shift[:, None]], dim=1)[None]

    def _elastic(self, spatial) -> torch.Tensor:
        """Smooth random displacement ``[1, D, H, W, 3]`` in normalised coordinates."""
        d, h, w = spatial
        coarse = torch.randn(1, 3, *(self.elastic_grid,) * 3)
        field = F.interpolate(coarse, size=(d, h, w), mode="trilinear", align_corners=True)
        amp = torch.tensor([self.elastic_alpha * 2.0 / n for n in (w, h, d)]).view(1, 3, 1, 1, 1)
        return (field.clamp(-2, 2) / 2.0 * amp).permute(0, 2, 3, 4, 1)

    def __call__(self, image: torch.Tensor, label: torch.Tensor):
        if random.random() >= self.p:
            return image, label
        spatial = tuple(image.shape[1:])
        grid = F.affine_grid(self._theta(spatial), (1, 1, *spatial), align_corners=False)
        if self.elastic_alpha > 0:
            grid = grid + self._elastic(spatial)
        image = F.grid_sample(image[None].float(), grid, mode="bilinear", padding_mode="zeros",
                              align_corners=False)[0]
        label = F.grid_sample(label[None, None].float(), grid, mode="nearest", padding_mode="zeros",
                              align_corners=False)[0, 0].long()
        return image, label
