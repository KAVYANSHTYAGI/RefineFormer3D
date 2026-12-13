"""Turn one raw BraTS case (4 NIfTI modalities + label) into training arrays."""
from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np

from .cropping import center_crop_or_pad
from .intensity import zscore_nonzero
from .labels import remap_labels
from .nifti_io import load_ras


class BraTSCasePreprocessor:
    """Raw MSD-style BraTS case -> ``image [4, D, H, W] float32`` and ``label [D, H, W] uint8``.

    Pipeline (identical for every case):
      1. load each modality, reorient to RAS+;
      2. z-score each modality over its non-zero voxels (background left at 0);
      3. centre-crop/pad to ``crop_size`` (default 128^3);
      4. transpose ``[X, Y, Z] -> [Z, Y, X]`` so axes are (D, H, W);
      5. labels: reorient, round, remap class 4 -> 3.

    Raw layout expected under ``raw_root``::

        imagesTr/<case>_0000.nii.gz  (FLAIR)   _0001 (T1)   _0002 (T1ce)   _0003 (T2)
        labelsTr/<case>.nii.gz
    """

    def __init__(self, raw_root: Union[str, Path], crop_size: Sequence[int] = (128, 128, 128),
                 images_dir: str = "imagesTr", labels_dir: str = "labelsTr", num_modalities: int = 4):
        self.raw_root = Path(raw_root)
        self.crop_size = tuple(crop_size)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.num_modalities = num_modalities

    def modality_path(self, case: str, index: int) -> Path:
        return self.raw_root / self.images_dir / f"{case}_{index:04d}.nii.gz"

    def label_path(self, case: str) -> Path:
        return self.raw_root / self.labels_dir / f"{case}.nii.gz"

    def __call__(self, case: str) -> Tuple[np.ndarray, np.ndarray]:
        channels = []
        for index in range(self.num_modalities):
            volume = zscore_nonzero(load_ras(self.modality_path(case, index)))
            channels.append(center_crop_or_pad(volume, self.crop_size))
        image = np.stack(channels, axis=0).transpose(0, 3, 2, 1)

        label = remap_labels(load_ras(self.label_path(case)))
        label = center_crop_or_pad(label, self.crop_size).transpose(2, 1, 0)
        return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(label, dtype=np.uint8)
