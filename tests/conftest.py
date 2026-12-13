"""Shared fixtures: a tiny synthetic raw BraTS dataset in MSD layout (no real patient data)."""
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

RAW_SHAPE = (50, 54, 40)  # X, Y, Z -- smaller than real BraTS to keep tests fast


def make_raw_case(raw_root: Path, case: str, seed: int, raw_labels=(0, 1, 2, 3)) -> None:
    """Write ``imagesTr/<case>_000{0..3}.nii.gz`` and ``labelsTr/<case>.nii.gz``."""
    rng = np.random.default_rng(seed)
    (raw_root / "imagesTr").mkdir(parents=True, exist_ok=True)
    (raw_root / "labelsTr").mkdir(parents=True, exist_ok=True)
    brain = np.zeros(RAW_SHAPE, dtype=bool)
    brain[8:42, 8:46, 6:34] = True
    for m in range(4):
        vol = np.where(brain, rng.uniform(50, 400, RAW_SHAPE), 0).astype(np.float32)
        nib.save(nib.Nifti1Image(vol, np.eye(4)), str(raw_root / "imagesTr" / f"{case}_{m:04d}.nii.gz"))
    label = np.zeros(RAW_SHAPE, dtype=np.uint8)
    label[18:26, 20:30, 12:22] = raw_labels[1]
    label[20:24, 22:27, 14:19] = raw_labels[2]
    label[21:23, 23:25, 15:17] = raw_labels[3]
    nib.save(nib.Nifti1Image(label, np.eye(4)), str(raw_root / "labelsTr" / f"{case}.nii.gz"))


@pytest.fixture(scope="session")
def raw_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("raw_brats")
    for i, case in enumerate(["CASE_001", "CASE_002", "CASE_003", "CASE_004"]):
        make_raw_case(root, case, seed=i, raw_labels=(0, 1, 2, 4) if i == 3 else (0, 1, 2, 3))
    return root


@pytest.fixture(scope="session")
def processed_root(raw_root, tmp_path_factory) -> Path:
    """Preprocessed ``train_npy`` / ``val_npy`` folders at a tiny 32^3 crop."""
    from refineformer3d.data.preprocessing import preprocess_split

    out = tmp_path_factory.mktemp("processed")
    preprocess_split(raw_root, ["CASE_001", "CASE_002", "CASE_003"], out / "train_npy", crop_size=(32, 32, 32), workers=1)
    preprocess_split(raw_root, ["CASE_004"], out / "val_npy", crop_size=(32, 32, 32), workers=1)
    return out
