import random

import torch

from refineformer3d.config import AugmentConfig
from refineformer3d.data.transforms import (Compose3D, RandomFlip3D, RandomNoise3D, RandomRotation3D,
                                            build_train_transform)


def _pair():
    return torch.randn(4, 16, 16, 16), torch.randint(0, 4, (16, 16, 16))


def test_flip_and_rotation_keep_image_label_aligned():
    random.seed(0)
    img, lbl = _pair()
    img[0] = lbl.float()  # channel 0 mirrors the label so alignment is checkable
    for t in (RandomFlip3D(p=1.0), RandomRotation3D(p=1.0), Compose3D([RandomFlip3D(1.0), RandomRotation3D(1.0)])):
        i2, l2 = t(img.clone(), lbl.clone())
        assert torch.equal(i2[0], l2.float())
        assert i2.shape == img.shape and l2.shape == lbl.shape


def test_rotation_skips_non_cubic_instead_of_changing_shape():
    img, lbl = torch.randn(4, 8, 12, 16), torch.randint(0, 4, (8, 12, 16))
    i2, l2 = RandomRotation3D(p=1.0)(img, lbl)
    assert i2.shape == img.shape and l2.shape == lbl.shape


def test_noise_changes_image_not_label():
    img, lbl = _pair()
    i2, l2 = RandomNoise3D(p=1.0, noise_std=0.1)(img.clone(), lbl.clone())
    assert not torch.equal(i2, img) and torch.equal(l2, lbl)


def test_build_train_transform_runs():
    img, lbl = _pair()
    i2, l2 = build_train_transform(AugmentConfig())(img, lbl)
    assert i2.shape == img.shape
