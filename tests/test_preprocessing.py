import json

import numpy as np
import pytest

from refineformer3d.data.preprocessing import (BraTSCasePreprocessor, center_crop_or_pad, load_split,
                                               preprocess_split, remap_labels, zscore_nonzero)


def test_bundled_splits_match_paper():
    train, val = load_split("train"), load_split("val")
    assert (len(train), len(val)) == (411, 73)
    assert not set(train) & set(val)


def test_center_crop_matches_segformer_brats_window():
    vol = np.arange(240 * 240 * 155, dtype=np.float32).reshape(240, 240, 155)
    assert np.array_equal(center_crop_or_pad(vol, (128, 128, 128)), vol[56:184, 56:184, 13:141])


def test_crop_or_pad_to_target_shape_only_touches_spatial_axes():
    out = center_crop_or_pad(np.ones((4, 10, 50, 7)), (16, 16, 16))
    assert out.shape == (4, 16, 16, 16)
    assert out.sum() == 4 * 10 * 16 * 7


def test_zscore_uses_nonzero_voxels_and_keeps_background_zero():
    vol = np.zeros((10, 10, 10), np.float32); vol[2:8, 2:8, 2:8] = np.random.default_rng(0).uniform(10, 90, (6, 6, 6))
    out = zscore_nonzero(vol)
    inside = out[vol != 0]
    assert abs(inside.mean()) < 1e-4 and abs(inside.std() - 1) < 1e-3
    assert (out[vol == 0] == 0).all()
    assert (zscore_nonzero(np.zeros((4, 4, 4), np.float32)) == 0).all()


def test_remap_labels():
    out = remap_labels(np.array([0, 1, 2, 4], dtype=np.float32))
    assert out.tolist() == [0, 1, 2, 3] and out.dtype == np.uint8
    with pytest.raises(ValueError):
        remap_labels(np.array([0, 7]))


def test_case_preprocessor_shapes_axes_and_label_alignment(raw_root):
    pre = BraTSCasePreprocessor(raw_root, crop_size=(32, 32, 32))
    image, label = pre("CASE_001")
    assert image.shape == (4, 32, 32, 32) and image.dtype == np.float32
    assert label.shape == (32, 32, 32) and label.dtype == np.uint8
    assert set(np.unique(label)) <= {0, 1, 2, 3}

    # Axis order: raw (X,Y,Z) -> processed (Z,Y,X) after a centre crop. Check against the raw label.
    import nibabel as nib
    raw = np.asarray(nib.load(str(pre.label_path("CASE_001"))).dataobj)
    expected = center_crop_or_pad(raw, (32, 32, 32)).transpose(2, 1, 0)
    assert np.array_equal(label, expected)
    # Background is exactly zero where the raw modality is zero.
    raw_img = np.asarray(nib.load(str(pre.modality_path("CASE_001", 0))).dataobj)
    expected_bg = center_crop_or_pad(raw_img, (32, 32, 32)).transpose(2, 1, 0) == 0
    assert (image[0][expected_bg] == 0).all()


def test_raw_label_4_becomes_3(raw_root):
    _, label = BraTSCasePreprocessor(raw_root, crop_size=(32, 32, 32))("CASE_004")
    assert 3 in np.unique(label) and 4 not in np.unique(label)


def test_preprocess_split_writes_files_and_reports_failures(raw_root, tmp_path):
    report = preprocess_split(raw_root, ["CASE_001", "MISSING_CASE"], tmp_path / "out", (32, 32, 32), workers=1)
    assert report["ok"] == ["CASE_001"] and len(report["failed"]) == 1
    assert (tmp_path / "out" / "CASE_001" / "image.npy").is_file()
    manifest = json.loads((tmp_path / "out" / "preprocess_manifest.json").read_text())
    assert manifest["num_ok"] == 1 and manifest["num_failed"] == 1


def test_preprocess_is_resumable_and_parallel_safe(raw_root, tmp_path):
    out = tmp_path / "out"
    preprocess_split(raw_root, ["CASE_001", "CASE_002"], out, (32, 32, 32), workers=2)
    stamp = (out / "CASE_001" / "image.npy").stat().st_mtime_ns
    preprocess_split(raw_root, ["CASE_001", "CASE_002"], out, (32, 32, 32), workers=2)
    assert (out / "CASE_001" / "image.npy").stat().st_mtime_ns == stamp
