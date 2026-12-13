import pytest
import torch

from refineformer3d.config import load_config
from refineformer3d.data import BraTSDataset


def test_dataset_items(processed_root):
    ds = BraTSDataset(processed_root / "train_npy")
    assert len(ds) == 3
    image, label = ds[0]
    assert image.shape == (4, 32, 32, 32) and image.dtype == torch.float32
    assert label.shape == (32, 32, 32) and label.dtype == torch.long
    assert int(label.max()) <= 3


def test_dataset_rejects_wrong_channel_count(processed_root):
    with pytest.raises(ValueError):
        BraTSDataset(processed_root / "train_npy", expected_channels=1)[0]


def test_dataset_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        BraTSDataset(tmp_path / "nope")


def test_dataset_empty_root(tmp_path):
    with pytest.raises(RuntimeError):
        BraTSDataset(tmp_path)


def test_config_overrides_and_unknown_keys():
    cfg = load_config(None, ["train.epochs=7", "model.ghost=false", "optim.betas=[0.8,0.9]"])
    assert cfg.train.epochs == 7 and cfg.model.ghost is False and cfg.optim.betas == (0.8, 0.9)
    with pytest.raises(KeyError):
        load_config(None, ["train.not_a_key=1"])
    with pytest.raises(ValueError):
        load_config(None, ["bad-override"])
