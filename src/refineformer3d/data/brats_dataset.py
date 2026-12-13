"""Dataset over preprocessed BraTS cases (``<root>/<case>/image.npy`` + ``label.npy``)."""
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import IMAGE_FILE, LABEL_FILE, RAW_ENHANCING_LABEL

# Legacy file names written by older preprocessing scripts are still understood.
_IMAGE_NAMES = (IMAGE_FILE, "img.npy", "images.npy")
_LABEL_NAMES = (LABEL_FILE, "seg.npy", "labels.npy", "mask.npy")

Transform = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


def _first_existing(case_dir: Path, names) -> Optional[Path]:
    for name in names:
        path = case_dir / name
        if path.is_file():
            return path
    return None


class BraTSDataset(Dataset):
    """Loads one case per item as ``(image [C, D, H, W] float32, label [D, H, W] int64)``.

    Arrays are memory-mapped, so constructing the dataset is cheap. Raw label ``4`` is
    remapped to ``3`` so classes are contiguous ``{0, 1, 2, 3}``.
    """

    def __init__(self, root: Union[str, Path], transform: Optional[Transform] = None,
                 expected_channels: int = 4, max_cases: Optional[int] = None):
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"BraTS dataset root not found: {root}")
        self.transform = transform
        self.expected_channels = expected_channels

        self.items: List[Dict[str, Path]] = []
        skipped = []
        for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            image, label = _first_existing(case_dir, _IMAGE_NAMES), _first_existing(case_dir, _LABEL_NAMES)
            if image is None or label is None:
                skipped.append(case_dir.name)
                continue
            self.items.append({"id": case_dir.name, "image": image, "label": label})
        if max_cases is not None:
            self.items = self.items[:max_cases]
        if not self.items:
            raise RuntimeError(f"No usable cases under {root} (skipped {len(skipped)}: {skipped[:5]})")
        self.skipped = skipped

    def __len__(self) -> int:
        return len(self.items)

    def __repr__(self) -> str:
        return f"BraTSDataset(cases={len(self)}, skipped={len(self.skipped)})"

    def case_id(self, idx: int) -> str:
        return self.items[idx]["id"]

    def load_label(self, idx: int) -> np.ndarray:
        """Label volume of case ``idx`` as ``int64`` with class 4 remapped to 3."""
        label = np.array(np.load(self.items[idx]["label"], mmap_mode="r"), dtype=np.int64)
        label[label == RAW_ENHANCING_LABEL] = 3
        return label

    def iter_labels(self) -> Iterator[np.ndarray]:
        """Iterate over all label volumes (used for class-frequency statistics)."""
        for idx in range(len(self)):
            yield self.load_label(idx)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.items[idx]
        image = np.array(np.load(rec["image"], mmap_mode="r"), dtype=np.float32)
        if image.ndim != 4 or image.shape[0] != self.expected_channels:
            raise ValueError(f"{rec['id']}: expected image [{self.expected_channels}, D, H, W], got {image.shape}")
        label = self.load_label(idx)
        if label.shape != image.shape[1:]:
            raise ValueError(f"{rec['id']}: image {image.shape} and label {label.shape} do not match")
        image, label = torch.from_numpy(image), torch.from_numpy(label)
        if self.transform is not None:
            image, label = self.transform(image, label)
        return image, label
