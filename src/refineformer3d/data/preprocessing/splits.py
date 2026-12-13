"""Train/validation case lists (the 411 / 73 BraTS-2017 split bundled with SegFormer3D)."""
import csv
from importlib import resources
from pathlib import Path
from typing import List, Optional, Union


def _read_cases(path: Union[str, Path]) -> List[str]:
    with open(path, newline="") as fh:
        return [row["case_name"].strip() for row in csv.DictReader(fh) if row["case_name"].strip()]


def load_split(name: str, csv_path: Optional[Union[str, Path]] = None) -> List[str]:
    """Return case names of ``name`` in {"train", "val"}, from ``csv_path`` or the bundled split."""
    if name not in ("train", "val"):
        raise ValueError("split name must be 'train' or 'val'")
    if csv_path is not None:
        return _read_cases(csv_path)
    resource = resources.files("refineformer3d.data").joinpath("splits").joinpath(f"brats2017_{name}.csv")
    with resources.as_file(resource) as path:
        return _read_cases(path)
