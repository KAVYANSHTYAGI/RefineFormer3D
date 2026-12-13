"""Preprocess a whole split in parallel and write ``<out>/<case>/{image,label}.npy``."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from tqdm import tqdm

from ..constants import IMAGE_FILE, LABEL_FILE, MODALITIES
from .case_preprocessor import BraTSCasePreprocessor


def _process_one(job: tuple) -> Tuple[str, Optional[str]]:
    """Preprocess one case. Returns ``(case, error_message_or_None)``; never raises."""
    raw_root, crop_size, case, out_dir, overwrite = job
    try:
        case_dir = Path(out_dir) / case
        if not overwrite and (case_dir / IMAGE_FILE).is_file() and (case_dir / LABEL_FILE).is_file():
            return case, None
        image, label = BraTSCasePreprocessor(raw_root, crop_size)(case)
        case_dir.mkdir(parents=True, exist_ok=True)
        np.save(case_dir / IMAGE_FILE, image)
        np.save(case_dir / LABEL_FILE, label)
        return case, None
    except Exception as exc:  # report and continue with the remaining cases
        return case, f"{type(exc).__name__}: {exc}"


def preprocess_split(raw_root: Union[str, Path], cases: Sequence[str], out_dir: Union[str, Path],
                     crop_size: Sequence[int] = (128, 128, 128), workers: int = 4,
                     overwrite: bool = False) -> Dict[str, List[str]]:
    """Preprocess ``cases`` into ``out_dir``. Returns ``{"ok": [...], "failed": [...]}``.

    A failing case is recorded (with its error) and skipped; it does not abort the run.
    Existing outputs are kept unless ``overwrite`` is set, so an interrupted run can resume.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(raw_root), tuple(crop_size), c, str(out_dir), overwrite) for c in cases]

    results: List[Tuple[str, Optional[str]]] = []
    desc = f"preprocess {out_dir.name}"
    if workers <= 1:
        results = [_process_one(job) for job in tqdm(jobs, desc=desc)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_process_one, job) for job in jobs]
            results = [f.result() for f in tqdm(as_completed(futures), total=len(futures), desc=desc)]

    ok = [case for case, err in results if err is None]
    failed = [f"{case}: {err}" for case, err in results if err is not None]
    (out_dir / "preprocess_manifest.json").write_text(json.dumps({
        "raw_root": str(raw_root), "crop_size": list(crop_size), "modalities": list(MODALITIES),
        "normalisation": "z-score over non-zero voxels, background = 0", "orientation": "RAS+",
        "axes": "(D, H, W) = (Z, Y, X)", "label_map": {"4": 3},
        "num_ok": len(ok), "num_failed": len(failed), "failed": failed,
    }, indent=2))
    return {"ok": sorted(ok), "failed": sorted(failed)}
