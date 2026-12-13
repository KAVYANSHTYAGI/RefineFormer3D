"""Apply the optional post-processing steps in order."""
import torch

from .remove_small_islands import remove_small_islands
from .suppress_small_enhancing import suppress_small_enhancing


def postprocess_prediction(pred: torch.Tensor, island_min_voxels: int = 0, et_min_voxels: int = 0) -> torch.Tensor:
    """Remove small tumour islands, then suppress a tiny enhancing-tumour prediction. Zero disables a step."""
    pred = remove_small_islands(pred, island_min_voxels)
    return suppress_small_enhancing(pred, et_min_voxels)
