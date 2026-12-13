"""Validation: loss and WT / TC / ET Dice, one full volume at a time."""
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.constants import CLASS_NAMES, REGIONS
from ..metrics import dice_score, region_mask


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Dict[str, object]:
    """Evaluate on ``loader`` (full precision). Returns loss, region Dice, per-class Dice and accuracy.

    Dice is computed per case and then averaged, so cases without a region (e.g. no ET)
    contribute a score of 1 when correctly predicted empty -- the same convention as the
    reported results.
    """
    model.eval()
    loss_sum, n_cases, correct, voxels = 0.0, 0, 0, 0
    region_dice = {r: [] for r in REGIONS}
    class_dice = {c: [] for c in CLASS_NAMES if c != 0}

    for images, labels in tqdm(loader, desc="val", leave=False):
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)
        for i in range(images.size(0)):
            logits = model(images[i:i + 1])
            label = labels[i:i + 1]
            loss_sum += criterion(logits, label).item()
            pred = logits.argmax(dim=1)
            correct += (pred == label).sum().item()
            voxels += pred.numel()
            for r in REGIONS:
                region_dice[r].append(dice_score(region_mask(pred, r), region_mask(label, r)).item())
            for c in class_dice:
                class_dice[c].append(dice_score(pred == c, label == c).item())
            n_cases += 1

    result = {
        "loss": loss_sum / max(n_cases, 1),
        "accuracy": correct / max(voxels, 1),
        "per_class": {CLASS_NAMES[c]: float(np.mean(v)) for c, v in class_dice.items()},
    }
    result.update({r.lower(): float(np.mean(v)) for r, v in region_dice.items()})
    result["mean_dice"] = float(np.mean([result["wt"], result["tc"], result["et"]]))
    return result
