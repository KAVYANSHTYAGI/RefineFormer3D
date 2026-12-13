import numpy as np
import torch

from refineformer3d.config import LossConfig
from refineformer3d.losses import (DiceLoss, FocalTverskyLoss, RefineFormer3DLoss, class_weights_from_counts,
                                   compute_class_weights, smoothness_loss)


def _perfect_logits(labels, num_classes=4, scale=30.0):
    onehot = torch.nn.functional.one_hot(labels, num_classes).permute(0, 4, 1, 2, 3).float()
    return onehot * scale


def test_dice_zero_for_perfect_prediction():
    labels = torch.randint(0, 4, (1, 8, 8, 8))
    assert DiceLoss(class_weights=torch.ones(4))(_perfect_logits(labels), labels) < 1e-3


def test_tversky_small_for_perfect_prediction():
    labels = torch.randint(0, 4, (1, 8, 8, 8))
    assert FocalTverskyLoss()(_perfect_logits(labels), labels) < 1e-2


def test_smoothness_zero_for_constant_prediction():
    assert smoothness_loss(torch.zeros(1, 4, 6, 6, 6)).item() == 0.0


def test_class_weights_inverse_frequency():
    w = class_weights_from_counts([900, 50, 30, 20])
    assert torch.isclose(w.sum(), torch.tensor(4.0), atol=1e-4)
    assert w[0] < w[3]


def test_compute_class_weights_from_volumes():
    vols = [np.array([0, 0, 0, 1]).reshape(1, 1, 4), np.array([0, 2, 3, 3]).reshape(1, 1, 4)]
    w = compute_class_weights(vols, 4)
    assert w.shape == (4,) and w[0] < w[1]


def test_compound_loss_backward_and_aux():
    labels = torch.randint(0, 4, (2, 8, 8, 8))
    logits = torch.randn(2, 4, 8, 8, 8, requires_grad=True)
    crit = RefineFormer3DLoss(LossConfig(), class_weights=torch.ones(4))
    plain = crit(logits, labels)
    plain.backward()
    assert logits.grad is not None
    with_aux = crit({"main": logits, "aux2": torch.randn(2, 4, 8, 8, 8), "aux3": torch.randn(2, 4, 8, 8, 8)}, labels)
    assert with_aux > plain.detach()
