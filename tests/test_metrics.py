import numpy as np
import torch

from refineformer3d.metrics import dice_score, evaluate_case, hd95, iou_score, region_mask


def test_dice_and_iou_identity_and_disjoint():
    a = torch.zeros(8, 8, 8, dtype=torch.bool); a[:4] = True
    b = ~a
    assert dice_score(a, a) > 0.999 and iou_score(a, a) > 0.999
    assert dice_score(a, b) < 1e-3 and iou_score(a, b) < 1e-3


def test_empty_vs_empty_scores_one():
    z = torch.zeros(4, 4, 4, dtype=torch.bool)
    assert dice_score(z, z) == 1.0


def test_regions():
    vol = torch.tensor([0, 1, 2, 3])
    assert region_mask(vol, "WT").tolist() == [False, True, True, True]
    assert region_mask(vol, "TC").tolist() == [False, False, True, True]
    assert region_mask(vol, "ET").tolist() == [False, False, False, True]


def test_hd95_known_shift():
    a = np.zeros((20, 20, 20), bool); a[5:10, 5:10, 5:10] = True
    b = np.roll(a, 3, axis=0)
    assert hd95(a, a) == 0.0
    assert 2.0 <= hd95(a, b) <= 4.0
    assert np.isnan(hd95(a, np.zeros_like(a)))
    assert hd95(np.zeros_like(a), np.zeros_like(a)) == 0.0


def test_evaluate_case_perfect():
    label = torch.randint(0, 4, (10, 10, 10))
    res = evaluate_case(label, label, with_hd95=True)
    assert set(res) == {"WT", "TC", "ET"}
    assert all(res[r]["dice"] > 0.999 and res[r]["hd95"] == 0.0 for r in res)
