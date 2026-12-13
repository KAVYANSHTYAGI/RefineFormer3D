"""Optional refinements: full-resolution path, anti-aliasing, extra augmentation, region loss, EMA, warm-up, post-processing."""
import random

import pytest
import torch

from refineformer3d import RefineFormer3D
from refineformer3d.config import AugmentConfig, LossConfig, OptimConfig
from refineformer3d.data.transforms import (RandomGamma3D, RandomIntensity3D, RandomSpatial3D, build_train_transform)
from refineformer3d.engine import ModelEMA, build_optimizer, build_scheduler
from refineformer3d.losses import RefineFormer3DLoss, RegionDiceLoss
from refineformer3d.models.blocks import BlurPool3D, MaxBlurPool3D
from refineformer3d.postprocess import postprocess_prediction, remove_small_islands, suppress_small_enhancing
from refineformer3d.utils import count_parameters


# ----------------------------------------------------------------------------- model
def test_defaults_are_unchanged_by_the_refinements():
    model = RefineFormer3D()
    assert abs(count_parameters(model) / 1e6 - 2.940) < 0.001
    assert not any("full_res" in k or ".blur" in k for k in model.state_dict())


@pytest.mark.parametrize("kwargs", [dict(full_res_path=True), dict(antialias=True),
                                    dict(full_res_path=True, antialias=True, ghost=False),
                                    dict(full_res_path=True, antialias=True, depths=(2, 2, 2, 2))])
def test_refined_variants_run_train_and_have_gradients_everywhere(kwargs):
    model = RefineFormer3D(**kwargs)
    out = model(torch.randn(2, 4, 32, 32, 32), return_aux=True)
    assert out["main"].shape == (2, 4, 32, 32, 32)
    sum(v.mean() for v in out.values()).backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_full_resolution_path_is_small_and_handles_odd_sizes():
    base, plus = RefineFormer3D(), RefineFormer3D(full_res_path=True)
    assert 0 < count_parameters(plus) - count_parameters(base) < 30000
    assert plus.eval()(torch.randn(1, 4, 33, 40, 47)).shape[2:] == (33, 40, 47)


def test_antialias_adds_no_parameters_or_state():
    assert count_parameters(RefineFormer3D(antialias=True)) == count_parameters(RefineFormer3D())
    assert set(RefineFormer3D(antialias=True).state_dict()) == set(RefineFormer3D().state_dict())


def test_blur_pool_properties():
    pool = BlurPool3D(3, stride=2)
    assert torch.isclose(pool.kernel[0].sum(), torch.tensor(1.0))
    assert list(pool.state_dict()) == []
    assert MaxBlurPool3D(3)(torch.ones(1, 3, 8, 8, 8)).shape == (1, 3, 4, 4, 4)
    assert torch.allclose(MaxBlurPool3D(3)(torch.ones(1, 3, 8, 8, 8)), torch.ones(1, 3, 4, 4, 4))


def test_max_blur_pool_is_more_shift_stable_than_max_pool():
    torch.manual_seed(0)
    x = torch.nn.functional.avg_pool3d(torch.randn(1, 2, 34, 34, 34), 3, 1, 1)
    a, b = x[..., 1:33, 1:33, 1:33], x[..., 2:34, 1:33, 1:33]          # same scene, shifted by one voxel
    plain = torch.nn.MaxPool3d(2, 2)
    blur = MaxBlurPool3D(2)
    gap = lambda f: (f(a) - f(b)).abs().mean() / f(a).abs().mean()
    assert gap(blur) < gap(plain)


# ----------------------------------------------------------------------------- augmentation
def _case(size=24):
    image = torch.randn(4, size, size, size)
    image[:, :3] = 0                                               # zero background slab
    return image, torch.randint(0, 4, (size, size, size))


def test_spatial_identity_parameters_reproduce_the_input():
    image, label = _case()
    t = RandomSpatial3D(p=1.0, scale_range=(1.0, 1.0), rotate_deg=0.0, translate_vox=0.0)
    out_i, out_l = t(image, label)
    assert torch.allclose(out_i, image, atol=1e-4) and torch.equal(out_l, label)


def test_spatial_with_elastic_keeps_shape_dtype_and_label_values():
    random.seed(0)
    image, label = _case()
    out_i, out_l = RandomSpatial3D(p=1.0, elastic_alpha=3.0)(image, label)
    assert out_i.shape == image.shape and out_i.dtype == torch.float32
    assert out_l.shape == label.shape and out_l.dtype == torch.long
    assert set(out_l.unique().tolist()) <= {0, 1, 2, 3} and not torch.allclose(out_i, image)


def test_spatial_p_zero_is_a_noop():
    image, label = _case()
    out_i, out_l = RandomSpatial3D(p=0.0)(image, label)
    assert out_i is image and out_l is label


def test_gamma_and_intensity_keep_background_zero():
    image, label = _case()
    for t in (RandomGamma3D(p=1.0), RandomIntensity3D(p=1.0)):
        out_i, out_l = t(image, label)
        assert (out_i[:, :3] == 0).all() and not torch.allclose(out_i, image) and torch.equal(out_l, label)
        assert torch.isfinite(out_i).all()


def test_builder_adds_optional_steps_only_when_enabled():
    assert len(build_train_transform(AugmentConfig()).transforms) == 3
    cfg = AugmentConfig(spatial_p=0.5, gamma_p=0.5, intensity_p=0.5)
    assert len(build_train_transform(cfg).transforms) == 6


# ----------------------------------------------------------------------------- loss
def test_region_dice_zero_for_perfect_prediction_and_has_gradient():
    target = torch.randint(0, 4, (1, 8, 8, 8))
    perfect = torch.nn.functional.one_hot(target, 4).permute(0, 4, 1, 2, 3).float() * 40
    assert RegionDiceLoss()(perfect, target) < 1e-3
    logits = torch.randn(1, 4, 8, 8, 8, requires_grad=True)
    loss = RegionDiceLoss()(logits, target)
    loss.backward()
    assert 0.0 < loss.item() <= 1.0 and logits.grad.abs().sum() > 0


def test_region_weight_changes_the_total_loss_only_when_enabled():
    logits, target = torch.randn(1, 4, 8, 8, 8), torch.randint(0, 4, (1, 8, 8, 8))
    off = RefineFormer3DLoss(LossConfig())(logits, target)
    on = RefineFormer3DLoss(LossConfig(region_dice_weight=1.0))(logits, target)
    assert on > off


# ----------------------------------------------------------------------------- EMA / scheduler
def test_ema_tracks_the_model_and_round_trips():
    model = torch.nn.Sequential(torch.nn.Conv3d(1, 2, 1), torch.nn.BatchNorm3d(2))
    ema = ModelEMA(model, decay=0.9)
    start = ema.module[0].weight.clone()
    with torch.no_grad():
        model[0].weight.add_(1.0)
        model[1].running_mean.fill_(5.0)
    for _ in range(50):
        ema.update(model)
    moved = (ema.module[0].weight - start).mean().item()
    assert 0.5 < moved <= 1.0                                       # moved most of the way, never overshoots
    assert torch.equal(ema.module[1].running_mean, model[1].running_mean)   # buffers copied
    clone = ModelEMA(model, decay=0.9)
    clone.load_state_dict(ema.state_dict())
    assert torch.equal(clone.module[0].weight, ema.module[0].weight) and clone.updates == ema.updates
    assert not any(p.requires_grad for p in ema.module.parameters())


def test_warmup_then_cosine_schedule():
    opt = build_optimizer(torch.nn.Linear(2, 2), OptimConfig(lr=1e-3, min_lr=1e-6, warmup_epochs=4))
    sched = build_scheduler(opt, OptimConfig(lr=1e-3, min_lr=1e-6, warmup_epochs=4), epochs=20)
    lrs = []
    for _ in range(20):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < 2e-6 and abs(lrs[4] - 1e-3) < 1e-6 and lrs[-1] < 5e-5
    assert all(a < b for a, b in zip(lrs[:4], lrs[1:5]))              # strictly rising during warm-up


def test_warmup_must_be_shorter_than_training():
    with pytest.raises(ValueError):
        build_scheduler(build_optimizer(torch.nn.Linear(2, 2), OptimConfig()), OptimConfig(warmup_epochs=5), epochs=5)


# ----------------------------------------------------------------------------- post-processing
def test_small_enhancing_is_relabelled_but_large_is_kept():
    pred = torch.zeros(10, 10, 10, dtype=torch.long)
    pred[2:6, 2:6, 2:6] = 1
    pred[3, 3, 3] = 3
    pred[4, 4, 4] = 3
    out = suppress_small_enhancing(pred, min_voxels=5)
    assert (out == 3).sum() == 0 and (out == 2).sum() == 2 and (pred == 3).sum() == 2   # input untouched
    big = pred.clone()
    big[2:6, 2:6, 2] = 3
    assert torch.equal(suppress_small_enhancing(big, min_voxels=5), big)
    assert torch.equal(suppress_small_enhancing(pred, min_voxels=0), pred)


def test_islands_below_threshold_are_removed():
    pred = torch.zeros(12, 12, 12, dtype=torch.long)
    pred[1:6, 1:6, 1:6] = 1                                          # 125 voxels
    pred[10, 10, 10] = 2                                             # isolated voxel
    out = remove_small_islands(pred, min_voxels=10)
    assert out[10, 10, 10] == 0 and (out > 0).sum() == 125
    batched = postprocess_prediction(pred[None].repeat(2, 1, 1, 1), island_min_voxels=10)
    assert batched.shape == (2, 12, 12, 12) and (batched[:, 10, 10, 10] == 0).all()
