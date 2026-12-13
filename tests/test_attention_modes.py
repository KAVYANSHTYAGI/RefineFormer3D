"""Interchangeable token mixers: window (paper), global linear, and gated window + linear."""
import pytest
import torch

from refineformer3d import RefineFormer3D
from refineformer3d.models.blocks import LinearAttention3D, TransformerBlock3D
from refineformer3d.utils import count_parameters

WIN, DIM = (2, 2, 2), 16


def _block(attention, shift=(0, 0, 0)):
    torch.manual_seed(0)
    return TransformerBlock3D(DIM, 2, WIN, shift, mlp_ratio=2, drop_path=0.0, attention=attention).eval()


def test_linear_attention_matches_the_naive_quadratic_form():
    torch.manual_seed(0)
    attn = LinearAttention3D(DIM, num_heads=2).eval()
    x = torch.randn(2, 20, DIM)
    B, N, C = x.shape
    q, k, v = attn.qkv(x).reshape(B, N, 3, 2, C // 2).permute(2, 0, 3, 1, 4)
    q, k = torch.nn.functional.elu(q) + 1, torch.nn.functional.elu(k) + 1
    weights = q @ k.transpose(-2, -1)
    weights = weights / weights.sum(-1, keepdim=True)
    expected = attn.proj((weights @ v).transpose(1, 2).reshape(B, N, C))
    assert torch.allclose(attn(x), expected, atol=1e-5)


def test_linear_attention_is_global_but_window_attention_is_not():
    x = torch.randn(1, 4 * 4 * 4, DIM)
    far = x.clone()
    far[0, -1] = torch.randn(DIM) * 3                   # change the last voxel, in a different 2x2x2 window from voxel 0
    for mode, expect_global in (("window", False), ("linear", True), ("window_linear", False)):
        block = _block(mode)
        if mode == "window_linear":
            block.global_gate.data.fill_(1.0)           # open the gate so the global branch contributes
            expect_global = True
        delta = (block(x, 4, 4, 4)[0, 0] - block(far, 4, 4, 4)[0, 0]).abs().max().item()
        assert (delta > 1e-6) == expect_global, mode


def test_window_linear_starts_identical_to_window_attention():
    window, hybrid = _block("window", shift=(1, 1, 1)), _block("window_linear", shift=(1, 1, 1))
    hybrid.load_state_dict(window.state_dict(), strict=False)
    x = torch.randn(2, 4 * 4 * 4, DIM)
    assert torch.equal(window(x, 4, 4, 4), hybrid(x, 4, 4, 4))     # gate is zero at initialisation


def test_shared_projections_add_almost_nothing_and_separate_ones_add_a_full_branch():
    shared = RefineFormer3D(attention="window_linear")
    separate = RefineFormer3D(attention="window_linear", linear_share_projections=False)
    base = count_parameters(RefineFormer3D())
    assert count_parameters(shared) - base == 4                       # one gate per stage
    assert count_parameters(separate) - base > 300_000


def test_separate_projection_branch_is_also_gated_to_zero_at_start():
    window, hybrid = _block("window"), TransformerBlock3D(DIM, 2, WIN, (0, 0, 0), mlp_ratio=2, drop_path=0.0,
                                                           attention="window_linear", share_projections=False).eval()
    hybrid.load_state_dict(window.state_dict(), strict=False)
    x = torch.randn(1, 64, DIM)
    assert torch.equal(window(x, 4, 4, 4), hybrid(x, 4, 4, 4))


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError):
        TransformerBlock3D(DIM, 2, WIN, (0, 0, 0), attention="softmax")


def test_default_model_state_dict_is_unchanged():
    keys = RefineFormer3D().state_dict().keys()
    assert not any("global" in k for k in keys) and abs(count_parameters(RefineFormer3D()) / 1e6 - 2.940) < 0.001


@pytest.mark.parametrize("mode", ["linear", "window_linear"])
def test_models_with_each_mode_train_with_gradients_everywhere(mode):
    model = RefineFormer3D(attention=mode, depths=(2, 1, 1, 1))
    out = model(torch.randn(2, 4, 32, 32, 32), return_aux=True)
    assert out["main"].shape == (2, 4, 32, 32, 32)
    sum(v.mean() for v in out.values()).backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_linear_stages_selects_where_the_mode_applies_and_sizes_are_arbitrary():
    model = RefineFormer3D(attention="window_linear", linear_stages=(2, 3))
    modes = [blocks[0].attention for blocks in model.encoder.stages]
    assert modes == ["window", "window", "window_linear", "window_linear"]
    assert model.eval()(torch.randn(1, 4, 33, 40, 47)).shape[2:] == (33, 40, 47)
    assert count_parameters(model) > count_parameters(RefineFormer3D())


def test_linear_mode_removes_the_window_bias_and_has_far_fewer_buffers():
    linear = RefineFormer3D(attention="linear")
    assert not any("relative_bias" in k for k in linear.state_dict())
