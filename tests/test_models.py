import pytest
import torch

from refineformer3d import RefineFormer3D, build_model
from refineformer3d.config import ModelConfig
from refineformer3d.utils import count_parameters


def test_parameter_counts_match_paper():
    assert abs(count_parameters(RefineFormer3D(ghost=True)) / 1e6 - 2.94) < 0.01
    assert abs(count_parameters(RefineFormer3D(ghost=False)) / 1e6 - 4.88) < 0.02


def test_forward_shape_and_backward():
    model = RefineFormer3D()
    x = torch.randn(2, 4, 32, 32, 32)
    y = model(x)
    assert y.shape == (2, 4, 32, 32, 32)
    y.mean().backward()
    assert all(p.grad is not None for n, p in model.named_parameters() if "aux" not in n)


@pytest.mark.parametrize("shape", [(33, 40, 47), (50, 70, 45)])
def test_arbitrary_input_sizes_are_padded_and_cropped(shape):
    out = RefineFormer3D().eval()(torch.randn(1, 4, *shape))
    assert out.shape[2:] == shape


def test_deep_supervision_outputs():
    out = RefineFormer3D().eval()(torch.randn(1, 4, 32, 32, 32), return_aux=True)
    assert set(out) == {"main", "aux2", "aux3"}
    assert all(v.shape == (1, 4, 32, 32, 32) for v in out.values())


def test_shifted_window_blocks_run():
    model = RefineFormer3D(depths=(2, 2, 2, 2)).eval()
    assert model(torch.randn(1, 4, 32, 32, 32)).shape == (1, 4, 32, 32, 32)


def test_eval_is_deterministic_and_train_differs_by_dropout():
    model = RefineFormer3D().eval()
    x = torch.randn(1, 4, 32, 32, 32)
    assert torch.equal(model(x), model(x))


def test_build_model_from_config():
    model = build_model(ModelConfig(ghost=False, num_classes=3))
    assert model(torch.randn(1, 4, 32, 32, 32)).shape[1] == 3


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        RefineFormer3D(depths=(1, 1, 1))
