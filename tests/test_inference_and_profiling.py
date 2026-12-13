"""Inference wrapper, fused window-attention kernel and profiling tools."""
import json

import pytest
import torch

from refineformer3d import RefineFormer3D
from refineformer3d.cli.profile import main as profile_main
from refineformer3d.inference import InferenceConfig, prepare_for_inference
from refineformer3d.kernels import triton_available
from refineformer3d.models.blocks import WindowAttention3D
from refineformer3d.profiling import (count_macs, default_configs, measure_latency, peak_memory_mb, profile_ops,
                                      run_sweep, sweep_table, time_modules)

CPU = torch.device("cpu")


def _model():
    torch.manual_seed(0)
    return RefineFormer3D(in_channels=4, num_classes=4).eval()


def test_inference_wrapper_matches_the_model_in_fp32_and_stays_close_in_bf16_and_channels_last():
    model, x = _model(), torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        ref = model(x)
    assert torch.equal(prepare_for_inference(_model(), precision="fp32")(x), ref)
    assert (prepare_for_inference(_model(), channels_last=True)(x) - ref).abs().max() < 1e-4
    out = prepare_for_inference(_model(), precision="bf16")(x)
    assert out.dtype == torch.float32 and (out.argmax(1) == ref.argmax(1)).float().mean() > 0.9


def test_inference_wrapper_is_gradient_free():
    model = _model()
    out = prepare_for_inference(model, precision="fp32")(torch.randn(1, 4, 32, 32, 32))
    assert not out.requires_grad and not any(p.requires_grad for p in model.parameters())


def test_compile_wiring_works_with_the_eager_backend():
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        ref = _model()(x)
    assert torch.allclose(prepare_for_inference(_model(), compile=True, compile_backend="eager")(x), ref, atol=1e-5)


@pytest.mark.skipif(triton_available(), reason="only checks the fallback when Triton / CUDA is missing")
def test_fused_kernels_fall_back_to_the_reference_path_with_a_warning():
    with pytest.warns(UserWarning, match="Triton"):
        wrapped = prepare_for_inference(_model(), fused_kernels=True)
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        assert torch.equal(wrapped(x), _model()(x))


def test_config_validation_and_labels():
    with pytest.raises(ValueError):
        InferenceConfig(precision="int8")
    assert InferenceConfig(precision="bf16", channels_last=True, compile=True).label() == "bf16+channels_last+compile"


@pytest.mark.skipif(not triton_available(), reason="needs Triton and a CUDA device")
@pytest.mark.parametrize("dim,window,heads,windows,masked", [
    (32, (4, 4, 4), 1, 6, True), (96, (2, 4, 4), 2, 5, True), (128, (2, 2, 2), 2, 3, False), (256, (1, 2, 2), 2, 4, True)])
def test_fused_window_attention_matches_the_reference_and_is_never_less_accurate_in_half_precision(
        dim, window, heads, windows, masked):
    torch.manual_seed(0)
    att = WindowAttention3D(dim, window, heads).cuda().eval()
    n = window[0] * window[1] * window[2]
    with torch.no_grad():
        att.relative_bias.normal_(0, 0.5)
        x = torch.randn(3 * windows, n, dim, device="cuda")
        mask = -100.0 * torch.randint(0, 2, (windows, n, n), device="cuda").float() if masked else None
        truth = att(x, mask)                                                      # float32 reference
        att.use_fused_kernel = True
        assert (att(x, mask) - truth).abs().max() < 1e-5                          # float32: same maths
        att.use_fused_kernel = False
        for dtype, tol in [(torch.float16, 5e-3), (torch.bfloat16, 5e-2)]:
            half = WindowAttention3D(dim, window, heads).cuda().eval()
            half.load_state_dict(att.state_dict())
            half = half.to(dtype)
            half.use_fused_kernel = False
            ref = half(x.to(dtype), mask).float()
            half.use_fused_kernel = True
            out = half(x.to(dtype), mask).float()
            assert (out - truth).abs().max() < tol
            assert (out - truth).abs().max() <= 1.5 * (ref - truth).abs().max() + 1e-4   # at least as accurate


@pytest.mark.skipif(not triton_available(), reason="needs Triton and a CUDA device")
def test_fused_model_matches_the_reference_model_on_the_gpu():
    model = _model().cuda()
    x = torch.randn(1, 4, 32, 32, 32, device="cuda")
    ref = prepare_for_inference(model, fused_kernels=False)(x)
    assert (prepare_for_inference(model, fused_kernels=True)(x) - ref).abs().max() < 2e-3


# ----------------------------------------------------------------------------- profiling
def test_count_macs_is_exact_for_a_convolution_and_covers_the_model():
    conv = torch.nn.Conv3d(3, 5, kernel_size=3, padding=1, bias=False)
    x = torch.randn(1, 3, 6, 6, 6)
    assert count_macs(lambda: conv(x), conv)[0] == 6 ** 3 * 5 * 3 * 27
    model = _model()
    assert count_macs(lambda: model(torch.randn(1, 4, 32, 32, 32)), model)[0] > 1e7


def test_latency_statistics_are_consistent():
    stats = measure_latency(lambda: sum(range(2000)), CPU, warmup=1, repeat=7)
    assert stats.runs == 7 and stats.min_ms <= stats.median_ms <= stats.p95_ms and stats.mean_ms > 0
    assert peak_memory_mb(lambda: None, CPU) is None


def test_module_timing_and_operator_profile_report_the_model():
    model = _model()
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        rows = time_modules(lambda: model(x), model, CPU, depth=1, repeat=2)
        assert {"encoder", "decoder"} <= {r["name"] for r in rows}
        assert all(r["ms"] >= 0 and r["calls"] >= 1 for r in rows)
        report = profile_ops(lambda: model(x), CPU, top=5)
    assert 0 < len(report["ops"]) <= 5 and report["ops"][0]["self_ms"] >= report["ops"][-1]["self_ms"]


def test_sweep_uses_the_first_configuration_as_the_reference():
    x = torch.randn(1, 4, 32, 32, 32)
    configs = [InferenceConfig(), InferenceConfig(channels_last=True), InferenceConfig(precision="bf16")]
    rows = run_sweep(_model(), x, configs, warmup=1, repeat=2)
    assert [r.label for r in rows] == ["fp32", "fp32+channels_last", "bf16"]
    assert rows[0].max_abs_diff == 0 and rows[0].agreement == 1.0 and rows[0].speedup == pytest.approx(1.0)
    assert rows[1].max_abs_diff < 1e-4 and rows[2].agreement > 0.8
    assert "fp32+channels_last" in sweep_table(rows)
    assert default_configs(CPU)[0] == InferenceConfig()


def test_profile_cli_writes_a_json_report(tmp_path):
    out = tmp_path / "profile.json"
    code = profile_main(["--device", "cpu", "--size", "32", "--warmup", "1", "--repeat", "2", "--modules", "1",
                         "--ops", "3", "--json", str(out)])
    assert code == 0
    report = json.loads(out.read_text())
    assert report["parameters"] > 2_000_000 and report["latency"]["runs"] == 2
    assert report["modules"] and report["ops"]["ops"]


def test_a_failing_configuration_is_reported_and_the_sweep_continues(monkeypatch):
    import refineformer3d.profiling.sweep as sweep_module

    real = sweep_module.prepare_for_inference

    def flaky(model, config):
        if config.precision == "bf16":
            raise RuntimeError("CUDA out of memory. Tried to allocate 10.12 GiB\nsecond line")
        return real(model, config)

    monkeypatch.setattr(sweep_module, "prepare_for_inference", flaky)
    rows = run_sweep(_model(), torch.randn(1, 4, 32, 32, 32),
                     [InferenceConfig(), InferenceConfig(precision="bf16"), InferenceConfig(channels_last=True)],
                     warmup=1, repeat=2)
    assert [r.latency is None for r in rows] == [False, True, False]
    assert "out of memory" in rows[1].error and "failed" in sweep_table(rows)


# ----------------------------------------------------------------------------- fused GroupNorm + SiLU
def test_group_norm_silu_equals_the_two_layers_and_keeps_the_parameter_names():
    from refineformer3d.models.blocks import GroupNormSiLU

    torch.manual_seed(0)
    layer = GroupNormSiLU(4, 16)
    with torch.no_grad():
        layer.weight.normal_()
        layer.bias.normal_()
    x = torch.randn(2, 16, 5, 6, 7)
    assert torch.equal(layer(x), torch.nn.functional.silu(torch.nn.functional.group_norm(x, 4, layer.weight, layer.bias)))
    assert list(layer.state_dict()) == list(torch.nn.GroupNorm(4, 16).state_dict()) == ["weight", "bias"]


@pytest.mark.skipif(not triton_available(), reason="needs Triton and a CUDA device")
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.float16, 5e-3), (torch.bfloat16, 5e-2)])
@pytest.mark.parametrize("shape,groups", [((2, 16, 9, 10, 11), 4), ((1, 48, 40, 40, 40), 16), ((3, 24, 5, 5, 5), 24),
                                          ((1, 32, 64, 64, 64), 8)])
def test_fused_group_norm_silu_matches_pytorch_and_is_deterministic(dtype, tol, shape, groups):
    from refineformer3d.kernels import fused_group_norm_silu

    torch.manual_seed(0)
    x = (3 * torch.randn(shape, device="cuda") + 7).to(dtype)                    # a large mean stresses the statistics
    w, b = torch.randn(shape[1], device="cuda"), torch.randn(shape[1], device="cuda")
    ref = torch.nn.functional.silu(torch.nn.functional.group_norm(x.float(), groups, w, b))
    out = fused_group_norm_silu(x, w, b, groups)
    assert out.dtype == dtype and (out.float() - ref).abs().max() < tol
    assert torch.equal(out, fused_group_norm_silu(x, w, b, groups))


# ----------------------------------------------------------------------------- CUDA graphs
@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU fallback only")
def test_cuda_graphs_fall_back_to_eager_without_cuda():
    with pytest.warns(UserWarning, match="CUDA"):
        wrapped = prepare_for_inference(_model(), cuda_graphs=True)
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        assert torch.equal(wrapped(x), _model()(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_graph_replay_equals_eager_and_follows_the_input():
    import copy

    model = _model().cuda()
    x = torch.randn(1, 4, 32, 32, 32, device="cuda")
    other = torch.randn_like(x)
    reference = prepare_for_inference(copy.deepcopy(model))
    eager, eager_other = reference(x), reference(other)
    graphed = prepare_for_inference(model, cuda_graphs=True)
    first, second = graphed(x), graphed(x)
    assert torch.equal(first, eager) and torch.equal(first, second) and len(graphed._graphs) == 1
    assert not torch.equal(graphed(other), first)
    assert torch.equal(graphed(other), eager_other)
    graphed(torch.randn(1, 4, 48, 48, 48, device="cuda"))
    assert len(graphed._graphs) == 2                                            # one graph per input size


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_graph_cache_is_bounded_and_returns_buffers_that_replays_do_not_overwrite():
    from refineformer3d.inference import CudaGraphRunner

    runner = CudaGraphRunner(max_graphs=2)
    double = lambda t: {"y": t * 2}                                             # noqa: E731
    a = runner(double, torch.ones(3, device="cuda"))["y"]
    runner(double, torch.full((3,), 5.0, device="cuda"))
    assert torch.equal(a, torch.full((3,), 2.0, device="cuda"))               # not overwritten by the second replay
    for n in (4, 5, 6):
        runner(double, torch.ones(n, device="cuda"))
    assert len(runner) == 2
