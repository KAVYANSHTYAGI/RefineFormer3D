"""``rf3d-profile``: complexity, latency, per-module time, operators and an inference-configuration sweep."""
import argparse

import torch

from ..config import load_config
from ..engine import load_checkpoint
from ..inference import InferenceConfig, prepare_for_inference
from ..models import build_model
from ..profiling import (count_macs, default_configs, dump_json, measure_latency, module_table, op_table,
                         peak_memory_mb, profile_ops, run_sweep, sweep_table, time_modules)
from ..utils import count_parameters, resolve_device


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Profile RefineFormer3D: complexity, latency, hot spots, inference speed-ups.")
    ap.add_argument("--config", default=None, help="YAML config (default: built-in defaults)")
    ap.add_argument("--checkpoint", default=None, help="trained weights (speed does not depend on them)")
    ap.add_argument("--size", type=int, default=128, help="cubic input size (voxels)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--fused", action="store_true", help="use the fused Triton window-attention kernel (CUDA)")
    ap.add_argument("--cuda-graphs", action="store_true", help="replay the network as a CUDA graph (CUDA)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--modules", type=int, default=0, metavar="DEPTH", help="per-module time table up to this depth")
    ap.add_argument("--ops", type=int, default=0, metavar="N", help="show the N most expensive operators")
    ap.add_argument("--trace", default=None, help="write a Chrome trace of one forward pass")
    ap.add_argument("--sweep", action="store_true", help="compare the standard ladder of inference configurations")
    ap.add_argument("--json", default=None, help="write all results to this JSON file")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    cfg = load_config(args.config) if args.config else load_config(None, [])
    model = build_model(cfg.model).to(device).eval()
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, map_location=device)
    x = torch.randn(args.batch, cfg.model.in_channels, args.size, args.size, args.size, device=device)

    macs, _ = count_macs(lambda: model(x), model, depth=2)
    result = {"parameters": count_parameters(model), "gmacs": macs / 1e9, "input": list(x.shape), "device": str(device)}
    print(f"parameters : {result['parameters']:,}")
    print(f"complexity : {macs / 1e9:.2f} GMACs per forward pass ({args.batch} x {args.size}^3)")

    if args.sweep:
        rows = run_sweep(model, x, default_configs(device, compile=args.compile), args.warmup, args.repeat)
        print("\ninference configurations (first row is the reference):")
        print(sweep_table(rows))
        result["sweep"] = rows
    else:
        config = InferenceConfig(precision=args.precision, channels_last=args.channels_last,
                                 fused_kernels=args.fused, cuda_graphs=args.cuda_graphs, compile=args.compile)
        wrapped = prepare_for_inference(model, config)
        call = lambda: wrapped(x)                                               # noqa: E731
        stats = measure_latency(call, device, args.warmup, args.repeat)
        peak = peak_memory_mb(call, device)
        print(f"latency    : median {stats.median_ms:.2f} ms  p95 {stats.p95_ms:.2f} ms  min {stats.min_ms:.2f} ms  "
              f"({1e3 / stats.median_ms * args.batch:.1f} volumes/s)  [{config.label()}]")
        if peak is not None:
            print(f"peak memory: {peak:.0f} MB")
        result.update(latency=stats, peak_mb=peak, configuration=config.label())
        if args.modules:
            rows = time_modules(call, model, device, depth=args.modules)
            print("\nper-module time (synchronised, so slower than the latency above):")
            print(module_table(rows))
            result["modules"] = rows
        if args.ops or args.trace:
            report = profile_ops(call, device, top=max(args.ops, 1), trace_path=args.trace)
            if args.ops:
                print("\ntop operators" + (f" ({report['kernel_launches']} CUDA kernels per pass)" if device.type == "cuda" else ""))
                print(op_table(report["ops"]))
            result["ops"] = report
    if args.json:
        dump_json(args.json, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
