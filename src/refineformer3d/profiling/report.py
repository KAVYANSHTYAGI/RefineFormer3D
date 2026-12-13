"""Plain-text tables and JSON for the profiling results."""
import json
from typing import Dict, List, Sequence

from .sweep import SweepRow


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    cells = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    line = lambda r: "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths)))  # noqa
    return "\n".join([line(headers), "  ".join("-" * w for w in widths)] + [line(r) for r in cells])


def sweep_table(rows: List[SweepRow]) -> str:
    def row(r: SweepRow):
        if r.latency is None:
            return [r.label, "failed", "", "", "", "", "", r.error or ""]
        return [r.label, f"{r.latency.median_ms:.2f}", f"{r.latency.p95_ms:.2f}", f"x{r.speedup:.2f}",
                "-" if r.kernel_launches is None else r.kernel_launches,
                "-" if r.peak_mb is None else f"{r.peak_mb:.0f}", f"{r.max_abs_diff:.2e}", f"{100 * r.agreement:.3f}%"]
    return table(["configuration", "median ms", "p95 ms", "speed-up", "kernels", "peak MB", "max |dlogit|", "same class"],
                 [row(r) for r in rows])


def module_table(rows: List[Dict[str, float]], top: int = 20) -> str:
    return table(["module", "ms", "share", "calls"],
                 [[r["name"], f"{r['ms']:.2f}", f"{100 * r['share']:.1f}%", r["calls"]] for r in rows[:top]])


def op_table(ops: List[Dict[str, object]]) -> str:
    return table(["operator", "calls", "self ms"], [[o["name"], o["calls"], f"{o['self_ms']:.3f}"] for o in ops])


def dump_json(path: str, payload: Dict[str, object]) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=lambda o: o.as_dict() if hasattr(o, "as_dict") else vars(o))
