"""Load an :class:`ExperimentConfig` from YAML with ``section.key=value`` overrides."""
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Type, TypeVar

import yaml

from .experiment_config import ExperimentConfig

T = TypeVar("T")


def _build(cls: Type[T], values: Dict[str, Any], path: str = "") -> T:
    """Recursively instantiate dataclass ``cls`` from a plain dict, rejecting unknown keys."""
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise KeyError(f"Unknown config key(s) under '{path or 'root'}': {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        ftype = known[name].type
        if is_dataclass(ftype) and isinstance(value, dict):
            kwargs[name] = _build(ftype, value, f"{path}.{name}" if path else name)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def apply_overrides(values: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Apply ``a.b.c=value`` overrides (values parsed as YAML scalars/lists) in place."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like section.key=value")
        dotted, raw = item.split("=", 1)
        node = values
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return values


def load_config(path: Optional[str] = None, overrides: Optional[Iterable[str]] = None) -> ExperimentConfig:
    """Read ``path`` (YAML, optional), apply overrides, return a validated config."""
    values: Dict[str, Any] = {}
    if path is not None:
        values = yaml.safe_load(Path(path).read_text()) or {}
    apply_overrides(values, overrides)
    cfg = _build(ExperimentConfig, values)
    cfg.model.window_sizes = [tuple(w) for w in cfg.model.window_sizes]
    cfg.optim.betas = tuple(cfg.optim.betas)
    return cfg


def config_to_dict(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Plain-dict view of a config (YAML/JSON friendly, safe to store in checkpoints)."""
    def conv(x):
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        return x
    return conv(asdict(cfg))
