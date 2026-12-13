"""End-to-end with every optional refinement on (CPU, tiny volumes)."""
import json

import torch

from refineformer3d.cli import evaluate as evaluate_cli
from refineformer3d.cli import train as train_cli
from refineformer3d.config import load_config
from refineformer3d.models import build_model


def test_plus_recipe_trains_resumes_and_evaluates_with_postprocessing(processed_root, tmp_path, capsys):
    out = tmp_path / "run"
    args = ["--config", "configs/smoke_plus.yaml", "--set",
            f"data.train_root={processed_root / 'train_npy'}", f"data.val_root={processed_root / 'val_npy'}",
            f"train.output_dir={out}"]
    assert train_cli.main(args + ["train.epochs=2"]) == 0
    assert train_cli.main(args + ["train.epochs=3"]) == 0               # resume incl. EMA + warm-up scheduler state
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert [h["epoch"] for h in history] == [1, 2, 3]

    last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    assert "ema_state" in last and "ema_state" not in best               # best.pt carries the EMA weights directly
    assert any("full_res" in k for k in best["model_state"])
    model = build_model(load_config("configs/smoke_plus.yaml").model)
    model.load_state_dict(best["model_state"])                           # architecture is rebuilt from the config

    capsys.readouterr()
    result = tmp_path / "metrics.json"
    assert evaluate_cli.main(["--checkpoint", str(out / "best.pt"), "--data-root", str(processed_root / "val_npy"),
                              "--device", "cpu", "--tta", "--post-island-min", "20", "--post-et-min", "10",
                              "--out", str(result)]) == 0
    data = json.loads(result.read_text())
    assert {"summary", "summary_without_postprocessing"} <= set(data)
    assert "with post-processing" in capsys.readouterr().out
