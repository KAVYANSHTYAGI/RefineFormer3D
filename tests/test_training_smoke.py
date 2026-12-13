"""End-to-end: preprocessed data -> train 2 epochs -> resume -> evaluate (CPU, tiny volumes)."""
import json

from refineformer3d.cli import evaluate as evaluate_cli
from refineformer3d.cli import train as train_cli


def _train_args(processed_root, out_dir, epochs):
    return ["--config", "configs/smoke.yaml", "--set",
            f"data.train_root={processed_root / 'train_npy'}", f"data.val_root={processed_root / 'val_npy'}",
            f"train.output_dir={out_dir}", f"train.epochs={epochs}"]


def test_train_resume_evaluate(processed_root, tmp_path, capsys):
    out = tmp_path / "run"
    assert train_cli.main(_train_args(processed_root, out, 2)) == 0
    for name in ("best.pt", "last.pt", "history.jsonl", "config.json", "train.log"):
        assert (out / name).is_file(), name
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert [h["epoch"] for h in history] == [1, 2]
    assert all(0.0 <= h["mean_dice"] <= 1.0 and h["train_loss"] > 0 for h in history)

    # Resume continues from epoch 3 instead of restarting.
    assert train_cli.main(_train_args(processed_root, out, 3)) == 0
    history = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert [h["epoch"] for h in history] == [1, 2, 3]

    capsys.readouterr()
    result = tmp_path / "metrics.json"
    assert evaluate_cli.main(["--checkpoint", str(out / "best.pt"), "--data-root", str(processed_root / "val_npy"),
                              "--device", "cpu", "--tta", "--hd95", "--out", str(result)]) == 0
    summary = json.loads(result.read_text())["summary"]
    assert {"WT", "TC", "ET", "mean_dice"} <= set(summary)
