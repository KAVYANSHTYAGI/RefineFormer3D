"""``rf3d-train``: train RefineFormer3D on preprocessed BraTS."""
import argparse
from pathlib import Path

from ..config import load_config
from ..data import build_dataloaders
from ..losses import RefineFormer3DLoss, compute_class_weights
from ..models import build_model
from ..engine import Trainer
from ..utils import count_parameters, get_logger, resolve_device, seed_everything


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train RefineFormer3D.")
    ap.add_argument("--config", default=None, help="YAML config (see configs/)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config entries, e.g. train.epochs=50 data.batch_size=2")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    out_dir = Path(cfg.train.output_dir)
    log = get_logger("refineformer3d", str(out_dir / "train.log"))

    train_loader, val_loader = build_dataloaders(cfg.data, cfg.augment, cfg.model.in_channels, device)
    log.info(f"train cases: {len(train_loader.dataset)} | val cases: {len(val_loader.dataset)} | device: {device}")

    class_weights = compute_class_weights(train_loader.dataset.iter_labels(), cfg.model.num_classes)
    log.info(f"class weights: {[round(float(w), 4) for w in class_weights]}")

    model = build_model(cfg.model)
    log.info(f"RefineFormer3D ({'Ghost' if cfg.model.ghost else 'Conv3D'}): {count_parameters(model) / 1e6:.3f}M parameters")
    criterion = RefineFormer3DLoss(cfg.loss, class_weights)

    Trainer(model, criterion, train_loader, val_loader, cfg, device, log).fit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
