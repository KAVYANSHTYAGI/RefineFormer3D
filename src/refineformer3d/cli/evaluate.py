"""``rf3d-evaluate``: score a checkpoint on preprocessed BraTS (Dice / IoU / HD95)."""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import load_config
from ..data import BraTSDataset
from ..data.constants import REGIONS
from ..engine import load_checkpoint, predict_labels
from ..metrics import evaluate_case
from ..models import build_model
from ..utils import resolve_device


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a RefineFormer3D checkpoint.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", required=True, help="folder of preprocessed cases (e.g. val_npy)")
    ap.add_argument("--config", default=None, help="YAML config; defaults to the config stored in the checkpoint")
    ap.add_argument("--tta", action="store_true", help="8-way flip test-time augmentation")
    ap.add_argument("--hd95", action="store_true", help="also compute HD95 (slow)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="write per-case + mean metrics to this JSON file")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    stored = torch.load(args.checkpoint, map_location="cpu", weights_only=True).get("config")
    cfg = load_config(args.config) if args.config else load_config(None, [])
    if not args.config and stored:
        for key, value in stored.get("model", {}).items():
            setattr(cfg.model, key, tuple(map(tuple, value)) if key == "window_sizes" else value)
    model = build_model(cfg.model).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)

    dataset = BraTSDataset(args.data_root, expected_channels=cfg.model.in_channels)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    per_case = {}
    for idx, (image, label) in enumerate(tqdm(loader, desc="evaluate")):
        pred = predict_labels(model, image.to(device), tta=args.tta)[0].cpu()
        per_case[dataset.case_id(idx)] = evaluate_case(pred, label[0], with_hd95=args.hd95)

    summary = {}
    for region in REGIONS:
        summary[region] = {m: float(np.nanmean([c[region][m] for c in per_case.values()]))
                           for m in next(iter(per_case.values()))[region]}
    summary["mean_dice"] = float(np.mean([summary[r]["dice"] for r in REGIONS]))

    print(f"cases: {len(per_case)} | TTA: {args.tta}")
    for region in REGIONS:
        print(f"  {region}: " + "  ".join(f"{m}={v:.4f}" for m, v in summary[region].items()))
    print(f"  mean Dice (WT/TC/ET): {summary['mean_dice']:.4f}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"summary": summary, "per_case": per_case}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
