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
from ..postprocess import postprocess_prediction
from ..utils import resolve_device


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a RefineFormer3D checkpoint.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", required=True, help="folder of preprocessed cases (e.g. val_npy)")
    ap.add_argument("--config", default=None, help="YAML config; defaults to the config stored in the checkpoint")
    ap.add_argument("--tta", action="store_true", help="8-way flip test-time augmentation")
    ap.add_argument("--hd95", action="store_true", help="also compute HD95 (slow)")
    ap.add_argument("--post-island-min", type=int, default=0, metavar="N",
                    help="drop tumour fragments smaller than N voxels (0 = off)")
    ap.add_argument("--post-et-min", type=int, default=0, metavar="N",
                    help="relabel the enhancing tumour of cases with fewer than N ET voxels as non-enhancing (0 = off)")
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

    post = args.post_island_min > 0 or args.post_et_min > 0
    per_case, per_case_raw = {}, {}
    for idx, (image, label) in enumerate(tqdm(loader, desc="evaluate")):
        pred = predict_labels(model, image.to(device), tta=args.tta)[0].cpu()
        case = dataset.case_id(idx)
        per_case_raw[case] = evaluate_case(pred, label[0], with_hd95=args.hd95)
        if post:
            pred = postprocess_prediction(pred, args.post_island_min, args.post_et_min)
            per_case[case] = evaluate_case(pred, label[0], with_hd95=args.hd95)
        else:
            per_case[case] = per_case_raw[case]

    def summarise(cases):
        out = {}
        for region in REGIONS:
            out[region] = {m: float(np.nanmean([c[region][m] for c in cases.values()]))
                           for m in next(iter(cases.values()))[region]}
        out["mean_dice"] = float(np.mean([out[r]["dice"] for r in REGIONS]))
        return out

    def show(title, summ):
        print(title)
        for region in REGIONS:
            print(f"  {region}: " + "  ".join(f"{m}={v:.4f}" for m, v in summ[region].items()))
        print(f"  mean Dice (WT/TC/ET): {summ['mean_dice']:.4f}")

    summary = summarise(per_case)
    print(f"cases: {len(per_case)} | TTA: {args.tta}")
    if post:
        raw_summary = summarise(per_case_raw)
        show("without post-processing:", raw_summary)
        show(f"with post-processing (islands < {args.post_island_min}, ET < {args.post_et_min} voxels):", summary)
    else:
        show("results:", summary)
    if args.out:
        result = {"summary": summary, "per_case": per_case}
        if post:
            result.update({"summary_without_postprocessing": raw_summary, "per_case_without_postprocessing": per_case_raw})
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
