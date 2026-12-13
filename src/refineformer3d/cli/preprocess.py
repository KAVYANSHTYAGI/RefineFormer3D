"""``rf3d-preprocess``: raw BraTS NIfTI -> ``train_npy/`` and ``val_npy/`` folders."""
import argparse
from pathlib import Path

from ..data.preprocessing import load_split, preprocess_split


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Preprocess raw BraTS (MSD layout: imagesTr/, labelsTr/) into .npy cases.")
    ap.add_argument("--raw-root", required=True, help="folder containing imagesTr/ and labelsTr/")
    ap.add_argument("--out-root", required=True, help="output folder; train_npy/ and val_npy/ are created inside")
    ap.add_argument("--train-csv", default=None, help="custom CSV with a 'case_name' column (default: bundled 411-case split)")
    ap.add_argument("--val-csv", default=None, help="custom CSV with a 'case_name' column (default: bundled 73-case split)")
    ap.add_argument("--crop-size", type=int, nargs=3, default=(128, 128, 128), metavar=("D", "H", "W"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true", help="recompute cases that already exist")
    args = ap.parse_args(argv)

    out_root, total_failed = Path(args.out_root), 0
    for split, csv_path in (("train", args.train_csv), ("val", args.val_csv)):
        cases = load_split(split, csv_path)
        report = preprocess_split(args.raw_root, cases, out_root / f"{split}_npy", args.crop_size,
                                  args.workers, args.overwrite)
        print(f"[{split}] {len(report['ok'])}/{len(cases)} cases ready in {out_root / f'{split}_npy'}")
        for line in report["failed"]:
            print(f"  FAILED {line}")
        total_failed += len(report["failed"])
    return 1 if total_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
