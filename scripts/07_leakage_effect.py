"""Measure the effect of spatial leakage on the reported test metrics.

The original random split contains test patches whose footprint overlaps a
training patch (quantified by scripts/06_spatial_audit.py). This script
evaluates a checkpoint separately on:

  - CONTAMINATED test patches (overlap >= --min-overlap with a train patch)
  - CLEAN test patches (no overlap with any train patch)

If metrics are higher on the contaminated subset, the original evaluation was
optimistically biased - the model partially "remembers" places it trained on.

  python scripts/07_leakage_effect.py
"""
import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.dataset import AmazonDeforestationDataset, _list_subset, _split
from src.engine import evaluate_model
from src.model.attention_resunet import load_checkpoint

REGISTRY = config.DATA_DIR / "patch_registry.csv"

# The leakage was discovered and measured on the ORIGINAL 1,300-patch corpus,
# whose random sampling produced the overlaps. The later enlargement is
# overlap-free by construction, so its patches are all "clean" and only dilute
# the comparison (the contaminated subset stays identical, but the clean F1 rises
# and the gap shrinks). To reproduce the documented +0.21 F1 inflation we restrict
# the analysis to the original subsets by default; pass --all-subsets to include
# the enlargement.
ORIGINAL_SUBSETS = ["low_deforestation", "high_deforestation", "extra_random"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(config.CHECKPOINTS["phase2_1"]))
    parser.add_argument("--min-overlap", type=float, default=0.0,
                        help="minimum overlap fraction to count as contaminated (0 = any)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--all-subsets", action="store_true",
                        help="use the full enlarged corpus instead of just the original "
                             "1,300-patch subsets (the enlargement is overlap-free, so this "
                             "dilutes the clean set and shrinks the measured leakage gap)")
    args = parser.parse_args()

    if not REGISTRY.exists():
        print("Registry missing - run scripts/06_spatial_audit.py first.")
        return

    # bounds per patch from the registry
    with open(REGISTRY, newline="") as f:
        reg = {(r["subset"], r["file"]): tuple(map(float, (r["lon_min"], r["lat_min"],
                                                           r["lon_max"], r["lat_max"])))
               for r in csv.DictReader(f)}

    # rebuild the original random split (original subsets only unless --all-subsets)
    selected = config.TRAINING_SUBSETS if args.all_subsets else \
        {k: config.TRAINING_SUBSETS[k] for k in ORIGINAL_SUBSETS if k in config.TRAINING_SUBSETS}
    train_files, test_files = [], []
    subset_name_of_dir = {str(v): k for k, v in config.TRAINING_SUBSETS.items()}
    for name, subset in selected.items():
        tr, va, te = _split(_list_subset(subset))
        train_files += tr
        test_files += te

    def bounds(entry):
        fname, base = entry
        return reg[(subset_name_of_dir[base], fname)]

    def overlap_frac(a, b):
        w = min(a[2], b[2]) - max(a[0], b[0])
        h = min(a[3], b[3]) - max(a[1], b[1])
        if w <= 0 or h <= 0:
            return 0.0
        return (w * h) / ((a[2] - a[0]) * (a[3] - a[1]))

    train_bounds = [bounds(e) for e in train_files]
    contaminated, clean = [], []
    for entry in test_files:
        tb = bounds(entry)
        frac = max((overlap_frac(tb, trb) for trb in train_bounds), default=0.0)
        (contaminated if frac > args.min_overlap else clean).append(entry)

    print(f"Original test set: {len(test_files)} patches -> "
          f"{len(contaminated)} contaminated / {len(clean)} clean\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(args.checkpoint, device)
    print(f"Checkpoint: {args.checkpoint}\n")

    results = {}
    for label, files in (("contaminated", contaminated), ("clean", clean)):
        loader = DataLoader(AmazonDeforestationDataset(files, augment=False),
                            batch_size=args.batch_size, shuffle=False)
        micro, _, _ = evaluate_model(model, loader, device)
        results[label] = micro
        print(f"{label.upper():>13}: IoU {micro.iou:.4f} | F1 {micro.f1:.4f} | "
              f"P {micro.precision:.4f} | R {micro.recall:.4f}")

    d = results["contaminated"].f1 - results["clean"].f1
    print(f"\nF1 difference (contaminated - clean): {d:+.4f}")
    print("A positive difference means the original random-split evaluation was "
          "optimistically biased by spatial leakage.")


if __name__ == "__main__":
    main()
