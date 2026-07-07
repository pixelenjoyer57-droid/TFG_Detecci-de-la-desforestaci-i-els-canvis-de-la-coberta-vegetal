"""Evaluate one or all saved checkpoints on the held-out test set.

This is the script that produces the headline numbers of the project. It loads a
trained model, runs it over the test split, and reports IoU, F1, precision and
recall. It never trains anything, so it is safe to run as often as you like.

  python scripts/04_evaluate.py                # compare every known checkpoint
  python scripts/04_evaluate.py --checkpoint models/phase2_best.pth

A subtlety worth knowing: the model outputs a probability per pixel, and the
threshold that turns that probability into a yes/no decision matters a lot for an
imbalanced problem. With --sweep we choose that threshold on the VALIDATION set
and then apply it to the test set, so the operating point is picked honestly and
never tuned on the data we report on.

Writes a comparison table to outputs/tables/checkpoint_comparison.csv and saves a
prediction grid (input / ground truth / prediction) for the best checkpoint.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, viz
from src.data import create_spatial_dataloaders, create_stratified_dataloaders
from src.engine import evaluate_model
from src.model.attention_resunet import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="single checkpoint to evaluate")
    parser.add_argument("--batch-size", type=int, default=8)
    # The split MUST match how the checkpoint was trained. 'random' reproduces the
    # old (leaky) split kept only for the legacy checkpoints; 'spatial' is the
    # honest, geographically-disjoint split used for every reported number.
    parser.add_argument("--split", choices=("random", "spatial"), default="random",
                        help="'random' matches how the existing checkpoints were trained; "
                             "use 'spatial' only for models trained with the spatial split")
    parser.add_argument("--sweep", action="store_true",
                        help="sweep the binarization threshold on the VALIDATION set and "
                             "evaluate the test set at the best-F1 threshold")
    # 4-channel single-image vs 8-channel bi-temporal: this has to match the
    # checkpoint, because it changes the shape of the input the model expects.
    parser.add_argument("--bitemporal", action="store_true",
                        help="8-channel bi-temporal inputs with ignore mask (must match "
                             "how the checkpoint was trained)")
    args = parser.parse_args()

    config.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {device} ({args.split} split"
          f"{', bi-temporal' if args.bitemporal else ''})\n")

    # Build the loaders. We only need validation (for the threshold sweep) and
    # test (for the reported metrics); the training loader is ignored here.
    loader_fn = create_spatial_dataloaders if args.split == "spatial" else create_stratified_dataloaders
    _, val_loader, test_loader = loader_fn(batch_size=args.batch_size, bitemporal=args.bitemporal)

    # Decide which checkpoints to evaluate: either the one the user named, or
    # every checkpoint the project knows about, plus any new phase*_best.pth that
    # a fresh training run (03_train.py) may have produced.
    if args.checkpoint:
        candidates = {Path(args.checkpoint).stem: Path(args.checkpoint)}
    else:
        candidates = {name: path for name, path in config.CHECKPOINTS.items() if path.exists()}
        for extra in sorted(config.MODELS_DIR.glob("phase*_best.pth")):
            candidates.setdefault(extra.stem, extra)

    results = []
    best = None
    for name, path in candidates.items():
        print(f"--- {name} ({path.name}) ---")
        model = load_checkpoint(path, device)  # auto-detects 4 vs 8 input channels

        # Choose the decision threshold. The default 0.5 is arbitrary for a 96/4
        # imbalance, so with --sweep we try a range on the VALIDATION set and keep
        # whichever gives the best F1 there, then use it unchanged on the test set.
        threshold = 0.5
        if args.sweep:
            print("  sweeping threshold on the validation set...")
            sweep = []
            for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                m, _, _ = evaluate_model(model, val_loader, device, threshold=t)
                sweep.append((t, m))
                print(f"    t={t:.1f}: F1 {m.f1:.4f} (P {m.precision:.4f} / R {m.recall:.4f})")
            threshold = max(sweep, key=lambda x: x[1].f1)[0]
            print(f"  best validation F1 at threshold {threshold:.1f}")

        # Evaluate on the test set. evaluate_model returns two aggregations:
        #   micro      = pool every pixel, compute the metric once (the sound number);
        #   batch_mean = average the metric over batches (kept only for continuity
        #                with the earlier reports; pessimistic on small patches).
        micro, batch_mean, first_batch = evaluate_model(model, test_loader, device,
                                                        threshold=threshold)
        print(f"  global: IoU {micro.iou:.4f} | F1 {micro.f1:.4f} | "
              f"P {micro.precision:.4f} | R {micro.recall:.4f}")
        print(f"  batch-mean (legacy): IoU {batch_mean.iou:.4f} | F1 {batch_mean.f1:.4f} | "
              f"P {batch_mean.precision:.4f} | R {batch_mean.recall:.4f}\n")
        results.append((name, path, micro, batch_mean))
        # Track the best checkpoint by the headline (micro) F1 so we can draw its
        # predictions afterwards.
        if best is None or micro.f1 > best[2].f1:
            best = (name, path, micro, first_batch)

    # Write one row per checkpoint, with both aggregations, for the report tables.
    csv_path = config.TABLES_DIR / "checkpoint_comparison.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["checkpoint", "file",
                         "IoU_micro", "F1_micro", "Precision_micro", "Recall_micro",
                         "IoU_batchmean", "F1_batchmean", "Precision_batchmean", "Recall_batchmean"])
        for name, path, micro, bm in results:
            writer.writerow([name, path.name,
                             f"{micro.iou:.4f}", f"{micro.f1:.4f}",
                             f"{micro.precision:.4f}", f"{micro.recall:.4f}",
                             f"{bm.iou:.4f}", f"{bm.f1:.4f}",
                             f"{bm.precision:.4f}", f"{bm.recall:.4f}"])
    print(f"Comparison table written to {csv_path}")

    # Save a qualitative figure for the best model: a grid of input image, Hansen
    # ground truth and the model's prediction, which is what goes in the report.
    if best is not None:
        name, path, micro, first_batch = best
        print(f"\nBest checkpoint by global F1: {name} (F1 {micro.f1:.4f})")
        images, masks, preds = first_batch
        viz.prediction_grid(images, masks, preds,
                            config.FIGURES_DIR / f"predictions_best_{name}.png",
                            title=f"Best checkpoint: {name}")


if __name__ == "__main__":
    main()
