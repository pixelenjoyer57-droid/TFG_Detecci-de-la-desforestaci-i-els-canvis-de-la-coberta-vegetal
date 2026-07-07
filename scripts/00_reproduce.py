"""One-command reproduction check of the paper's headline results.

FOR THE EVALUATION COMMITTEE (tribunal). With the dataset placed in data/ and the
trained weights in models/, this script runs the project's own evaluation and
checks that the numbers reported in the final report are reproduced. It prints a
table comparing the reproduced values against the reported ones and exits with
status 0 only if every metric matches within a small tolerance.

  python scripts/00_reproduce.py

It needs NO Google Earth Engine account: it only reads the local data and the
local weights. If either is missing it explains exactly where to get them and
stops cleanly, so it is always safe to run.

Run time: a few minutes on a GPU, longer on CPU (it evaluates two models on the
297-patch test set, with a validation threshold sweep for the bi-temporal one).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import create_spatial_dataloaders
from src.engine import evaluate_model
from src.model.attention_resunet import load_checkpoint

# The values printed in the final report (Table: single-image vs bi-temporal).
# The check passes if the freshly-computed numbers land within TOL of these.
REPORTED = {
    "Single-image (4ch), t=0.5": dict(
        ckpt="phase2_best.pth", bitemporal=False, sweep=False,
        iou=0.272, f1=0.428, precision=0.539, recall=0.354),
    "Bi-temporal (8ch), val-tuned": dict(
        ckpt="bitemporal_phase2_best.pth", bitemporal=True, sweep=True,
        iou=0.376, f1=0.547, precision=0.710, recall=0.445),
}
TOL = 0.01


def missing_prerequisites():
    """Return a list of the data/weight pieces that are not present yet."""
    missing = []
    if not config.PATCHES_DIR.is_dir() or not any(config.PATCHES_DIR.rglob("*.tif")):
        missing.append("the dataset, expected under data/patches/<category>/<year>/")
    for ckpt in ("phase2_best.pth", "bitemporal_phase2_best.pth"):
        if not (config.MODELS_DIR / ckpt).exists():
            missing.append(f"a trained checkpoint, expected at models/{ckpt}")
    return missing


def best_validation_threshold(model, val_loader, device):
    """Pick the probability cut-off that maximises F1 on the VALIDATION set.

    This mirrors what the report does: the operating point is chosen on
    validation, never on the test set we are about to report on.
    """
    best_t, best_f1 = 0.5, -1.0
    for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        m, _, _ = evaluate_model(model, val_loader, device, threshold=t)
        if m.f1 > best_f1:
            best_t, best_f1 = t, m.f1
    return best_t


def main():
    print("=" * 66)
    print("TFG reproduction check  -  deforestation detection in the Amazon")
    print("=" * 66)

    # Fail friendly: if the data or weights are not in place, say exactly what is
    # missing and where to get it, rather than crashing with a stack trace.
    missing = missing_prerequisites()
    if missing:
        print("\nCannot reproduce yet. The following are not present:")
        for m in missing:
            print(f"  - {m}")
        print("\nHow to obtain them (see REPRODUCE.md for the full guide):")
        print("  - Trained weights (models/*.pth): included with the dossier; copy")
        print("    them into the models/ folder.")
        print("  - Dataset (data/patches/...): included with the dossier, OR")
        print("    regenerate it with a free Google Earth Engine account:")
        print("      python scripts/01_download_dataset.py   (per-subset, see README)")
        print("      python scripts/12_download_bitemporal.py (the year Y-1 inputs)")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    rows = []
    all_ok = True
    loaders = {}  # cache the loaders so the split is built once per input type
    for name, spec in REPORTED.items():
        print(f"\nevaluating: {name} ...")
        bt = spec["bitemporal"]
        if bt not in loaders:
            loaders[bt] = create_spatial_dataloaders(batch_size=8, verbose=False, bitemporal=bt)
        _, val_loader, test_loader = loaders[bt]

        model = load_checkpoint(config.MODELS_DIR / spec["ckpt"], device)
        threshold = best_validation_threshold(model, val_loader, device) if spec["sweep"] else 0.5
        micro, _, _ = evaluate_model(model, test_loader, device, threshold=threshold)

        # Compare every metric to the reported value.
        first = True
        for key in ("iou", "f1", "precision", "recall"):
            reproduced = getattr(micro, key)
            reported = spec[key]
            ok = abs(reproduced - reported) <= TOL
            all_ok = all_ok and ok
            rows.append((name if first else "", key.upper(),
                         f"{reproduced:.3f}", f"{reported:.3f}", "OK" if ok else "DIFF"))
            first = False

    # Print the comparison table.
    print("\n" + "{:<30}{:<7}{:>9}{:>11}{:>8}".format("model", "metric", "repro", "reported", "match"))
    print("-" * 65)
    for r in rows:
        print("{:<30}{:<7}{:>9}{:>11}{:>8}".format(*r))
    print("=" * 66)
    if all_ok:
        print("RESULT: ALL METRICS MATCH - the reported findings are reproduced.")
        sys.exit(0)
    else:
        print("RESULT: MISMATCH - one or more metrics differ (see the DIFF rows).")
        sys.exit(2)


if __name__ == "__main__":
    main()
