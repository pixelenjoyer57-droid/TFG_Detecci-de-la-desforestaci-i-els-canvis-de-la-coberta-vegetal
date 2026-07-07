"""Chained two-phase training + spatial evaluation on the enlarged corpus.

Runs, in sequence, aborting if any step fails:
  1. Phase 1 (feature extraction, encoder frozen)  -> models/phase1_best.pth
  2. Phase 2 (end-to-end fine-tuning)              -> models/phase2_best.pth
  3. Evaluation on the spatial test split, with a validation threshold sweep

Designed to run detached; prints clear phase markers for a monitor to track.

  python scripts/11_run_full_training.py
  python scripts/11_run_full_training.py --p1-epochs 60 --p2-epochs 40
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(step_name, cmd):
    print(f"\n{'#' * 64}\n# {step_name}\n# {' '.join(cmd)}\n{'#' * 64}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(ROOT))
    dt = (time.time() - t0) / 60
    if result.returncode != 0:
        print(f"STEP FAILED ({step_name}) after {dt:.1f} min, aborting.", flush=True)
        sys.exit(1)
    print(f"{step_name} COMPLETE in {dt:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p1-epochs", type=int, default=60)
    parser.add_argument("--p2-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    bs = str(args.batch_size)

    run("PHASE 1",
        [PY, "scripts/03_train.py", "--phase", "1",
         "--epochs", str(args.p1_epochs), "--batch-size", bs])

    run("PHASE 2",
        [PY, "scripts/03_train.py", "--phase", "2",
         "--epochs", str(args.p2_epochs), "--batch-size", bs,
         "--init", "models/phase1_best.pth"])

    run("EVALUATION",
        [PY, "scripts/04_evaluate.py", "--checkpoint", "models/phase2_best.pth",
         "--split", "spatial", "--sweep"])

    print(f"\nFULL TRAINING COMPLETE in {(time.time() - t0) / 60:.1f} min total", flush=True)


if __name__ == "__main__":
    main()
