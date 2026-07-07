"""Run the whole bi-temporal experiment end to end, in one command.

The full bi-temporal result of the project is four steps that must happen in
order, each depending on the previous one's output file. Rather than run them by
hand (and risk forgetting a flag or a path), this script chains them and stops
immediately if any step fails, so you never train phase 2 on a broken phase 1.

  1. Phase 1 (encoder frozen, 8 channels)  -> models/bitemporal_phase1_best.pth
  2. Phase 2 (fine-tune, 8 channels)       -> models/bitemporal_phase2_best.pth
  3. Spatial-test evaluation with a validation threshold sweep
  4. MapBiomas second-reference comparison on the trained model

It is the bi-temporal twin of scripts/11 (which does the single-image version).
Because training takes a while, it is meant to be launched detached and watched
through its log; that is why every step prints a loud banner.

  python scripts/14_run_bitemporal_training.py --p1-epochs 60 --p2-epochs 40
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable  # use the same Python interpreter that is running this script


def run(step_name, cmd):
    """Run one pipeline step as a subprocess and abort the whole run if it fails."""
    # Loud banner so the step is easy to find when scrolling a long detached log.
    print(f"\n{'#' * 64}\n# {step_name}\n# {' '.join(cmd)}\n{'#' * 64}", flush=True)
    t0 = time.time()
    # A non-zero return code means the step errored; stop here rather than feeding
    # a half-finished checkpoint into the next step.
    if subprocess.run(cmd, cwd=str(ROOT)).returncode != 0:
        print(f"STEP FAILED ({step_name}) after {(time.time() - t0) / 60:.1f} min, aborting.", flush=True)
        sys.exit(1)
    print(f"{step_name} COMPLETE in {(time.time() - t0) / 60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p1-epochs", type=int, default=60)
    parser.add_argument("--p2-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--second-ref-n", type=int, default=80)
    args = parser.parse_args()

    t0 = time.time()
    bs = str(args.batch_size)

    # Step 1: train only the decoder on 8-channel input (the encoder is frozen).
    run("BITEMPORAL PHASE 1",
        [PY, "scripts/03_train.py", "--phase", "1", "--bitemporal",
         "--epochs", str(args.p1_epochs), "--batch-size", bs])

    # Step 2: fine-tune the whole network, starting from phase 1's best weights.
    run("BITEMPORAL PHASE 2",
        [PY, "scripts/03_train.py", "--phase", "2", "--bitemporal",
         "--epochs", str(args.p2_epochs), "--batch-size", bs,
         "--init", "models/bitemporal_phase1_best.pth"])

    # Step 3: score the final model on the honest spatial test set, picking the
    # decision threshold on validation (--sweep).
    run("BITEMPORAL EVALUATION",
        [PY, "scripts/04_evaluate.py", "--checkpoint", "models/bitemporal_phase2_best.pth",
         "--split", "spatial", "--bitemporal", "--sweep"])

    # Step 4: cross-check the predictions against the independent MapBiomas
    # reference, to show how much of the error is reference noise.
    run("SECOND-REFERENCE",
        [PY, "scripts/13_second_reference.py",
         "--checkpoint", "models/bitemporal_phase2_best.pth", "--n", str(args.second_ref_n)])

    print(f"\nBITEMPORAL PIPELINE COMPLETE in {(time.time() - t0) / 60:.1f} min total", flush=True)


if __name__ == "__main__":
    main()
