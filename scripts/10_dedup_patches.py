"""Remove residual spatial overlaps from the newly downloaded subsets.

The original downloader screened candidates with a Euclidean separation, which
let diagonally adjacent patches clip at the corners. This pass guarantees that
no patch in a "removable" subset overlaps ANY kept patch.

Policy:
- Protected subsets (default: the original corpus low_deforestation,
  high_deforestation, extra_random) are never removed. Their internal overlaps
  are pre-existing, documented, and handled by the spatial split.
- For every removable patch, if its footprint overlaps any already-kept patch
  it is moved to data/archive/dedup_removed/<subset>/ (image + mask), not
  deleted, for full traceability.

Then rebuilds data/patch_registry.csv and data/manifest.csv.

  python scripts/10_dedup_patches.py
  python scripts/10_dedup_patches.py --protect low_deforestation high_deforestation extra_random
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import catalog

ARCHIVE = config.DATA_DIR / "archive" / "dedup_removed"
DEFAULT_PROTECTED = ["low_deforestation", "high_deforestation", "extra_random"]


def _load_patches():
    """All patches as (subset, file, (lon_min, lat_min, lon_max, lat_max))."""
    catalog.build_manifest(verbose=False)
    with open(catalog.MANIFEST_CSV, newline="") as f:
        return [(r["subset"], r["file"],
                 (float(r["lon_min"]), float(r["lat_min"]),
                  float(r["lon_max"]), float(r["lat_max"])))
                for r in csv.DictReader(f)]


def _overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protect", nargs="*", default=DEFAULT_PROTECTED,
                        help="subsets that are never removed")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config.refresh_subsets()
    patches = _load_patches()
    protected = [p for p in patches if p[0] in args.protect]
    removable = [p for p in patches if p[0] not in args.protect]
    print(f"{len(patches)} patches: {len(protected)} protected, {len(removable)} removable")

    # All protected patches are kept up front (even if they overlap each other).
    kept = list(protected)
    to_remove = []
    for p in removable:
        if any(_overlap(p[2], k[2]) for k in kept):
            to_remove.append(p)
        else:
            kept.append(p)

    print(f"Patches to remove (overlap a kept patch): {len(to_remove)}")
    by_subset = {}
    for subset, fname, _ in to_remove:
        by_subset.setdefault(subset, []).append(fname)
    for subset, files in sorted(by_subset.items()):
        print(f"  {subset}: {len(files)}")

    if args.dry_run:
        print("\nDry run - nothing moved.")
        return
    if not to_remove:
        print("Nothing to remove.")
        return

    # Move offending image+mask pairs to the archive.
    for subset, fname, _ in to_remove:
        src_dir = config.TRAINING_SUBSETS[subset]
        dst_dir = ARCHIVE / subset
        (dst_dir / "images").mkdir(parents=True, exist_ok=True)
        (dst_dir / "masks").mkdir(parents=True, exist_ok=True)
        for kind in ("images", "masks"):
            src = src_dir / kind / fname
            if src.exists():
                shutil.move(str(src), str(dst_dir / kind / fname))

    # Prune coordinates.csv rows for removed files.
    for subset, files in by_subset.items():
        coords = config.TRAINING_SUBSETS[subset] / "coordinates.csv"
        if not coords.exists():
            continue
        rows = [r for r in csv.DictReader(open(coords)) if r["file"] not in set(files)]
        if rows:
            with open(coords, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

    print(f"\nMoved {len(to_remove)} patches to {ARCHIVE}")
    print("Rebuilding registry and manifest...")
    catalog.rebuild_registry()
    catalog.build_manifest()
    print("\nDone. Run scripts/06_spatial_audit.py to confirm.")


if __name__ == "__main__":
    main()
