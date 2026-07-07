"""Organize the corpus into data/patches/<category>/<year>/ and rebuild indexes.

Moves each flat subset folder (data/<subset>/) to its categorized, dated home
under data/patches/, following config.SUBSET_META:

    data/patches/
      high/     2022/  2023/  2024/   (images/ masks/ coordinates.csv)
      moderate/ 2024/
      low/      2023/
      random/   2022/  2023/  2024/

Then rebuilds data/patch_registry.csv and data/manifest.csv from the new
locations. Idempotent: subsets already organized are skipped.

DO NOT run while a download is in progress (it moves the folders being
written). Run scripts/06 afterwards to confirm zero overlaps.

  python scripts/09_organize_dataset.py
  python scripts/09_organize_dataset.py --manifest-only   # just refresh indexes
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import catalog


def move_subsets() -> int:
    moved = 0
    for name, (category, year, _note) in config.SUBSET_META.items():
        src = config.DATA_DIR / name
        dst = config.PATCHES_DIR / category / str(year)
        if dst.exists():
            if src.exists() and src.resolve() != dst.resolve():
                print(f"  {name}: target {dst.relative_to(config.DATA_DIR)} already "
                      f"exists; leaving flat folder in place (manual merge needed)")
            else:
                print(f"  {name}: already organized -> {dst.relative_to(config.DATA_DIR)}")
            continue
        if not src.exists():
            print(f"  {name}: no data found (skipped)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"  {name}: {src.relative_to(config.DATA_DIR)} -> "
              f"{dst.relative_to(config.DATA_DIR)}")
        moved += 1
    return moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-only", action="store_true",
                        help="only rebuild registry + manifest, do not move folders")
    args = parser.parse_args()

    if not args.manifest_only:
        print("Organizing subsets into data/patches/<category>/<year>/ ...")
        n = move_subsets()
        print(f"Moved {n} subset folder(s).\n")
        config.refresh_subsets()

    print("Rebuilding registry and manifest from current locations...")
    catalog.rebuild_registry()
    catalog.build_manifest()
    print("\nDone. Next: run scripts/06_spatial_audit.py to confirm zero overlaps.")


if __name__ == "__main__":
    main()
