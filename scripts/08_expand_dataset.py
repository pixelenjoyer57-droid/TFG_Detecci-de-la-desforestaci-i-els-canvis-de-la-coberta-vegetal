"""Run the full dataset enlargement plan (docs/IMPROVEMENT_PLAN.md, step 1).

Downloads five new multi-year subsets sequentially with overlap enforcement
against the global patch registry:

  data/high_2022      400 patches, 2022 labels, >= 1500 loss px
  data/high_2023      400 patches, 2023 labels, >= 1500 loss px
  data/moderate_2024  400 patches, 2024 labels, >= 300 loss px
  data/random_2022    300 patches, 2022 labels, unconstrained
  data/random_2023    300 patches, 2023 labels, unconstrained

Resume-safe: already-downloaded patches are kept and counted, so the script
can be re-run after an interruption and will only fetch what is missing.

  python scripts/08_expand_dataset.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import gee
from src.data.downloader import download_subset

PLAN = [
    # (folder,          samples, year, min_loss_px)
    ("high_2022",       400, 2022, 1500),
    ("high_2023",       400, 2023, 1500),
    ("moderate_2024",   400, 2024, 300),
    ("random_2022",     300, 2022, 0),
    ("random_2023",     300, 2023, 0),
]


def main() -> None:
    gee.init_ee()
    t0 = time.time()
    total = 0
    for folder, samples, year, min_loss in PLAN:
        # Resolve to the organized folder if it already exists (so resuming a
        # high_* subset appends into data/patches/<cat>/<year> instead of
        # creating a duplicate flat folder); otherwise download flat and let
        # scripts/09 organize it afterwards.
        out_dir = config.subset_path(folder)
        img_dir = out_dir / "images"
        already = len(list(img_dir.glob("*.tif"))) if img_dir.is_dir() else 0
        missing = samples - already
        if missing <= 0:
            print(f"[{folder}] complete ({already}/{samples}), skipping")
            continue
        print(f"\n{'=' * 60}\n[{folder}] {already}/{samples}, need {missing} more "
              f"(elapsed {time.time() - t0:.0f}s)\n{'=' * 60}")
        total += download_subset(out_dir, missing, year, min_loss_px=min_loss,
                                 subset_name=folder)

    print(f"\nENLARGEMENT COMPLETE: {total} new patches in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
