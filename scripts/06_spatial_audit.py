"""Spatial audit of the training corpus: patch registry + leakage measurement.

Every exported GeoTIFF embeds its geotransform, so the geographic footprint of
each existing patch can be recovered. This script:

  1. Builds data/patch_registry.csv with the bounds and center of every patch
     in every training subset (used by the download script to enforce minimum
     separation for NEW patches).
  2. Measures spatial overlap between patches - within subsets and across
     subsets - and, critically, between the train and test sets of the random
     split, quantifying the data leakage of the original methodology.

  python scripts/06_spatial_audit.py
"""
import csv
import sys
from itertools import combinations
from pathlib import Path

import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.dataset import _list_subset, _split

REGISTRY = config.DATA_DIR / "patch_registry.csv"


def collect_patches():
    """Read the geographic bounds of every patch in every training subset."""
    rows = []
    for name, subset in config.TRAINING_SUBSETS.items():
        img_dir = subset / "images"
        if not img_dir.is_dir():
            continue
        for f in sorted(img_dir.glob("*.tif")):
            with rasterio.open(f) as src:
                b = src.bounds  # lon/lat (EPSG:4326 exports from GEE)
            rows.append({
                "subset": name, "file": f.name,
                "lon_min": b.left, "lat_min": b.bottom,
                "lon_max": b.right, "lat_max": b.top,
                "lon_center": (b.left + b.right) / 2,
                "lat_center": (b.bottom + b.top) / 2,
            })
    return rows


def boxes_overlap(a, b) -> bool:
    return not (a["lon_max"] <= b["lon_min"] or b["lon_max"] <= a["lon_min"]
                or a["lat_max"] <= b["lat_min"] or b["lat_max"] <= a["lat_min"])


def overlap_fraction(a, b) -> float:
    """Intersection area as a fraction of one patch's area."""
    w = min(a["lon_max"], b["lon_max"]) - max(a["lon_min"], b["lon_min"])
    h = min(a["lat_max"], b["lat_max"]) - max(a["lat_min"], b["lat_min"])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a["lon_max"] - a["lon_min"]) * (a["lat_max"] - a["lat_min"])
    return (w * h) / area


def main() -> None:
    print("Reading geographic bounds of all training patches...")
    rows = collect_patches()
    print(f"  {len(rows)} patches registered")

    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  registry written to {REGISTRY}")

    # ---- all overlapping pairs ----
    print("\nSearching for spatially overlapping patch pairs...")
    overlaps = []
    for a, b in combinations(rows, 2):
        if boxes_overlap(a, b):
            overlaps.append((a, b, overlap_fraction(a, b)))

    within = sum(1 for a, b, _ in overlaps if a["subset"] == b["subset"])
    across = len(overlaps) - within
    print(f"  total overlapping pairs: {len(overlaps)} "
          f"({within} within a subset, {across} across subsets)")

    # ---- leakage under the ORIGINAL random split ----
    print("\nMeasuring train/test leakage under the original random split...")
    split_of = {}
    for name, subset in config.TRAINING_SUBSETS.items():
        tr, va, te = _split(_list_subset(subset))
        for fname, _ in tr:
            split_of[(name, fname)] = "train"
        for fname, _ in va:
            split_of[(name, fname)] = "val"
        for fname, _ in te:
            split_of[(name, fname)] = "test"

    leaks = []
    for a, b, frac in overlaps:
        sa = split_of.get((a["subset"], a["file"]))
        sb = split_of.get((b["subset"], b["file"]))
        if sa != sb and "train" in (sa, sb):
            leaks.append((a, b, sa, sb, frac))

    print(f"  overlapping pairs that cross train/val/test boundaries: {len(leaks)}")
    eval_files = set()
    for a, b, sa, sb, _ in leaks:
        eval_files.add((a["subset"], a["file"]) if sa != "train" else (b["subset"], b["file"]))
    print(f"  distinct val/test patches sharing ground with a train patch: {len(eval_files)}")

    out = config.TABLES_DIR / "spatial_leakage_audit.csv"
    config.ensure_dirs()
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subset_a", "file_a", "split_a", "subset_b", "file_b",
                         "split_b", "overlap_fraction"])
        for a, b, frac in overlaps:
            writer.writerow([a["subset"], a["file"], split_of.get((a["subset"], a["file"])),
                             b["subset"], b["file"], split_of.get((b["subset"], b["file"])),
                             f"{frac:.3f}"])
    print(f"  full overlap table written to {out}")


if __name__ == "__main__":
    main()
