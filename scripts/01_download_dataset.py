"""Download training patches from Google Earth Engine (fast, overlap-safe).

Each sample is a ~7.7 km square in the Amazon basin AOI exported as:
  <out>/images/patch_N.tif  4-band HLS annual median composite (R,G,B,NIR)
  <out>/masks/patch_N.tif   binary Hansen loss mask for the target year

Speed: candidates are seeded on actual Hansen loss pixels (for stratified
subsets), screened in batches with a single reduceRegions call, and exported
by a thread pool. See src/data/downloader.py.

Overlap safety: candidates closer than --min-separation-km to ANY patch in
data/patch_registry.csv (or to each other) are rejected, so no two patches in
the corpus can ever overlap, across subsets, years, and sessions. Run
scripts/06_spatial_audit.py once first to register pre-existing patches.

Examples:
  python scripts/01_download_dataset.py --out data/high_2023 --samples 400 --year 2023 --min-loss-px 1500
  python scripts/01_download_dataset.py --out data/random_2024 --samples 300 --year 2024 --min-loss-px 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import gee
from src.data.downloader import download_subset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output dataset folder")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--year", type=int, default=2024, help="imagery + Hansen loss year")
    parser.add_argument("--min-loss-px", type=int, default=0,
                        help="minimum deforested pixels required to accept a patch")
    parser.add_argument("--min-separation-km", type=float, default=8.0,
                        help="minimum distance between patch centers (patch is ~7.7 km wide)")
    parser.add_argument("--workers", type=int, default=6, help="parallel downloads")
    parser.add_argument("--batch-size", type=int, default=60, help="candidates screened per GEE call")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    gee.init_ee()
    download_subset(args.out, args.samples, args.year,
                    min_loss_px=args.min_loss_px,
                    min_separation_km=args.min_separation_km,
                    workers=args.workers, batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
