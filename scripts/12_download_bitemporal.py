"""Download the bi-temporal inputs for every existing patch.

For each patch in data/manifest.csv it exports, into the patch's subset folder:
  images_prev/<file>  - the year Y-1 annual HLS composite (same footprint)
  lossyear/<file>     - the full Hansen lossyear band (0..24) for the patch

The ROI is reconstructed from the patch's stored bounds, so the year Y-1
composite is co-registered with the existing year Y image. Resumable
(skips patches whose two outputs already exist) and parallel.

  python scripts/12_download_bitemporal.py
  python scripts/12_download_bitemporal.py --workers 6
"""
import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import gee
from src.data.catalog import MANIFEST_CSV, build_manifest


def export_one(row):
    subset, fname, year = row["subset"], row["file"], int(row["year"])
    base = config.subset_path(subset)
    prev_path = base / config.PREV_IMAGES_DIRNAME / fname
    ly_path = base / config.LOSSYEAR_DIRNAME / fname
    if prev_path.exists() and ly_path.exists():
        return "skip"

    # Reconstruct the ORIGINAL ROI from the patch center (== the original
    # sampling point), not from the written raster bounds: this reproduces the
    # exact export geometry/grid so year Y-1 is pixel-aligned with year Y.
    roi = gee.make_roi(float(row["lon_center"]), float(row["lat_center"]))
    try:
        if not prev_path.exists():
            gee.export_image(gee.annual_hls_composite(roi, year - 1), prev_path, roi)
        if not ly_path.exists():
            gee.export_image(gee.hansen_lossyear().toByte().clip(roi), ly_path, roi)
        return "ok"
    except Exception as e:
        return f"err {e}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    gee.init_ee()
    if not MANIFEST_CSV.exists():
        build_manifest(verbose=False)
    rows = list(csv.DictReader(open(MANIFEST_CSV)))

    # ensure the two output subfolders exist for each subset
    for name in config.SUBSET_META:
        base = config.subset_path(name)
        (base / config.PREV_IMAGES_DIRNAME).mkdir(parents=True, exist_ok=True)
        (base / config.LOSSYEAR_DIRNAME).mkdir(parents=True, exist_ok=True)

    print(f"Bi-temporal download for {len(rows)} patches ({args.workers} workers)...")
    t0 = time.time()
    done = ok = skip = err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(export_one, r): r for r in rows}
        for fut in as_completed(futures):
            res = fut.result()
            done += 1
            if res == "ok":
                ok += 1
            elif res == "skip":
                skip += 1
            else:
                err += 1
                r = futures[fut]
                print(f"  {res}  ({r['subset']}/{r['file']})")
            if done % 100 == 0:
                print(f"  [bitemporal] {done}/{len(rows)} done "
                      f"(ok {ok}, skip {skip}, err {err}, {time.time() - t0:.0f}s)", flush=True)

    print(f"BITEMPORAL DOWNLOAD COMPLETE: {ok} new, {skip} skipped, {err} errors "
          f"in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
