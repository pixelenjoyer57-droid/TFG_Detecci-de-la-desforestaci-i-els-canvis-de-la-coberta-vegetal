"""Second-reference comparison: model vs Hansen vs MapBiomas.

Hansen is one imperfect reference (year attribution only ~75% correct). To show
how much of the model's "disagreement" is reference-specific rather than model
error, this compares three binary loss maps on a sample of spatial-test patches:

  - model prediction (the trained checkpoint)
  - Hansen loss for year Y   (the training reference)
  - MapBiomas-derived loss   (independent: forest(Y-1) AND not forest(Y),
                              MapBiomas Collection 10 LULC)

and reports pairwise agreement (micro IoU / F1) for model-vs-Hansen,
model-vs-MapBiomas, and Hansen-vs-MapBiomas. If the two references disagree
with each other about as much as the model disagrees with either, the ceiling
is reference noise, not the model.

  python scripts/13_second_reference.py --checkpoint models/bitemporal_phase2_best.pth --n 80

MapBiomas masks are cached under data/second_ref/mapbiomas/ (resumable).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import gee
from src.data.catalog import MANIFEST_CSV, build_manifest
from src.data.dataset import create_spatial_dataloaders, crop_or_pad, normalize_reflectance
from src.model.attention_resunet import load_checkpoint

MAPBIOMAS_ASSET = "projects/mapbiomas-public/assets/brazil/lulc/v1"
# MapBiomas Collection 10 natural-forest classes (Forest Formation, Savanna,
# Mangrove, Flooded Forest, Wooded Restinga).
FOREST_CLASSES = [3, 4, 5, 6, 49]
CACHE = config.DATA_DIR / "second_ref" / "mapbiomas"


def mapbiomas_loss_image(roi, year):
    """Build an independent loss map from MapBiomas land-cover (NOT from Hansen).

    Concept: a second, independently-produced reference lets us tell apart real
    model error from reference noise. MapBiomas gives a land-cover class per pixel
    per year, so we define deforestation the change-detection way: a pixel that
    was forest in year Y-1 and is no longer forest in year Y.
    """
    import ee

    col = ee.ImageCollection(MAPBIOMAS_ASSET)
    prev = col.filterMetadata("year", "equals", year - 1).mosaic().clip(roi)
    cur = col.filterMetadata("year", "equals", year).mosaic().clip(roi)
    to = [1] * len(FOREST_CLASSES)
    forest_prev = prev.remap(FOREST_CLASSES, to, 0)   # 1 where it was forest in Y-1
    forest_cur = cur.remap(FOREST_CLASSES, to, 0)     # 1 where it is forest in Y
    return forest_prev.And(forest_cur.Not()).toByte()  # forest(Y-1) AND not forest(Y)


def counts(a, b):
    """Symmetric agreement counts between two binary maps (a vs b)."""
    a = a.astype(bool)
    b = b.astype(bool)
    tp = float(np.sum(a & b))
    fp = float(np.sum(a & ~b))
    fn = float(np.sum(~a & b))
    return tp, fp, fn


def metrics(tp, fp, fn):
    eps = 1e-6
    iou = tp / (tp + fp + fn + eps)
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    f1 = 2 * p * r / (p + r + eps)
    return iou, f1


def agree(a, b):
    return metrics(*counts(a, b))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(config.MODELS_DIR / "bitemporal_phase2_best.pth"))
    parser.add_argument("--n", type=int, default=80, help="number of test patches to sample")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    config.ensure_dirs()
    CACHE.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_CSV.exists():
        build_manifest(verbose=False)

    # manifest lookups: (subset_name, file) -> center+year ; subset_dir -> name
    meta = {(r["subset"], r["file"]): r for r in csv.DictReader(open(MANIFEST_CSV))}
    dir_to_name = {str(config.subset_path(n)): n for n in config.SUBSET_META}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(args.checkpoint, device)
    bitemporal = model.conv1.weight.shape[1] == 8
    print(f"Checkpoint {Path(args.checkpoint).name} ({'bi-temporal' if bitemporal else 'single'}) on {device}")

    # spatial test patches
    _, _, test_loader = create_spatial_dataloaders(batch_size=1, bitemporal=False, verbose=False)
    test_files = list(test_loader.dataset.file_list)
    rng = np.random.default_rng(config.SEED)
    rng.shuffle(test_files)
    test_files = test_files[: args.n]

    gee.init_ee()
    rows = []
    glob = {"mh": [0.0, 0.0, 0.0], "mm": [0.0, 0.0, 0.0], "hm": [0.0, 0.0, 0.0]}
    skipped = 0
    for fname, base in test_files:
        name = dir_to_name.get(base)
        rec = meta.get((name, fname))
        if rec is None:
            skipped += 1
            continue
        year = int(rec["year"])
        roi = gee.make_roi(float(rec["lon_center"]), float(rec["lat_center"]))

        # MapBiomas reference (cached)
        mb_path = CACHE / f"{name}__{fname}"
        if not mb_path.exists():
            try:
                gee.export_image(mapbiomas_loss_image(roi, year), mb_path, roi)
            except Exception as e:
                print(f"  MapBiomas export failed for {name}/{fname}: {e}")
                skipped += 1
                continue

        # model input
        base_p = Path(base)
        img = crop_or_pad(rasterio.open(base_p / "images" / fname).read().astype(np.float32),
                          config.PATCH_SIZE)
        if bitemporal:
            prev = crop_or_pad(rasterio.open(base_p / config.PREV_IMAGES_DIRNAME / fname).read()
                               .astype(np.float32), config.PATCH_SIZE)
            inp = np.concatenate([normalize_reflectance(img), normalize_reflectance(prev)], axis=0)
        else:
            inp = normalize_reflectance(img)
        with torch.no_grad():
            pred = model(torch.from_numpy(inp).unsqueeze(0).to(device))[0, 0].cpu().numpy()
        pred = pred > args.threshold

        hansen = crop_or_pad(rasterio.open(base_p / "masks" / fname).read(1).astype(np.float32),
                             config.PATCH_SIZE) > 0.5
        mb = crop_or_pad(rasterio.open(mb_path).read(1).astype(np.float32), config.PATCH_SIZE) > 0.5

        c_mh = counts(pred, hansen)
        c_mm = counts(pred, mb)
        c_hm = counts(hansen, mb)
        glob["mh"] = [a + b for a, b in zip(glob["mh"], c_mh)]
        glob["mm"] = [a + b for a, b in zip(glob["mm"], c_mm)]
        glob["hm"] = [a + b for a, b in zip(glob["hm"], c_hm)]
        rows.append((name, fname, metrics(*c_mh)[1], metrics(*c_mm)[1], metrics(*c_hm)[1],
                     metrics(*c_mh)[0], metrics(*c_mm)[0], metrics(*c_hm)[0]))

    if not rows:
        print("No patches evaluated.")
        return

    arr = np.array([r[2:] for r in rows], dtype=float)
    mean = arr.mean(axis=0)
    mic = {k: metrics(*v) for k, v in glob.items()}  # (iou, f1) per pairing
    print(f"\nEvaluated {len(rows)} patches ({skipped} skipped)\n")
    print(f"{'pairing':<22}{'F1 (micro)':>12}{'IoU (micro)':>13}{'F1 (patch-mean)':>17}")
    print(f"{'model vs Hansen':<22}{mic['mh'][1]:>12.3f}{mic['mh'][0]:>13.3f}{mean[0]:>17.3f}")
    print(f"{'model vs MapBiomas':<22}{mic['mm'][1]:>12.3f}{mic['mm'][0]:>13.3f}{mean[1]:>17.3f}")
    print(f"{'Hansen vs MapBiomas':<22}{mic['hm'][1]:>12.3f}{mic['hm'][0]:>13.3f}{mean[2]:>17.3f}")
    print("\nInterpretation: the model-vs-Hansen agreement is bounded by how much "
          "the two independent references (Hansen, MapBiomas) agree with EACH OTHER. "
          "If 'Hansen vs MapBiomas' is at or below 'model vs Hansen', the references "
          "disagree as much as the model does - most of the apparent error is "
          "reference noise / definitional difference, not model error.")

    out = config.TABLES_DIR / "second_reference_comparison.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "file", "f1_model_hansen", "f1_model_mapbiomas",
                    "f1_hansen_mapbiomas", "iou_model_hansen", "iou_model_mapbiomas",
                    "iou_hansen_mapbiomas"])
        w.writerows(rows)
    print(f"\nPer-patch table written to {out}")


if __name__ == "__main__":
    main()
