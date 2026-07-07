"""Multi-temporal deforestation evolution analysis, 2022-2025.

The trained Attention Res-UNet is applied independently to the annual HLS
composite of each year. A pixel is attributed to the FIRST year in which the
model detects it (first-detection map), which yields newly deforested area
per year in hectares (1 px = 0.09 ha at 30 m).

Years 2022-2024 are validated against the Hansen GFC lossyear reference
(v1.13 covers loss through 2024). 2025 has no reference yet: the model's
estimate demonstrates monitoring beyond the availability of ground truth.

Usage:
  python scripts/05_temporal_evolution.py download --sites 3
  python scripts/05_temporal_evolution.py analyze
  python scripts/05_temporal_evolution.py all --sites 3
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.dataset import crop_or_pad, normalize_reflectance
from src.model.attention_resunet import load_checkpoint
from src.viz import display_rgb

YEARS = [2022, 2023, 2024, 2025]
HANSEN_YEARS = [2022, 2023, 2024]  # years with reference labels available
YEAR_COLORS = {2022: "#ffd92f", 2023: "#fc8d62", 2024: "#d73027", 2025: "#7b3294"}
BEST_CHECKPOINT = config.CHECKPOINTS["phase2_1"]          # best single-image model
BITEMPORAL_CHECKPOINT = config.MODELS_DIR / "bitemporal_phase2_best.pth"
OUT_SUFFIX = ""  # set to "_bitemporal" by analyze() so variants don't clobber


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_sites(n_sites: int, min_loss_px: int, min_year_px: int, seed=None) -> None:
    from src.data import gee

    gee.init_ee()
    import ee  # noqa: F401 (initialized above)

    lossyear = gee.hansen_lossyear()
    rng = np.random.default_rng(seed)

    existing = sorted(config.TEMPORAL_DIR.glob("site_*"))
    site_idx = len(existing)
    found, attempts = 0, 0
    print(f"Searching for {n_sites} sites with progressive deforestation 2022-2024 "
          f"(total >= {min_loss_px} px, >= 2 years with >= {min_year_px} px)...")

    while found < n_sites:
        attempts += 1
        lon, lat = gee.random_amazon_point(rng)
        roi = gee.make_roi(lon, lat)

        total = gee.count_loss_pixels(roi, lossyear.gte(22).And(lossyear.lte(24)))
        if total < min_loss_px:
            print(f"  attempt {attempts}: skipped ({total} px in 2022-2024)")
            continue

        per_year = {y: gee.count_loss_pixels(roi, lossyear.eq(y - 2000)) for y in HANSEN_YEARS}
        years_with_activity = sum(1 for v in per_year.values() if v >= min_year_px)
        if years_with_activity < 2:
            print(f"  attempt {attempts}: skipped (loss concentrated in one year: {per_year})")
            continue

        site_dir = config.TEMPORAL_DIR / f"site_{site_idx}"
        site_dir.mkdir(parents=True, exist_ok=True)
        print(f"  attempt {attempts}: ACCEPTED site_{site_idx} at ({lon:.4f}, {lat:.4f}) "
              f"total={total} px, per-year={per_year}")

        try:
            gee.export_image(lossyear.toByte(), site_dir / "hansen_lossyear.tif", roi)
            for year in YEARS:
                print(f"    downloading HLS composite {year}...")
                gee.export_image(gee.annual_hls_composite(roi, year),
                                 site_dir / f"hls_{year}.tif", roi)
            meta = {"site": site_idx, "lon": lon, "lat": lat,
                    "hansen_loss_px_2022_2024": total,
                    "hansen_loss_px_per_year": per_year}
            (site_dir / "meta.json").write_text(json.dumps(meta, indent=2))
            found += 1
            site_idx += 1
        except Exception as e:
            print(f"    download error, discarding site: {e}")

    print(f"Done: {found} sites in {config.TEMPORAL_DIR}")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def _load_composite(path) -> np.ndarray:
    with rasterio.open(path) as src:
        img = src.read().astype(np.float32)
    return normalize_reflectance(crop_or_pad(img, config.PATCH_SIZE))


def _load_hansen(path) -> np.ndarray:
    with rasterio.open(path) as src:
        ly = src.read(1).astype(np.int32)
    return crop_or_pad(ly, config.PATCH_SIZE)


@torch.no_grad()
def _predict(model, device, img: np.ndarray, threshold: float) -> np.ndarray:
    tensor = torch.from_numpy(img).unsqueeze(0).to(device)
    prob = model(tensor)[0, 0].cpu().numpy()
    return prob > threshold


@torch.no_grad()
def _predict_bitemporal(model, device, cur, prev, threshold: float) -> np.ndarray:
    """Per-year loss = model(year Y stacked over year Y-1). Channel order
    [Y, Y-1] matches the training dataset. Both inputs are already normalized."""
    stacked = np.concatenate([cur, prev], axis=0)
    tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)
    prob = model(tensor)[0, 0].cpu().numpy()
    return prob > threshold


def _ensure_prev_composite(site_dir, meta) -> None:
    """Download the year-2021 composite (the 'prev' for 2022) if missing."""
    prev_path = site_dir / "hls_2021.tif"
    if prev_path.exists():
        return
    from src.data import gee

    gee.init_ee()
    roi = gee.make_roi(meta["lon"], meta["lat"])
    print(f"    downloading hls_2021 (bi-temporal prev) for site {meta['site']}...")
    gee.export_image(gee.annual_hls_composite(roi, 2021), prev_path, roi)


def _overlay(ax, rgb, mask, color, alpha=0.6):
    ax.imshow(rgb)
    layer = np.zeros((*mask.shape, 4))
    rgba = matplotlib.colors.to_rgba(color)
    layer[mask] = (*rgba[:3], alpha)
    ax.imshow(layer)


def _agreement(pred: np.ndarray, ref: np.ndarray) -> dict:
    tp = float(np.sum(pred & ref))
    fp = float(np.sum(pred & ~ref))
    fn = float(np.sum(~pred & ref))
    eps = 1e-6
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    return {"iou": tp / (tp + fp + fn + eps), "f1": 2 * p * r / (p + r + eps),
            "precision": p, "recall": r}


def analyze(threshold: float, bitemporal: bool = False) -> None:
    global OUT_SUFFIX
    OUT_SUFFIX = "_bitemporal" if bitemporal else ""
    config.ensure_dirs()
    sites = sorted(d for d in config.TEMPORAL_DIR.glob("site_*") if (d / "meta.json").exists())
    if not sites:
        print(f"No sites found in {config.TEMPORAL_DIR}. Run the 'download' step first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = BITEMPORAL_CHECKPOINT if bitemporal else BEST_CHECKPOINT
    print(f"Loading {'bi-temporal' if bitemporal else 'single-image'} checkpoint "
          f"({checkpoint.name}) on {device}...")
    model = load_checkpoint(checkpoint, device)  # auto-detects 4 vs 8 channels

    csv_rows = []
    totals_model = {y: 0.0 for y in YEARS}
    totals_hansen = {y: 0.0 for y in HANSEN_YEARS}

    for site_dir in sites:
        meta = json.loads((site_dir / "meta.json").read_text())
        site = meta["site"]
        print(f"\n=== site_{site} ({meta['lon']:.4f}, {meta['lat']:.4f}) ===")

        comp_years = ([2021] + YEARS) if bitemporal else YEARS
        if bitemporal:
            _ensure_prev_composite(site_dir, meta)
        composites = {y: _load_composite(site_dir / f"hls_{y}.tif") for y in comp_years}
        lossyear = _load_hansen(site_dir / "hansen_lossyear.tif")
        if bitemporal:
            # per-year change: model(year Y, year Y-1) -> "loss in Y" directly
            preds = {y: _predict_bitemporal(model, device, composites[y], composites[y - 1], threshold)
                     for y in YEARS}
        else:
            preds = {y: _predict(model, device, composites[y], threshold) for y in YEARS}

        # First-detection map: 0 = never detected, else the year of first detection.
        first_det = np.zeros(preds[YEARS[0]].shape, dtype=np.int32)
        for y in YEARS:
            newly = preds[y] & (first_det == 0)
            first_det[newly] = y

        hansen_masks = {y: lossyear == (y - 2000) for y in HANSEN_YEARS}

        for y in YEARS:
            new_px = int(np.sum(first_det == y))
            new_ha = new_px * config.PIXEL_AREA_HA
            totals_model[y] += new_ha
            h_px = int(np.sum(hansen_masks[y])) if y in HANSEN_YEARS else None
            h_ha = h_px * config.PIXEL_AREA_HA if h_px is not None else None
            if h_ha is not None:
                totals_hansen[y] += h_ha
            csv_rows.append({
                "site": site, "year": y,
                "model_new_px": new_px, "model_new_ha": round(new_ha, 2),
                "hansen_loss_px": h_px if h_px is not None else "",
                "hansen_loss_ha": round(h_ha, 2) if h_ha is not None else "",
            })
            h_str = f"{h_ha:8.1f} ha" if h_ha is not None else "  (no ref)"
            print(f"  {y}: model new {new_ha:8.1f} ha | Hansen {h_str}")

        # Cumulative agreement on the years where reference labels exist.
        model_cum = np.isin(first_det, HANSEN_YEARS)
        hansen_cum = np.isin(lossyear, [y - 2000 for y in HANSEN_YEARS])
        agree = _agreement(model_cum, hansen_cum)
        print(f"  cumulative 2022-2024 vs Hansen: IoU {agree['iou']:.3f} | F1 {agree['f1']:.3f} "
              f"| P {agree['precision']:.3f} | R {agree['recall']:.3f}")
        csv_rows.append({"site": site, "year": "2022-2024 agreement",
                         "model_new_px": f"IoU={agree['iou']:.3f}",
                         "model_new_ha": f"F1={agree['f1']:.3f}",
                         "hansen_loss_px": f"P={agree['precision']:.3f}",
                         "hansen_loss_ha": f"R={agree['recall']:.3f}"})

        _site_evolution_figure(site, composites, preds)
        _site_attribution_figure(site, composites, first_det, lossyear, csv_rows)

    # ---- aggregate outputs ----
    csv_path = config.TABLES_DIR / f"temporal_evolution_2022_2025{OUT_SUFFIX}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["site", "year", "model_new_px", "model_new_ha",
                                               "hansen_loss_px", "hansen_loss_ha"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nPer-site table written to {csv_path}")

    _aggregate_figure(totals_model, totals_hansen, len(sites))


def _site_evolution_figure(site, composites, preds):
    """Rows: RGB composite / RGB + model detection overlay. Columns: years."""
    fig, axes = plt.subplots(2, len(YEARS), figsize=(5 * len(YEARS), 10.5))
    fig.suptitle(f"Deforestation evolution 2022-2025 - site {site} (Attention Res-UNet)",
                 fontsize=18, fontweight="bold", y=0.98)

    for i, y in enumerate(YEARS):
        rgb = display_rgb(composites[y])
        axes[0, i].imshow(rgb)
        axes[0, i].set_title(f"HLS composite {y}", fontsize=14, fontweight="bold")
        axes[0, i].axis("off")

        _overlay(axes[1, i], rgb, preds[y], YEAR_COLORS[y])
        label = "model detection" if y in HANSEN_YEARS else "model detection (no reference yet)"
        axes[1, i].set_title(f"{y}: {label}", fontsize=12, color="darkred", fontweight="bold", pad=8)
        axes[1, i].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.subplots_adjust(hspace=0.14)
    out = config.FIGURES_DIR / f"temporal_site{site}_evolution{OUT_SUFFIX}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  figure saved: {out.name}")


def _site_attribution_figure(site, composites, first_det, lossyear, csv_rows):
    """(a) model first-detection map, (b) Hansen 2022-2024, (c) ha/year bars."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    fig.suptitle(f"Change attribution by year - site {site}",
                 fontsize=16, fontweight="bold", y=1.0)

    rgb = display_rgb(composites[YEARS[-1]])

    axes[0].imshow(rgb)
    layer = np.zeros((*first_det.shape, 4))
    for y in YEARS:
        rgba = matplotlib.colors.to_rgba(YEAR_COLORS[y])
        layer[first_det == y] = (*rgba[:3], 0.85)
    axes[0].imshow(layer)
    axes[0].set_title("Model: first-detection year", fontsize=13, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(rgb)
    layer = np.zeros((*lossyear.shape, 4))
    for y in HANSEN_YEARS:
        rgba = matplotlib.colors.to_rgba(YEAR_COLORS[y])
        layer[lossyear == (y - 2000)] = (*rgba[:3], 0.85)
    axes[1].imshow(layer)
    axes[1].set_title("Hansen GFC lossyear (2022-2024)", fontsize=13, fontweight="bold")
    axes[1].axis("off")

    legend = [Patch(facecolor=YEAR_COLORS[y], label=str(y)) for y in YEARS]
    axes[0].legend(handles=legend, loc="lower right", fontsize=10, framealpha=0.9)

    site_rows = [r for r in csv_rows if r["site"] == site and isinstance(r["year"], int)]
    model_ha = [r["model_new_ha"] for r in site_rows]
    hansen_ha = [r["hansen_loss_ha"] if r["hansen_loss_ha"] != "" else 0 for r in site_rows]
    x = np.arange(len(YEARS))
    width = 0.38
    bars1 = axes[2].bar(x - width / 2, model_ha, width, label="Model (new detections)",
                        color=[YEAR_COLORS[y] for y in YEARS], edgecolor="black")
    axes[2].bar(x + width / 2, hansen_ha, width, label="Hansen reference",
                color="#bbbbbb", edgecolor="black", hatch="//")
    axes[2].text(x[-1] + width / 2, max(max(model_ha), 1) * 0.04, "n/a", ha="center",
                 fontsize=10, fontweight="bold")
    axes[2].set_xticks(x, [str(y) for y in YEARS])
    axes[2].set_ylabel("Newly deforested area (ha)")
    axes[2].set_title("New deforestation per year", fontsize=13, fontweight="bold")
    axes[2].legend(fontsize=10)
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].bar_label(bars1, fmt="%.0f", fontsize=9)

    plt.tight_layout()
    out = config.FIGURES_DIR / f"temporal_site{site}_attribution{OUT_SUFFIX}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  figure saved: {out.name}")


def _aggregate_figure(totals_model, totals_hansen, n_sites):
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(YEARS))
    width = 0.38
    model_vals = [totals_model[y] for y in YEARS]
    hansen_vals = [totals_hansen.get(y, 0) for y in YEARS]

    bars1 = ax.bar(x - width / 2, model_vals, width, label="Model (new detections)",
                   color=[YEAR_COLORS[y] for y in YEARS], edgecolor="black")
    ax.bar(x + width / 2, hansen_vals, width, label="Hansen reference",
           color="#bbbbbb", edgecolor="black", hatch="//")
    ax.text(x[-1] + width / 2, max(max(model_vals), 1) * 0.04, "n/a", ha="center",
            fontsize=11, fontweight="bold")
    ax.bar_label(bars1, fmt="%.0f", fontsize=10)
    ax.set_xticks(x, [str(y) for y in YEARS])
    ax.set_ylabel("Newly deforested area (ha)")
    ax.set_title(f"Deforestation evolution 2022-2025 across {n_sites} study sites",
                 fontsize=15, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    out = config.FIGURES_DIR / f"temporal_aggregate_2022_2025{OUT_SUFFIX}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Aggregate figure saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("download", "analyze", "all"))
    parser.add_argument("--sites", type=int, default=3)
    parser.add_argument("--min-loss-px", type=int, default=1500,
                        help="min total Hansen loss px (2022-2024) per site")
    parser.add_argument("--min-year-px", type=int, default=150,
                        help="min loss px in a year for it to count as 'active'")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bitemporal", action="store_true",
                        help="use the bi-temporal model: per-year loss = model(year Y, year Y-1), "
                             "downloading the 2021 'prev' composite for each site as needed")
    args = parser.parse_args()

    if args.mode in ("download", "all"):
        download_sites(args.sites, args.min_loss_px, args.min_year_px, args.seed)
    if args.mode in ("analyze", "all"):
        analyze(args.threshold, bitemporal=args.bitemporal)


if __name__ == "__main__":
    main()
