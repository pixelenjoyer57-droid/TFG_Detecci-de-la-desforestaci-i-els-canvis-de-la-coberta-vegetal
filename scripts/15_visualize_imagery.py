"""Qualitative dataset visualizations for the report and the defense.

Produces three figures from the real patches:
  1. viz_nir_ndvi_story.png  : RGB vs near-infrared vs NDVI vs the Hansen mask,
     showing why NIR is the most useful band for separating forest from loss.
  2. viz_dataset_gallery.png : example patches per sampling category (high /
     moderate / low / random deforestation), with the loss mask overlaid.
  3. viz_bitemporal_change.png : year Y-1 vs year Y vs the NDVI change vs the
     Hansen mask, showing the before/after signal the bi-temporal model uses.

  python scripts/15_visualize_imagery.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.dataset import crop_or_pad, normalize_reflectance
from src.viz import display_rgb

S = config.PATCH_SIZE


def _read_reflectance(path):
    """Load a 4-band patch as raw file values (red, green, blue, nir).

    NDVI and the NIR percentile stretch are scale-invariant, so the raw values
    work directly for those. For the RGB display we pass these raw values to
    normalize_reflectance(), which applies the project scaling itself (passing
    already-scaled values would double-scale and saturate the image to white).
    """
    with rasterio.open(path) as src:
        data = crop_or_pad(src.read().astype(np.float32), S)
    return data


def _ndvi(refl):
    red, nir = refl[0], refl[3]
    denom = nir + red
    ndvi = np.zeros_like(red)
    ok = denom > 1e-6
    ndvi[ok] = (nir[ok] - red[ok]) / denom[ok]
    return ndvi


def _load_mask(path):
    with rasterio.open(path) as src:
        return crop_or_pad(src.read(1).astype(np.float32), S) > 0.5


def _pick_patches(subset_name, n, lo=2500, hi=20000):
    """Pick n patches from a subset whose loss-pixel count is in [lo, hi]."""
    base = config.subset_path(subset_name)
    img_dir = base / "images"
    if not img_dir.is_dir():
        return []
    scored = []
    for f in sorted(img_dir.glob("*.tif")):
        m = _load_mask(base / "masks" / f.name)
        c = int(m.sum())
        if lo <= c <= hi:
            scored.append((c, f.name, base))
    scored.sort(reverse=True)
    if not scored:
        return []
    idx = np.linspace(0, len(scored) - 1, min(n, len(scored))).astype(int)
    return [scored[i] for i in idx]


# ---------------------------------------------------------------------------
# 1. NIR / NDVI story
# ---------------------------------------------------------------------------
def fig_nir_ndvi(out):
    picks = (_pick_patches("high_2023", 4) or _pick_patches("high_deforestation", 4))
    if not picks:
        print("no patches for NIR figure"); return
    n = len(picks)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.25 * n))
    cols = ["RGB (what the eye sees)", "Near-infrared (NIR) only",
            "NDVI (vegetation index)", "Deforestation label (Hansen)"]
    for j, (_c, fname, base) in enumerate(picks):
        refl = _read_reflectance(base / "images" / fname)
        ndvi = _ndvi(refl)
        mask = _load_mask(base / "masks" / fname)
        axes[j, 0].imshow(display_rgb(normalize_reflectance(refl)))
        # NIR alone: percentile stretch so the band is visible
        nir = refl[3]
        p2, p98 = np.percentile(nir, [2, 98])
        axes[j, 1].imshow(np.clip((nir - p2) / (p98 - p2 + 1e-6), 0, 1), cmap="gray")
        im = axes[j, 2].imshow(ndvi, cmap="RdYlGn", vmin=-0.1, vmax=0.9)
        axes[j, 3].imshow(mask, cmap="Reds", vmin=0, vmax=1)
        for k in range(4):
            axes[j, k].set_xticks([]); axes[j, k].set_yticks([])
            if j == 0:
                axes[j, k].set_title(cols[k], fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=axes[:, 2], fraction=0.025, pad=0.01, label="NDVI")
    fig.suptitle("Why near-infrared matters: forest is bright in NIR and high in NDVI; "
                 "cleared ground is dark and low", fontsize=14, fontweight="bold", y=0.995)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out.name)


# ---------------------------------------------------------------------------
# 2. Stratified gallery
# ---------------------------------------------------------------------------
def fig_gallery(out):
    rows = [("High deforestation", "high_2023", 1500, 40000),
            ("Moderate deforestation", "moderate_2024", 300, 1500),
            ("Original (low) set", "low_deforestation", 0, 100000),
            ("Random (mostly intact forest)", "random_2023", 0, 100000)]
    ncol = 3
    fig, axes = plt.subplots(len(rows), ncol, figsize=(11, 3.4 * len(rows)))
    for i, (label, subset, lo, hi) in enumerate(rows):
        picks = _pick_patches(subset, ncol, lo, hi)
        if not picks:  # fall back to any patches from the subset
            base = config.subset_path(subset)
            fs = sorted((base / "images").glob("*.tif"))[:ncol] if (base / "images").is_dir() else []
            picks = [(0, f.name, base) for f in fs]
        for k in range(ncol):
            ax = axes[i, k]
            ax.set_xticks([]); ax.set_yticks([])
            if k < len(picks):
                _c, fname, base = picks[k]
                rgb = display_rgb(normalize_reflectance(_read_reflectance(base / "images" / fname)))
                ax.imshow(rgb)
                mask = _load_mask(base / "masks" / fname)
                overlay = np.zeros((*mask.shape, 4))
                overlay[mask] = (1, 0, 0, 0.45)   # deforestation in translucent red
                ax.imshow(overlay)
            if k == 0:
                ax.set_ylabel(label, fontsize=11, fontweight="bold")
    fig.suptitle("Stratified dataset: example patches per sampling category "
                 "(deforestation label overlaid in red)", fontsize=13, fontweight="bold", y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out.name)


# ---------------------------------------------------------------------------
# 3. Bi-temporal change
# ---------------------------------------------------------------------------
def fig_bitemporal(out):
    base = config.subset_path("high_2023")
    prev_dir = base / config.PREV_IMAGES_DIRNAME
    if not prev_dir.is_dir():
        print("no bi-temporal data; skipping change figure"); return
    picks = [p for p in _pick_patches("high_2023", 8)
             if (prev_dir / p[1]).exists()][:3]
    if not picks:
        print("no bi-temporal patches for change figure"); return
    n = len(picks)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.25 * n))
    cols = ["Year Y-1 (before)", "Year Y (after)",
            "NDVI change (after minus before)", "Deforestation label (Hansen)"]
    for j, (_c, fname, _b) in enumerate(picks):
        cur = _read_reflectance(base / "images" / fname)
        prev = _read_reflectance(prev_dir / fname)
        dndvi = _ndvi(cur) - _ndvi(prev)
        mask = _load_mask(base / "masks" / fname)
        axes[j, 0].imshow(display_rgb(normalize_reflectance(prev)))
        axes[j, 1].imshow(display_rgb(normalize_reflectance(cur)))
        im = axes[j, 2].imshow(dndvi, cmap="RdBu", vmin=-0.6, vmax=0.6)  # red = vegetation lost
        axes[j, 3].imshow(mask, cmap="Reds", vmin=0, vmax=1)
        for k in range(4):
            axes[j, k].set_xticks([]); axes[j, k].set_yticks([])
            if j == 0:
                axes[j, k].set_title(cols[k], fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=axes[:, 2], fraction=0.025, pad=0.01, label="NDVI drop (red)")
    fig.suptitle("The before/after signal: deforestation appears as a drop in NDVI "
                 "between the two years (red), which a single image cannot show",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out.name)


if __name__ == "__main__":
    config.ensure_dirs()
    fig_nir_ndvi(config.FIGURES_DIR / "viz_nir_ndvi_story.png")
    fig_gallery(config.FIGURES_DIR / "viz_dataset_gallery.png")
    fig_bitemporal(config.FIGURES_DIR / "viz_bitemporal_change.png")
