"""Step-by-step deforestation evolution figures, 2022-2025.

This is a cleaner companion to scripts/05. Instead of colour-coding every year
on a single image (which gets crowded and hard to read), it shows the evolution
one year at a time: a horizontal strip with one panel per year, in which the
CUMULATIVE deforestation detected up to that year is overlaid on that year's
composite in a single consistent colour. Read left to right, the cleared area
visibly grows step by step.

It uses the bi-temporal model: the new loss in year Y is model(year Y, year Y-1),
and the cumulative map up to year Y is the union of the per-year detections.

  python scripts/16_evolution_stepwise.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.dataset import crop_or_pad, normalize_reflectance
from src.model.attention_resunet import load_checkpoint
from src.viz import display_rgb

YEARS = [2022, 2023, 2024, 2025]
HANSEN_YEARS = [2022, 2023, 2024]            # years that have a Hansen reference
LOSS_COLOR = "#d73027"                        # one consistent red for all years
BITEMPORAL_CHECKPOINT = config.MODELS_DIR / "bitemporal_phase2_best.pth"


def _load_composite(path):
    with rasterio.open(path) as src:
        img = src.read().astype(np.float32)
    return normalize_reflectance(crop_or_pad(img, config.PATCH_SIZE))


@torch.no_grad()
def _predict_bitemporal(model, device, cur, prev, threshold):
    """Loss in year Y = model(year Y stacked over year Y-1), as in training."""
    stacked = np.concatenate([cur, prev], axis=0)
    tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)
    prob = model(tensor)[0, 0].cpu().numpy()
    return prob > threshold


def _overlay(ax, rgb, mask, color, alpha=0.62):
    ax.imshow(rgb)
    layer = np.zeros((*mask.shape, 4))
    rgba = matplotlib.colors.to_rgba(color)
    layer[mask] = (*rgba[:3], alpha)
    ax.imshow(layer)
    ax.axis("off")


def stepwise_figure(site, composites, cum_preds):
    """Top row: yearly composite. Bottom row: cumulative detected loss to date."""
    fig, axes = plt.subplots(2, len(YEARS), figsize=(5 * len(YEARS), 10.4))
    fig.suptitle(f"Deforestation evolution at study site {site}, step by step "
                 f"(cumulative detected loss)", fontsize=18, fontweight="bold", y=0.98)

    for i, y in enumerate(YEARS):
        rgb = display_rgb(composites[y])
        axes[0, i].imshow(rgb)
        axes[0, i].set_title(f"HLS composite {y}", fontsize=14, fontweight="bold")
        axes[0, i].axis("off")

        _overlay(axes[1, i], rgb, cum_preds[y], LOSS_COLOR)
        tag = "" if y in HANSEN_YEARS else "  (beyond Hansen reference)"
        area = float(np.sum(cum_preds[y])) * config.PIXEL_AREA_HA
        axes[1, i].set_title(f"Detected loss up to {y}{tag}\n{area:,.0f} ha cumulative",
                             fontsize=12, color="darkred", fontweight="bold", pad=8)

    # one shared explanatory note
    fig.text(0.5, 0.02,
             "Each panel adds that year's newly detected deforestation to the previous ones, "
             "so the red area only grows. Same colour every year, one image per year: no overlap.",
             ha="center", fontsize=11, style="italic", color="#444444")
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    fig.subplots_adjust(hspace=0.16)
    out = config.FIGURES_DIR / f"temporal_site{site}_stepwise.png"
    fig.savefig(out, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {out.name}")


def main():
    config.ensure_dirs()
    sites = sorted(d for d in config.TEMPORAL_DIR.glob("site_*") if (d / "meta.json").exists())
    if not sites:
        print(f"No sites in {config.TEMPORAL_DIR}; run scripts/05 download first.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading bi-temporal checkpoint ({BITEMPORAL_CHECKPOINT.name}) on {device}...")
    model = load_checkpoint(BITEMPORAL_CHECKPOINT, device)

    for site_dir in sites:
        meta = json.loads((site_dir / "meta.json").read_text())
        site = meta["site"]
        if not (site_dir / "hls_2021.tif").exists():
            print(f"  site_{site}: missing hls_2021 (prev), skipping"); continue
        comp = {y: _load_composite(site_dir / f"hls_{y}.tif") for y in [2021] + YEARS}

        # per-year change, then accumulate into a growing cumulative mask
        cum = np.zeros(comp[2022].shape[1:], dtype=bool)
        cum_preds = {}
        for y in YEARS:
            new = _predict_bitemporal(model, device, comp[y], comp[y - 1], 0.5)
            cum = cum | new
            cum_preds[y] = cum.copy()
        print(f"=== site_{site} ===")
        stepwise_figure(site, comp, cum_preds)


if __name__ == "__main__":
    main()
