"""Transparent five-year deforestation prediction (2021-2025) at the study sites.

For each site this draws three rows, one column per year:
  1. the satellite composite for that year (what the landscape looked like);
  2. the model's CUMULATIVE detected deforestation up to that year, in red;
  3. the Hansen reference, cumulative, for the years it covers.

The point is to be honest about what is checkable and what is not. Hansen covers
loss through 2024, so 2021 to 2024 can be compared directly against row 3; 2025
has no reference yet, so its prediction is the model's forecast, marked clearly.
This is exactly the operational case the project is for: estimating a year before
the official products exist.

The per-year change is computed by the bi-temporal model as model(year Y, year
Y-1), so 2021 needs the year-2020 composite; if it is missing the script downloads
it from Earth Engine, which keeps the figure reproducible.

  python scripts/19_five_year_forecast.py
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

YEARS = [2021, 2022, 2023, 2024, 2025]      # the five predicted years
HANSEN_THROUGH = 2024                         # Hansen v1.13 covers loss up to here
LOSS_COLOR = "#e23b27"                        # one consistent red for detected loss
REF_COLOR = "#7a0177"                         # a distinct colour for the Hansen reference
CKPT = config.MODELS_DIR / "bitemporal_phase2_best.pth"


def _load_composite(path):
    with rasterio.open(path) as src:
        return normalize_reflectance(crop_or_pad(src.read().astype(np.float32), config.PATCH_SIZE))


def _load_hansen(path):
    with rasterio.open(path) as src:
        return crop_or_pad(src.read(1).astype(np.int32), config.PATCH_SIZE)


@torch.no_grad()
def _predict(model, device, cur, prev, threshold=0.6):
    stacked = np.concatenate([cur, prev], axis=0)
    prob = model(torch.from_numpy(stacked).unsqueeze(0).to(device))[0, 0].cpu().numpy()
    return prob > threshold


def _ensure_2020(site_dir, meta):
    """Download the 2020 composite (the prev for 2021) if it is missing."""
    p = site_dir / "hls_2020.tif"
    if p.exists():
        return
    from src.data import gee
    gee.init_ee()
    roi = gee.make_roi(meta["lon"], meta["lat"])
    print(f"  downloading hls_2020 for {site_dir.name} ...")
    gee.export_image(gee.annual_hls_composite(roi, 2020), p, roi)


def _overlay(ax, rgb, mask, color, alpha=0.6):
    ax.imshow(rgb)
    layer = np.zeros((*mask.shape, 4))
    rgba = matplotlib.colors.to_rgba(color)
    layer[mask] = (*rgba[:3], alpha)
    ax.imshow(layer)
    ax.set_xticks([]); ax.set_yticks([])


def site_figure(site, comp, cum_model, cum_ref):
    fig, axes = plt.subplots(3, len(YEARS), figsize=(4.4 * len(YEARS), 13.2))
    fig.suptitle(f"Five-year deforestation prediction at study site {site} (2021-2025)",
                 fontsize=19, fontweight="bold", y=0.975)
    row_titles = ["Satellite image", "Model prediction\n(cumulative loss)",
                  "Reference (Hansen)\n(cumulative loss)"]
    for r, rt in enumerate(row_titles):
        axes[r, 0].set_ylabel(rt, fontsize=13, fontweight="bold", labelpad=12)

    for c, y in enumerate(YEARS):
        forecast = y > HANSEN_THROUGH
        rgb = display_rgb(comp[y])
        # row 1: composite
        axes[0, c].imshow(rgb); axes[0, c].set_xticks([]); axes[0, c].set_yticks([])
        tag = "  (FORECAST)" if forecast else ""
        axes[0, c].set_title(f"{y}{tag}", fontsize=15, fontweight="bold",
                             color=("#b3261e" if forecast else "black"))
        # row 2: model cumulative prediction
        ha = float(np.sum(cum_model[y])) * config.PIXEL_AREA_HA
        _overlay(axes[1, c], rgb, cum_model[y], LOSS_COLOR)
        axes[1, c].set_title(f"{ha:,.0f} ha", fontsize=12, color="#b3261e", fontweight="bold")
        # row 3: Hansen reference, or a clear "no reference" placeholder for 2025
        if forecast:
            axes[2, c].imshow(rgb); axes[2, c].set_xticks([]); axes[2, c].set_yticks([])
            axes[2, c].text(0.5, 0.5, "no reference\nyet", transform=axes[2, c].transAxes,
                            ha="center", va="center", fontsize=15, fontweight="bold",
                            color="white", bbox=dict(boxstyle="round", fc="#777", ec="none"))
        else:
            rha = float(np.sum(cum_ref[y])) * config.PIXEL_AREA_HA
            _overlay(axes[2, c], rgb, cum_ref[y], REF_COLOR)
            axes[2, c].set_title(f"{rha:,.0f} ha", fontsize=12, color=REF_COLOR, fontweight="bold")

    fig.text(0.5, 0.012,
             "Years 2021-2024 can be checked directly against the Hansen reference (bottom row); "
             "2025 has no reference yet, so its map is the model's forecast.\n"
             "Each panel adds that year's newly detected loss to the previous years, so the red "
             "area only grows.",
             ha="center", fontsize=11.5, style="italic", color="#444")
    plt.tight_layout(rect=[0.02, 0.03, 1, 0.955])
    out = config.FIGURES_DIR / f"forecast_5yr_site{site}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {out.name}")


def main():
    config.ensure_dirs()
    sites = sorted(d for d in config.TEMPORAL_DIR.glob("site_*") if (d / "meta.json").exists())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading bi-temporal model on {device}...")
    model = load_checkpoint(CKPT, device)

    for site_dir in sites:
        meta = json.loads((site_dir / "meta.json").read_text())
        site = meta["site"]
        _ensure_2020(site_dir, meta)
        comp = {y: _load_composite(site_dir / f"hls_{y}.tif") for y in [2020] + YEARS}
        lossyear = _load_hansen(site_dir / "hansen_lossyear.tif")

        cum_model, cum_ref, cm, cr = {}, {}, None, None
        for y in YEARS:
            new = _predict(model, device, comp[y], comp[y - 1])
            cm = new if cm is None else (cm | new)
            cum_model[y] = cm.copy()
            if y <= HANSEN_THROUGH:
                ref = (lossyear >= 21) & (lossyear <= y - 2000)   # cumulative 2021..y
                cum_ref[y] = ref
        print(f"=== site_{site} ===")
        site_figure(site, comp, cum_model, cum_ref)


if __name__ == "__main__":
    main()
