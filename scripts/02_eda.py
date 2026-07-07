"""Global Exploratory Data Analysis over the training corpus.

Produces the four EDA figures used in the thesis:
  1. NDVI separability (KDE of forest vs deforestation)
  2. Mean spectral signature per band (the NIR divergence)
  3. Radiometric boxplots per band
  4. Global class imbalance pie chart
"""
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import seaborn as sns
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config

sns.set_theme(style="whitegrid")

PALETTE = {"Intact Forest": "darkgreen", "Deforestation (Logging)": "darkred"}


def collect_pixel_samples(max_per_subset: int = 300, sample_frac: float = 0.1) -> pd.DataFrame:
    rows = {k: [] for k in ("Red", "Green", "Blue", "NIR", "NDVI", "Class")}
    rng = np.random.default_rng(config.SEED)

    for name, subset in config.TRAINING_SUBSETS.items():
        img_dir, mask_dir = subset / "images", subset / "masks"
        if not img_dir.is_dir():
            print(f"Warning: missing subset {subset}")
            continue
        files = sorted(f for f in os.listdir(img_dir) if f.endswith(".tif"))[:max_per_subset]
        print(f"Sampling pixels from {len(files)} patches of '{name}'...")

        for f in tqdm(files):
            with rasterio.open(img_dir / f) as src:
                data = src.read().astype(float) * config.REFLECTANCE_SCALE
            with rasterio.open(mask_dir / f) as src:
                mask = src.read(1)

            r, g, b, nir = data[0], data[1], data[2], data[3]
            h = min(r.shape[0], mask.shape[0])
            w = min(r.shape[1], mask.shape[1])
            r, g, b, nir, mask = r[:h, :w], g[:h, :w], b[:h, :w], nir[:h, :w], mask[:h, :w]

            denom = nir + r
            ndvi = np.zeros_like(r)
            ndvi[denom > 0] = (nir[denom > 0] - r[denom > 0]) / denom[denom > 0]

            keep = (r > 0) & (g > 0) & (rng.random(r.shape) < sample_frac)
            rows["Red"].extend(r[keep])
            rows["Green"].extend(g[keep])
            rows["Blue"].extend(b[keep])
            rows["NIR"].extend(nir[keep])
            rows["NDVI"].extend(ndvi[keep])
            rows["Class"].extend(mask[keep])

    df = pd.DataFrame(rows)
    df["Label"] = df["Class"].map({0: "Intact Forest", 1: "Deforestation (Logging)"})
    return df


def true_class_fraction() -> dict:
    """True per-pixel class balance over EVERY mask in the corpus.

    The pixel sample above takes an equal number of patches per subset, which
    over-represents the deforestation-heavy subsets. For the class-imbalance
    figure we instead count all loss pixels against all pixels across the whole
    corpus, which is the honest, patch-weighted imbalance the model actually sees.
    """
    pos = tot = 0
    for _name, subset in config.TRAINING_SUBSETS.items():
        mask_dir = subset / "masks"
        if not mask_dir.is_dir():
            continue
        for f in sorted(mask_dir.glob("*.tif")):
            with rasterio.open(f) as src:
                m = src.read(1)
            pos += int((m > 0).sum())
            tot += int(m.size)
    defor = 100.0 * pos / tot
    return {"Intact Forest": 100.0 - defor, "Deforestation (Logging)": defor}


def main() -> None:
    config.ensure_dirs()
    df = collect_pixel_samples()
    print(f"\n{len(df):,} pixel samples collected. Generating figures...")

    # 1. NDVI separability
    plt.figure(figsize=(10, 6))
    sns.kdeplot(data=df, x="NDVI", hue="Label", fill=True, palette=PALETTE)
    plt.title("Class Separability based on NDVI Index", fontsize=16, fontweight="bold")
    plt.xlim(-0.2, 1.0)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "eda_1_ndvi_separability.png", dpi=300)
    plt.close()

    # 2. Spectral signature
    plt.figure(figsize=(10, 6))
    bands = ["Blue", "Green", "Red", "NIR"]
    plt.plot(bands, df[df["Class"] == 0][bands].mean(), marker="o", color="darkgreen",
             linewidth=3, markersize=8, label="Intact Forest")
    plt.plot(bands, df[df["Class"] == 1][bands].mean(), marker="s", color="darkred",
             linewidth=3, markersize=8, label="Deforestation (Logging)")
    plt.axvspan(2.8, 3.2, color="yellow", alpha=0.2, label="Divergence Zone (NIR)")
    plt.title("Mean Spectral Signature: The Importance of Near-Infrared",
              fontsize=16, fontweight="bold")
    plt.ylabel("Reflectance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "eda_2_spectral_signature.png", dpi=300)
    plt.close()

    # 3. Radiometric boxplots
    plt.figure(figsize=(12, 6))
    melted = pd.melt(df, id_vars=["Label"], value_vars=["Red", "Green", "Blue", "NIR"],
                     var_name="Band", value_name="Reflectance")
    sns.boxplot(x="Band", y="Reflectance", hue="Label", data=melted,
                palette=PALETTE, fliersize=0.5)
    plt.axvspan(2.5, 3.5, color="yellow", alpha=0.2)
    plt.title("Radiometric Distribution: RGB Overlap vs NIR Separation",
              fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "eda_3_radiometric_boxplot.png", dpi=300)
    plt.close()

    # 4. Class imbalance (true per-pixel fraction over the whole corpus)
    plt.figure(figsize=(8, 8))
    frac = true_class_fraction()
    plt.pie(list(frac.values()), labels=list(frac.keys()), autopct="%1.2f%%", startangle=90,
            colors=["#2ecc71", "#e74c3c"], wedgeprops=dict(width=0.4, edgecolor="w"),
            textprops={"fontsize": 14, "fontweight": "bold"})
    plt.title("Global Class Imbalance (per pixel, full corpus)", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "eda_4_class_imbalance.png", dpi=300)
    plt.close()

    print(f"EDA figures written to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
