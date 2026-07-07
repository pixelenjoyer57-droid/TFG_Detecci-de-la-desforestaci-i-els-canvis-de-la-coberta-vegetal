"""Central configuration: paths, Earth Engine assets, AOI and normalization constants.

Every script and module reads from here so that paths and magic numbers live in
exactly one place.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

# Training corpus subsets. The first three are the original 1,300-patch
# corpus (Progress Report II); the rest are the multi-year, overlap-free
# enlargement (docs/IMPROVEMENT_PLAN.md, downloaded with separation
# enforcement against data/patch_registry.csv).
#
# Each subset maps to a (category, year). The catalog/organize step
# (scripts/09_organize_dataset.py) physically arranges patches under
# data/patches/<category>/<year>/. SUBSET_META is the single source of truth
# for that arrangement and for the metadata manifest.
PATCHES_DIR = DATA_DIR / "patches"

SUBSET_META = {
    # subset name        (category,   year, note)
    # year is the TRUE data year (= the image composite year = modal Hansen
    # lossyear of the positive pixels), verified empirically. The original
    # corpus (low/high/extra) is 2023-vintage; high_deforestation and
    # extra_random share (category, year) with the enlargement's high_2023 /
    # random_2023, so they get an explicit folder override below to avoid a
    # path collision.
    "low_deforestation":  ("low",      2023, "300 original patches"),
    "high_deforestation": ("high",     2023, "500 original targeted (>=3000 loss px)"),
    "extra_random":       ("random",   2023, "500 original uniform random"),
    "high_2022":          ("high",     2022, "400 targeted (>=1500 loss px)"),
    "high_2023":          ("high",     2023, "400 targeted (>=1500 loss px)"),
    "moderate_2024":      ("moderate", 2024, "400 moderate (>=300 loss px)"),
    "random_2022":        ("random",   2022, "300 uniform random"),
    "random_2023":        ("random",   2023, "300 uniform random"),
}

# Explicit folder for subsets whose (category, year) would otherwise collide
# with another subset's computed path. Relative to DATA_DIR.
SUBSET_FOLDER_OVERRIDE = {
    "high_deforestation": "patches/high/2023_orig",
    "extra_random": "patches/random/2023_orig",
}


def subset_path(name: str):
    """Resolve a subset to its folder. Uses an explicit override when present;
    otherwise prefers the organized nested path data/patches/<category>/<year>/
    once it exists, falling back to the flat data/<name>/ folder. This lets the
    dataset transparently switch to the organized layout the moment scripts/09
    has moved the folders, with no other code change."""
    if name in SUBSET_FOLDER_OVERRIDE:
        return DATA_DIR / SUBSET_FOLDER_OVERRIDE[name]
    category, year, _ = SUBSET_META[name]
    nested = PATCHES_DIR / category / str(year)
    return nested if nested.exists() else DATA_DIR / name


TRAINING_SUBSETS = {name: subset_path(name) for name in SUBSET_META}

# Multi-temporal study sites for the 2022-2025 evolution analysis.
TEMPORAL_DIR = DATA_DIR / "temporal_2022_2025"

# Checkpoints produced during the project (kept for traceability).
CHECKPOINTS = {
    "phase1": MODELS_DIR / "attention_unet_amazon.pth",        # encoder frozen
    "phase2": MODELS_DIR / "modelo_definitivo_fase2.pth",      # end-to-end fine-tuned
    "phase2_1": MODELS_DIR / "modelo_definitivo_fase2_1.pth",  # earlier phase-2 run
    "retrain": MODELS_DIR / "mejor_modelo_amazon.pth",         # single-phase retrain
}

# ---------------------------------------------------------------------------
# Google Earth Engine assets
# ---------------------------------------------------------------------------
GEE_PROJECT = "tfg-adrian-uab"
HLS_S30 = "NASA/HLS/HLSS30/v002"   # Harmonized Sentinel-2 (30 m)
HLS_L30 = "NASA/HLS/HLSL30/v002"   # Harmonized Landsat 8/9 (30 m)
HANSEN_ASSET = "UMD/hansen/global_forest_change_2025_v1_13"  # lossyear through 2024

# Band selections mapped to a common naming so both sensors can be fused.
S30_BANDS = ["B4", "B3", "B2", "B8A"]  # Red, Green, Blue, NIR (Sentinel-2)
L30_BANDS = ["B4", "B3", "B2", "B5"]   # Red, Green, Blue, NIR (Landsat 8/9)
COMMON_BANDS = ["Red", "Green", "Blue", "NIR"]

# ---------------------------------------------------------------------------
# Area of Interest: southern Amazon "arc of deforestation".
#
# The original corpus (1,300 patches) used a narrow Rondonia window
# (-65/-55 lon, -8/-2 lat). That window saturated when enforcing the 8 km
# no-overlap rule on year-specific high-loss patches, so for the multi-year
# enlargement the AOI was widened to span the active deforestation arc
# (Acre, Rondonia, Amazonas, Mato Grosso, Para). This also directly addresses
# the narrow-geography generalization limitation noted by Eliason et al.
# (2023). The original window is a strict subset, so earlier patches remain
# valid and in-distribution.
ORIGINAL_AOI_LON = (-65.0, -55.0)
ORIGINAL_AOI_LAT = (-8.0, -2.0)
AOI_LON = (-72.0, -50.0)
AOI_LAT = (-12.0, -2.0)
PATCH_BUFFER_M = 3840   # point.buffer(3840).bounds() -> ~256x256 px at 30 m
EXPORT_SCALE_M = 30
PATCH_SIZE = 256
PIXEL_AREA_HA = 0.09    # one 30 m x 30 m pixel = 900 m^2 = 0.09 ha

# ---------------------------------------------------------------------------
# Radiometric normalization (must NEVER change while using existing checkpoints)
#
# The exported GeoTIFFs store surface reflectance at a 1e-4 scale, so loading is:
#   reflectance = pixel * REFLECTANCE_SCALE
#   model input = clip(reflectance / REFLECTANCE_CEILING, 0, 1)
# 0.25 acts as a fixed ceiling: vegetation/soil reflectance in RGB+NIR rarely
# exceeds it, which spreads the useful dynamic range over [0, 1].
# ---------------------------------------------------------------------------
REFLECTANCE_SCALE = 10000.0
REFLECTANCE_CEILING = 0.25

# ---------------------------------------------------------------------------
# Bi-temporal change detection (optical-only: HLS year Y-1 + year Y)
# ---------------------------------------------------------------------------
# Per-patch subfolders added alongside images/ and masks/:
PREV_IMAGES_DIRNAME = "images_prev"   # year Y-1 annual HLS composite (4 bands)
LOSSYEAR_DIRNAME = "lossyear"         # full Hansen lossyear band (0..24) for the patch
# Pixels whose Hansen loss is attributed to one of the PRIOR_LOSS_IGNORE_YEARS
# years before Y are excluded from the loss and metrics: they are old clearings
# (bare in both composites, label 0 for year Y) and also absorb Hansen's
# +/-1-year timing noise at the boundary.
PRIOR_LOSS_IGNORE_YEARS = 3           # ignore lossyear in [Y-3, Y-1]

# ---------------------------------------------------------------------------
# Experiment reproducibility
# ---------------------------------------------------------------------------
SEED = 42
TRAIN_VAL_TEST = (0.8, 0.1, 0.1)


def refresh_subsets() -> None:
    """Re-resolve TRAINING_SUBSETS after folders have been (re)organized."""
    global TRAINING_SUBSETS
    TRAINING_SUBSETS = {name: subset_path(name) for name in SUBSET_META}


def ensure_dirs() -> None:
    """Create output directories if missing (safe to call repeatedly)."""
    for d in (DATA_DIR, MODELS_DIR, FIGURES_DIR, TABLES_DIR, TEMPORAL_DIR):
        d.mkdir(parents=True, exist_ok=True)
