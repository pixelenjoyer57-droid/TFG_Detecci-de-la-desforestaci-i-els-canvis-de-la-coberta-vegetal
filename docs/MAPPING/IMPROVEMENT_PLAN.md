# Improvement Plan: Dataset, Metrics and Report Argumentation

*Based on a full reading of the literature in `LECTURA/` and an audit of the
existing corpus. Every claim below is backed either by a paper or by a
measurement made on this project's own data (scripts 06/07).*

---

## 1. What the literature actually does (and why our numbers looked "low")

| Paper | Task | Labels | Data & split | Headline metric |
|---|---|---|---|---|
| Eliason et al. 2023 | **Forest vs non-forest** | Bragagnolo masks | 619×512² → 256² tiles; split fixed by curators | F1 ≈ 0.97 |
| John & Zhang 2022 | **Forest vs non-forest** | Bragagnolo + Atlantic Forest | Sentinel-2, 4-band | F1 ≈ 0.98 |
| Soundararajan et al. 2025 | **Forest vs non-forest** (+fire) | Bragagnolo masks | 512², Albumentations, GroupNorm | IoU 0.91 |
| Sartor et al. 2024 | Forest vs non-forest | ESA/BNETD FNF map | **ROI mosaiced into 4,000 non-overlapping tiles**, 70/15/15 | F1 ≈ 0.90 |
| Lee et al. 2020 | Land-cover classes after deforestation | Manual annotation | Kompsat-3 high-res, 256² patches | MIoU ≈ 0.6–0.8 |
| **This TFG** | **Loss in a specific year** | Hansen `lossyear` | 1,300×256² HLS patches, ~2% positive px | F1 0.51 (micro) |

**Argument for the report (use this):** the F1 ≈ 0.95+ numbers cited in the
state of the art correspond to *static forest-cover segmentation*, a nearly
balanced problem where the target class covers 25–75% of pixels. Our task is
*annual change detection*: the positive class is ~2% of pixels, visually
similar to old scars, roads and rivers, and the Hansen reference itself has
year-attribution noise. These tasks are not metrically comparable; the honest
comparison set for annual-loss detection reports F1 in the 0.4–0.7 range
(e.g., the review by Jelas et al. lists annual-change studies with recall
0.55 / precision 0.78 class-wise). Framing our results against forest-cover
benchmarks would be comparing different problems.

## 2. What the audit found in OUR dataset (measured, not speculated)

Patches were sampled at uniform-random coordinates in the AOI, with no record
of coordinates and no minimum separation. Recovering each patch's footprint
from its GeoTIFF geotransform (`scripts/06_spatial_audit.py`) shows:

- **1,336 pairs of patches overlap spatially** (out of 1,300 patches).
  994 of those pairs are inside `high_deforestation` alone: the ≥3,000-px
  acceptance rule concentrated sampling in a few deforestation hotspots, so
  the sampler kept revisiting the same ground.
- Under the original random 80/10/10 split, **406 overlapping pairs cross the
  train/eval boundary**; **129 of the 260 val/test patches (~50%) share
  ground with a training patch**; 100 pairs overlap by more than half their
  area (near-duplicates).
- Effect on metrics (`scripts/07_leakage_effect.py`, best checkpoint):

  | Test subset | IoU | F1 | Precision | Recall |
  |---|---|---|---|---|
  | Contaminated half (65 patches) | 0.360 | **0.529** | 0.606 | 0.470 |
  | Clean half (65 patches) | 0.191 | **0.320** | 0.362 | 0.287 |

  A **+0.21 F1 gap**: the model partially *recognizes places* it saw in
  training. The previously reported test metrics are optimistic; honest
  generalization on unseen ground is currently F1 ≈ 0.32.

**Argument for the report:** this is a strength, not an embarrassment. The
thesis (a) detects a methodological flaw that is widespread in remote-sensing
ML (spatial autocorrelation leakage), (b) quantifies it on its own data with
a controlled experiment, and (c) fixes it with a spatially blocked split —
the same family of practice as Sartor et al.'s non-overlapping tiling.
Reviewers reward measured honesty far more than inflated numbers.

## 3. Fixes already implemented in this repo

1. **Patch registry** (`data/patch_registry.csv`): footprint and center of
   all 1,300 existing patches, recovered from GeoTIFF metadata.
2. **Separation-enforced downloads** (`scripts/01_download_dataset.py`):
   new candidates are rejected if their center is within `--min-separation-km`
   (default 8 km > patch width) of ANY registered patch — across all subsets
   and sessions. Every accepted patch logs `file, lon, lat, year, loss_px`.
3. **Spatially disjoint split** (`create_spatial_dataloaders` in
   `src/data/dataset.py`): patches grouped into 0.5° geographic cells; whole
   cells assigned to train/val/test; remaining border overlaps dropped from
   eval (guard). Result on current data: 1,027 train / 120 val / 133 test
   with zero train↔eval overlap. `03_train.py` now defaults to it.
4. **Honest metric aggregation**: micro (global pixel) metrics alongside the
   legacy batch-mean (kept for comparability with Progress Report II).
5. **Threshold sweep** (`04_evaluate.py --sweep`): operating point chosen on
   validation, applied to test. Currently: t=0.4 → recall 0.458→0.481 at
   equal F1; t=0.1 reaches recall 0.64 for monitoring-oriented use.
6. **Photometric augmentation** (brightness/contrast jitter in the dataset),
   as used by Eliason et al. and Soundararajan et al.

## 4. Instructions: enlarging the dataset WITHOUT mixing coordinates

Deep models in the reviewed literature train on far more data (Bragagnolo:
~2,500 tiles of 256²; Gallwey: 480k chips; de Andrade: 1.7M samples). Target
**≈3,000–4,000 patches** — a 2.5–3× increase — spread over multiple years.

**Step 0 — register what exists (already done, rerun after any change):**
```bash
python scripts/06_spatial_audit.py
```

**Step 1 — download new subsets (each run rejects anything within 8 km of
every existing patch, so nothing can overlap, even across years):**
```bash
python scripts/01_download_dataset.py --out data/high_2022     --samples 400 --year 2022 --min-loss-px 1500
python scripts/01_download_dataset.py --out data/high_2023     --samples 400 --year 2023 --min-loss-px 1500
python scripts/01_download_dataset.py --out data/moderate_2024 --samples 400 --year 2024 --min-loss-px 300
python scripts/01_download_dataset.py --out data/random_2022   --samples 300 --year 2022 --min-loss-px 0
python scripts/01_download_dataset.py --out data/random_2023   --samples 300 --year 2023 --min-loss-px 0
```
Notes:
- ~15–40 s per accepted patch plus search overhead; budget 1–2 overnight
  runs. Runs are resumable: just lower `--samples` and use a new `--out`,
  or re-run — the registry prevents duplicates.
- The `--min-loss-px 1500` threshold (vs the original 3,000) accepts more
  moderate-loss patches: the model currently misses exactly those.
- Multi-year sampling (2022/2023/2024) removes the year bias of the current
  corpus (which is only 2023+2024 labels) and triples the usable Hansen
  signal. **Important:** masks must always be `lossyear == year` of the
  composite — the script does this automatically via `--year`.
- **AOI widened (done):** the enlargement uses a wider window covering the
  southern Amazon "arc of deforestation" (`AOI_LON = (-72, -50)`,
  `AOI_LAT = (-12, -2)` in `src/config.py`; the original Rondonia window
  `(-65,-55)/(-8,-2)` is kept as `ORIGINAL_AOI_*` and is a strict subset).
  The narrow window saturated under the 8 km no-overlap rule for
  year-specific high-loss patches; widening unsticks it and adds the
  geographic diversity Eliason et al. cite as their main limitation. Earlier
  patches stay in-distribution since the old AOI is contained in the new one.

**Step 2 — declare the new subsets** in `src/config.py`:
```python
TRAINING_SUBSETS = {
    ...existing three...,
    "high_2022": DATA_DIR / "high_2022",
    "high_2023": DATA_DIR / "high_2023",
    "moderate_2024": DATA_DIR / "moderate_2024",
    "random_2022": DATA_DIR / "random_2022",
    "random_2023": DATA_DIR / "random_2023",
}
```

**Step 3 — verify zero leakage:**
```bash
python scripts/06_spatial_audit.py   # expect: 0 new overlapping pairs involving new subsets
```

**Step 4 — retrain with the spatial split (the default):**
```bash
python scripts/03_train.py --phase 1 --epochs 100
python scripts/03_train.py --phase 2 --epochs 60 --init models/phase1_best.pth
python scripts/04_evaluate.py --checkpoint models/phase2_best.pth --split spatial --sweep
```

**Step 5 — report both numbers**: the legacy random-split metric (for
continuity with Progress Report II) and the spatial-split metric (the honest
one), with the leakage experiment explaining the difference.

## 5. Expected outcomes and how to argue them

- The spatial-split F1 of a model retrained on ~3,000+ patches should land
  **between the current clean-F1 (0.32) and the inflated F1 (0.51)** — and
  plausibly above it, since 2.5× data and multi-year labels attack both
  overfitting and label sparsity. Whatever the number, it is *defensible*:
  the evaluation ground is guaranteed unseen.
- Recall is the metric to watch (currently the bottleneck at ~0.29 clean).
  Three levers, in order of expected impact:
  1. more moderate-loss training patches (the model has mostly seen extremes),
  2. threshold tuned on validation (`--sweep`),
  3. label hygiene (below).
- **Label hygiene (recommended future work, easy to justify):** a pixel
  deforested in year Y−1 still looks bare in the year-Y composite but is
  labeled 0, punishing the model for detecting real (old) clearings. The
  clean fix is an *ignore mask*: exclude pixels with `lossyear` in
  [Y−3, Y−1] from the loss. This is one extra band in the mask export and a
  multiplicative mask in `CombinedLoss`. Expect a precision jump.
- **Architecture is NOT the priority.** The literature (Eliason: simple
  U-Net beat DeepLabV3+; Jelas review: data volume is the primary hurdle)
  supports investing in data before models. If an architecture experiment is
  wanted later, TransU-Net++ (official code available, MIT license) is the
  natural candidate to compare against the Attention Res-UNet.

## 6. Ready-made argumentation map for the final report

| Report section | Claim | Evidence to cite |
|---|---|---|
| Methodology → Dataset | Random coordinate sampling caused spatial overlap; stratified hotspot sampling amplified it | `outputs/tables/spatial_leakage_audit.csv` (1,336 pairs; 994 in high subset) |
| Methodology → Splits | Spatially blocked splits are required for honest evaluation | Leakage experiment (+0.21 F1 gap); Sartor et al. tiling practice |
| Results | Report micro metrics; legacy batch-mean kept for continuity | `outputs/tables/checkpoint_comparison.csv` |
| Results → Comparison with SOTA | Forest/non-forest F1≈0.95+ is a different, easier task than annual-loss detection | Eliason/John&Zhang/Soundararajan all use Bragagnolo forest-cover masks |
| Discussion | Two-phase transfer learning validated by ablation | single-phase retrain F1 0.37 vs two-phase 0.51 (same data/split) |
| Discussion → Temporal analysis | Model enables monitoring beyond label availability (2025 has no Hansen reference) | `scripts/05_temporal_evolution.py` outputs |
| Future work | SAR fusion for cloud-independence | Hansen et al. 2020 (S1 separability ~87–93% accuracy) |
