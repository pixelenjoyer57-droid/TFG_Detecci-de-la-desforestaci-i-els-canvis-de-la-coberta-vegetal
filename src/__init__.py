"""TFG - Deforestation detection in the Amazon basin with deep learning.

Detecció de la desforestació i els canvis de la coberta vegetal
mitjançant l'anàlisi d'imatges de satèl·lit.

================================================================================
WHAT IS IMPLEMENTED WHERE  (concept -> file:object)
================================================================================
This map links each concept from the report to the exact place it lives in the
code, so the project can be read concept-first. The numbered scripts/ on top of
this package each run one pipeline stage.

DATA AND LABELS
  Satellite acquisition (Google Earth Engine)......... src/data/gee.py
    - cloud masking with the Fmask band............... gee._process_s30 / _process_l30
    - annual median compositing (cloud-free year)..... gee.annual_hls_composite
    - Harmonized Landsat Sentinel-2 (HLS) fusion...... gee.annual_hls_composite (S30 + L30)
    - Hansen loss-year labels......................... gee.hansen_lossyear / loss_mask_for_year
  Fast, overlap-safe patch download................... src/data/downloader.py
    - loss-seeded candidates + batched screening...... downloader (server-side reduceRegions)
    - patch registry + min-separation rejection....... downloader.append_registry
    - per-axis (Chebyshev) non-overlap test........... downloader._axis_km
  Per-patch metadata manifest......................... src/data/catalog.py
  Reflectance normalization (checkpoint-critical)..... src/data/dataset.py:normalize_reflectance

DATASET AND THE HONEST SPLIT
  Patch dataset (single image and bi-temporal)........ src/data/dataset.py:AmazonDeforestationDataset
    - crop / zero-pad to 256x256...................... dataset.crop_or_pad
    - 8-channel early fusion (year Y-1 under year Y).. dataset (bitemporal mode)
    - prior-year ignore / valid mask.................. dataset (valid mask construction)
    - data augmentation (flips, rot90, photometric).. dataset._augment
  Spatially-blocked split (no spatial leakage)........ src/data/dataset.py:create_spatial_dataloaders
  Random/stratified split (legacy baselines).......... src/data/dataset.py:create_stratified_dataloaders

MODEL
  Attention Res-UNet (ResNet34 encoder + AG decoder).. src/model/attention_resunet.py:AmazonTransferUNet
    - attention gate (suppresses forest background)... attention_resunet.py:AttentionGate
    - multispectral injection (4/8-ch conv1 init)..... AmazonTransferUNet (conv1 rebuild)
    - two-phase transfer learning (freeze/unfreeze)... attention_resunet.py:freeze_encoder / unfreeze_all
    - checkpoint load + auto 4-vs-8 channel detect.... attention_resunet.py:load_checkpoint
  Class-imbalance losses (Focal + Dice)............... src/model/losses.py:CombinedLoss

TRAINING AND EVALUATION
  Two-phase training loop, Adam, checkpoint-on-val.... src/engine/trainer.py:train_model
  Metrics IoU/F1/precision/recall (micro + per-batch). src/engine/metrics.py:evaluate_model
    - masked metrics that honour the valid mask....... metrics._metrics_from_counts

CONFIG AND FIGURES
  Single source of truth (paths, AOI, constants)...... src/config.py
  Report and EDA figures.............................. src/viz.py

PIPELINE SCRIPTS (one stage each, run from the repo root)
  01 download . 02 EDA . 03 train(--bitemporal) . 04 evaluate(--sweep) .
  05 temporal evolution . 06 spatial audit . 07 leakage effect . 08 expand .
  09 organize . 10 dedup . 11 full single-image run . 12 download Y-1 .
  13 second reference (MapBiomas) . 14 full bi-temporal run .
  15 imagery figures (NIR/NDVI/gallery) . 16 step-by-step evolution .
================================================================================
"""
