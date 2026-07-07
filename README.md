# Deforestation and vegetation-cover change detection from satellite imagery

**TFG — Detecció de la desforestació i els canvis de la coberta vegetal mitjançant l'anàlisi d'imatges de satèl·lit**
**Student:** Adrian Stoiciu · **Tutor:** Mehmet Oguz Mulayim · Grau d'Enginyeria Informàtica, Universitat Autònoma de Barcelona · Curs 2025/2026

![Tests](https://img.shields.io/badge/tests-16%20passing-2E7D46) ![Python](https://img.shields.io/badge/python-3.12-1F6B3A) ![License](https://img.shields.io/badge/code-MIT-1F4E79)

A deep-learning pipeline that detects **yearly deforestation in the Amazon** from free optical satellite imagery. The core model is a **bi-temporal Attention Res-UNet**: it sees two consecutive years at once and predicts, per pixel, where new forest loss occurred.

📄 **The full thesis is in [`docs/TFG_Final_Report.pdf`](docs/TFG_Final_Report.pdf).**

![Best and worst predictions](docs/assets/predictions.png)
<sup>Bi-temporal model on unseen test patches: best (top) and worst (bottom) cases. Columns: year Y-1, year Y, Hansen reference, model prediction.</sup>

> **For the tribunal:** the fastest way to check the code is correct takes ~15 seconds and needs no data — see [Quick start, Level A](#level-a--code-is-correct-no-data-needed-15-s). To reproduce the exact numbers in the report, see [Level B](#level-b--reproduce-the-reported-numbers-data--weights).

---

## Headline result

All metrics are on an **honest, leakage-free, geographically disjoint test set of 297 patches** (micro-averaged).

| Model | IoU | **F1** | Precision | Recall |
|---|---|---|---|---|
| Single-image (4 channels) | 0.272 | 0.428 | 0.539 | 0.354 |
| **Bi-temporal (8 channels)** | **0.376** | **0.547** | **0.710** | **0.445** |

![Single-image vs bi-temporal](docs/assets/results_comparison.png)

Framing the task as **change detection** rather than single-image segmentation is the central contribution: it raises F1 from 0.43 to 0.55, with a large precision gain (0.54 → 0.71). An independent cross-check against MapBiomas shows most of the remaining disagreement is **label noise, not model error**.

---

## Quick start

```bash
pip install -r requirements.txt
```

### Level A — code is correct (no data needed, ~15 s)
```bash
pytest tests/ -q
```
Expected: **11 passed, 5 skipped**. The 16 tests cover the utilities, metric formulas, losses, the model and the data pipeline. The 5 that need trained weights or data skip cleanly when those are absent, so this runs anywhere.

### Level B — reproduce the reported numbers (data + weights)
Place the dataset under `data/` and the two checkpoints under `models/` (see [Data and weights](#data-and-weights)), then:
```bash
python scripts/00_reproduce.py
```
This re-scores both models on the honest test set and prints a table comparing the **reproduced** metrics to the **reported** ones, ending in `ALL METRICS MATCH`. With data present, `pytest tests/ -q` now reports **16 passed**.

### Level C — exact, offline reproduction (self-contained kit)
A separate ~543 MB kit (`TFG_reproduction_kit/`, on the external media) contains only the 297 test patches and the two checkpoints, and reproduces the exact headline numbers offline with `python reproduce.py` — no full dataset and no Earth Engine account required.

Full details of all three levels are in **[REPRODUCE.md](REPRODUCE.md)**.

---

## The model

![Architecture](docs/assets/architecture.png)

An **Attention Res-UNet**: a ResNet34 encoder pre-trained on ImageNet, an attention-gated U-Net decoder, and an **eight-channel input** stacking year Y-1 under year Y (early fusion). The attention gates suppress the dominant intact-forest background (96% of pixels); the *multispectral injection* rebuilds the first convolution for 8 channels, initialised from ImageNet.

---

## Repository structure

```
src/                     Library code (thoroughly commented)
  config.py              Single source of truth: paths, GEE assets, constants
  data/                  gee.py, downloader.py, catalog.py, dataset.py
  model/                 attention_resunet.py, losses.py
  engine/                trainer.py, metrics.py
  viz.py                 Figure helpers
scripts/                 20 numbered pipeline stages, one concern each (see below)
tests/                   pytest suite (16 tests)
docs/                    Design notes, provenance, the thesis PDF, README assets
legacy/                  Original prototype, kept for traceability with Progress Report II
LICENSE                  MIT (code)
CITATION.cff             How to cite this repository
requirements.txt
REPRODUCE.md             The three-level reproduction guide
```

> **Where is each concept implemented?** The top of [`src/__init__.py`](src/__init__.py) has a **concept-to-file map** (cloud masking, HLS fusion, the attention gate, the multispectral injection, the spatial split, the bi-temporal fusion, the losses, the metrics, and which numbered script runs each stage). Start there to read the project concept-first.

---

## The pipeline (numbered scripts)

Each script is one stage and prints what it does. Stages that call Google Earth Engine are marked (GEE).

| Script | Stage |
|---|---|
| `00_reproduce.py` | **Re-score both models vs the reported numbers** (Level B) |
| `01_download_dataset.py` (GEE) | Download HLS composites + Hansen labels |
| `02_eda.py` | Exploratory analysis (imbalance, NDVI separability, spectral signatures) |
| `03_train.py` | Two-phase training (single-image baseline) |
| `04_evaluate.py` | Evaluate a checkpoint on the test set |
| `05_temporal_evolution.py` | 2022–2025 evolution (single-image) |
| `06_spatial_audit.py` | Recover patch footprints, measure overlap |
| `07_leakage_effect.py` | Quantify the spatial-leakage inflation (+0.21 F1) |
| `08`–`10` | Enlarge, organize and de-duplicate the corpus |
| `11_run_full_training.py` | Full two-phase training on the 3,100-patch corpus |
| `12_download_bitemporal.py` (GEE) | Fetch the year Y-1 composite + Hansen loss-year band |
| `13_second_reference.py` (GEE) | Model vs Hansen vs **MapBiomas** three-way agreement |
| `14_run_bitemporal_training.py` | Train the 8-channel bi-temporal model |
| `15_visualize_imagery.py` | Dataset gallery, NIR/NDVI story, before/after change |
| `16_evolution_stepwise.py` | Step-by-step evolution figures |
| `17_prediction_gallery.py` | Best/worst predictions + per-patch F1 distribution |
| `18_report_figures.py` | Clean report figures (comparison, leakage, architecture) |
| `19_five_year_forecast.py` (GEE) | Transparent 2021–2025 per-site prediction + forecast |

---

## Data and weights

The dataset (~4.7 GB), the trained weights (`models/*.pth`, ~94 MB each) and the reproduction kit (~543 MB) are **not committed** (too large; see `.gitignore`). They are provided on the external media that accompanies the dossier, or can be regenerated:

- **Weights** → copy `bitemporal_phase2_best.pth` and the single-image checkpoint into `models/`.
- **Dataset** → copy the patch corpus into `data/`, or regenerate it from scratch with a free Google Earth Engine account:
  ```bash
  python scripts/01_download_dataset.py      # HLS composites + Hansen labels
  python scripts/12_download_bitemporal.py   # the year Y-1 inputs
  ```
  This takes a few hours; the whole pipeline is documented above and in `REPRODUCE.md`.

---

## Two honest notes (reflected throughout the code)

- **Spatial data leakage.** Early results were inflated because randomly-sampled patches overlapped and a random split put near-duplicates on both sides. The audit (`06`, `07`) measures a **+0.21 F1** inflation; the fix is a geographically blocked split (0.5° cells). Every number reported here uses that honest split.
- **Hansen is not ground truth.** The Hansen Global Forest Change labels are themselves the output of a model (~87% validation accuracy) with known tropical biases. That is exactly why `13_second_reference.py` cross-checks against an independent reference (MapBiomas) instead of trusting a single reference.

---

## Acknowledgements

- **Tutor.** I thank my tutor, **Mehmet Oguz Mulayim** (Grau d'Enginyeria Informàtica, Universitat Autònoma de Barcelona), for his guidance and for the feedback that led me to look again at the foundations of the work.
- **Data and tools.** This project is built entirely on open data and open-source software: NASA's **Harmonized Landsat Sentinel-2 (HLS)** product, the **Hansen Global Forest Change** dataset, **MapBiomas** Collection 10, **Google Earth Engine**, and **PyTorch**, **rasterio**, **scikit-learn** and **Matplotlib**.
- **Methods drawn from other fields.** The design combines proven techniques from several disciplines: **attention gates** from medical image segmentation (Attention U-Net, Oktay et al., 2018), **Dice loss** from medical imaging (V-Net, Milletari et al., 2016), **Focal loss** from object detection (RetinaNet, Lin et al., 2017), and **spatially-blocked cross-validation** from spatial ecology / geostatistics. Full references are in the thesis.
- **Use of generative AI.** Generative AI tools (Claude) were used as a support tool, in a directed and supervised way, and are declared here in full, consistent with the thesis and UAB policy: to help organise the literature, assist with implementing the acquisition, training, evaluation and analysis scripts to my specifications, help run and document the spatial-leakage audit, and improve the writing and formatting. The definition of the problem, the experimental design, the key decisions (the change-detection re-formulation, the leakage fix and the independent cross-check) and the interpretation of the results are my own. I have reviewed and validated every output and take full responsibility for the content.

---

## License and citation

- **Code:** [MIT](LICENSE).
- **Thesis (memoria):** deposited in the UAB/CSUC digital repositories under **CC BY-SA**; a copy is in [`docs/TFG_Final_Report.pdf`](docs/TFG_Final_Report.pdf).
- **Datasets** (NASA HLS, Hansen GFC, MapBiomas) keep their own licenses and are not redistributed here.
- To cite this repository, see [`CITATION.cff`](CITATION.cff).

The full write-up (context, state of the art, methodology, results, appendices) is the thesis PDF above. This repository is the complete, reproducible code behind it: the acquisition, training, evaluation and analysis pipeline, the commented `src/` library, the design docs in `docs/`, and the original prototype in `legacy/`.
