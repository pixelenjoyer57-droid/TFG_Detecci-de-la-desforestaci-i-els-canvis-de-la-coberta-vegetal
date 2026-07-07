# How to reproduce the findings

This file is for the evaluation committee. It explains, step by step, how to
check that the numbers in the final report are real and reproducible. There are
three levels, from "no data needed" to "exact headline numbers".

The reported headline (honest, leakage-free spatial test set, 297 patches):

| Model | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Single-image (4-channel) | 0.272 | 0.428 | 0.539 | 0.354 |
| Bi-temporal (8-channel, Y-1 + Y) | 0.376 | 0.547 | 0.710 | 0.445 |

---

## What you need, and where it comes from

The code in this repository is complete, but two things are too large to ship
inside it and are provided separately with the dossier:

- **Trained weights** (`models/*.pth`, about 94 MB each). Copy them into `models/`.
- **The dataset** (`data/patches/...`, about 4.7 GB). Either copy the provided
  data into `data/`, or use the small **reproduction kit** described below, or
  regenerate it from scratch with a free Google Earth Engine account
  (`scripts/01_download_dataset.py` and `scripts/12_download_bitemporal.py`; this
  takes a few hours and is documented in the main `README.md`).

Install the dependencies first:

```bash
pip install -r requirements.txt
```

GPU is auto-detected; everything also runs on CPU, only slower.

---

## Level A. The code is correct (no data, ~10 seconds)

```bash
python -m pytest tests/ -q
```

The unit tests check the building blocks (normalization, the metric formulas, the
loss functions, the attention gate, the model's forward pass, the spatial-split
geometry) in isolation. They need no data and should all pass. The integration
tests skip automatically when the data and weights are absent, so the suite passes
on a bare clone too.

## Level B. The headline numbers reproduce (data + weights, a few minutes)

```bash
python scripts/00_reproduce.py
```

This loads the two trained models, runs them on the honest spatial test set,
chooses the bi-temporal threshold on the validation set, and prints a table
comparing the freshly-computed metrics against the ones reported above. It needs
no Earth Engine account. Expected output:

```
model                         metric     repro   reported   match
-----------------------------------------------------------------
Single-image (4ch), t=0.5     IOU        0.272      0.272      OK
                              F1         0.427      0.428      OK
                              PRECISION  0.539      0.539      OK
                              RECALL     0.354      0.354      OK
Bi-temporal (8ch), val-tuned  IOU        0.376      0.376      OK
                              F1         0.547      0.547      OK
                              PRECISION  0.710      0.710      OK
                              RECALL     0.444      0.445      OK
RESULT: ALL METRICS MATCH - the reported findings are reproduced.
```

The same result is also locked in by the test suite's slow test:

```bash
python -m pytest tests/ -m slow -s     # re-scores the model, asserts F1 ~ 0.55
```

## Level C. The other results

Each result in the report has a command. These reproduce from the same local data
and weights, except the second-reference check, which reads cached MapBiomas masks
(provided) or, if absent, needs an Earth Engine account.

| Result in the report | Command |
|---|---|
| Spatial-leakage inflation (+0.21 F1) | `python scripts/07_leakage_effect.py` |
| Second reference, model vs Hansen vs MapBiomas | `python scripts/13_second_reference.py --checkpoint models/bitemporal_phase2_best.pth --n 297` |
| 2022-2025 deforestation evolution | `python scripts/05_temporal_evolution.py analyze --bitemporal` |
| All figures used in the report | `python scripts/02_eda.py`, `scripts/15_visualize_imagery.py`, `scripts/16_evolution_stepwise.py` |

---

## The reproduction kit (exact headline numbers, offline, no 4.7 GB)

If you do not want to handle the full 4.7 GB corpus or set up Earth Engine, the
dossier includes a self-contained **reproduction kit** (about 560 MB): the two
trained checkpoints plus only the 297 patches of the test set. From inside it:

```bash
python reproduce.py
```

It evaluates both models on exactly the test set used in the report and prints the
same comparison table as Level B, reproducing the exact headline F1 of 0.55. This
is the quickest way to confirm the central result with no setup.

---

## Notes on honesty and reproducibility

- Every number in the report comes from this code; nothing is hand-edited.
- The split used for all reported numbers is **geographically blocked** (whole
  0.5-degree cells assigned to one split), so the test set shares no ground with
  training. The leakage that this removes is itself measured (Level C).
- The radiometric normalization is fixed in `src/config.py`, so the provided
  checkpoints load and evaluate identically to how they were trained.
