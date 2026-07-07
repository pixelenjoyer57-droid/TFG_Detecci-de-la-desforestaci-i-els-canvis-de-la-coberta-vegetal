# legacy/ (original prototype)

These are the original scripts from the Progress Report II era, before the
project was reorganised into the clean `src/` package and the numbered
`scripts/`. They are kept only for traceability, so the descriptions in Progress
Reports I and II can be matched to the code that produced them:

- `main.py`, `generator_dataset.py` : the original Earth Engine data extraction.
- `model.py` : the first Attention Res-UNet and the CombinedLoss.
- `dataset.py` : the first stratified dataloaders.
- `train.py`, `train_fase2.py` : the first two-phase training scripts.
- `eda.py`, `visualize.py`, `demo_*.py`, `draw.py`, `diagnostico.py` : EDA,
  visualisation and diagnostics.
- `test_cuda_detection.py` : a small GPU check.

These files are NOT maintained and are superseded by `src/` and `scripts/`. Do
not run them for current results; use the documented pipeline in the main README.
