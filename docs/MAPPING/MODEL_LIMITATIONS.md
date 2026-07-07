# Model Limitations & Fundamental Problems

A critical analysis of what is actually wrong with the current model, grounded
in the project's own measurements, the literature in `LECTURA/`, and the
current (2024–2025) state of the art. The conclusion up front: **the main
limitations are not in the model, they are in the problem formulation and the
reference labels.** This is a strength for the thesis discussion — most of the
ceiling is explainable and the fixes are concrete.

---

## 0. The central problem (read this first)

The model takes **one annual composite** of year *Y* and is trained to predict
the Hansen mask `lossyear == Y`. But "forest loss in year *Y*" is intrinsically
a **temporal change** (forest in *Y−1* → non-forest in *Y*). From a single
image you cannot tell a 2023 clearing apart from a 2020 clearing — both are
bare ground in the 2023 composite. So the network is structurally forced to
approximate *"is this pixel non-forest now?"* while being graded on *"was this
pixel cleared specifically in year Y?"*. Those two questions only partially
overlap, and that gap is the dominant source of error.

This is a **task–architecture mismatch**, and notably it diverges from the
project's own Initial Report, which proposed a *"before-and-after"
multi-temporal approach*. The implementation became single-image segmentation
against a change label.

---

## 1. Fundamental issues (formulation & labels)

### 1.1 Single-image input for a change-detection task
- **Why it caps performance:** a single composite contains forest/non-forest
  *state*, not *when* a transition happened. Year-specific signal is largely
  absent from the input, so no amount of model capacity can recover it.
- **Evidence in our own run:** phase-2 fine-tuning drove training loss down but
  barely moved validation loss — the model had already extracted the available
  single-image signal (canopy texture, NIR contrast) and there was little
  year-specific information left to learn. The plateau is a symptom of the
  formulation, not of under-training.
- **What the field does:** essentially all serious deforestation work is
  **bi-temporal / multi-temporal**: Sartor et al. 2024 (before/after years),
  Soundararajan et al. 2025 ("multi-temporal detection"), and the broad
  2024–2025 line of Siamese / transformer change-detection networks. A recent
  Amazon study using **PRODES with a bi-temporal change-detection framing
  reaches F1 ≈ 0.80** (arXiv:2512.08075) — far above our 0.43, largely because
  the task is posed correctly and the reference is better.

### 1.2 The reference (Hansen) is noisy — it caps the *measurable* F1
Hansen Global Forest Change is itself a model, not ground truth, and its
published validation shows:
- **Year attribution is correct only 75.2 % of the time** (96.7 % within ±1
  year).
- Loss map: **~13 % false-positive and ~12 % false-negative** rate globally;
  worse for degradation/selective logging than for clear-cuts.

Implications for us:
- We **train on** these errors (the model learns Hansen's mistakes) and
  **test against** them (disagreements are scored as our errors).
- Because ~1 in 4 "year *Y*" labels is mis-timed, **even a perfect year-*Y*
  detector would disagree with Hansen on a large fraction of positives** purely
  from reference timing noise. A meaningful part of our "missing" 0.57 of F1 is
  reference noise, not model failure.
- **Corroborating evidence:** in the 2022–2025 temporal analysis, the model hit
  precision ≈ 0.96 on a site where it disagreed with Hansen on *timing* — i.e.
  the model was often right where the reference was "wrong."

### 1.3 Optical-only → cloud- and gap-limited
- The Amazon is cloud-covered most of the year. Annual HLS median compositing
  mitigates but does not eliminate residual cloud/haze and orbital gaps, and it
  destroys all sub-annual timing.
- **SAR (Sentinel-1) is the standard remedy** — it penetrates cloud and is
  highly complementary to optical. The literature is unanimous: Sartor et al.
  fuse S1+S2; Hansen et al. 2020 (our ref [13]) show S1 forest/non-forest
  separability; 2023–2025 fusion studies report that optical+SAR "improves all
  accuracy measures," with multi-sensor (Landsat+S2+S1) reaching ~91.6 %
  producer's accuracy. We use optical only.

---

## 2. Secondary issues (real, but downstream of §1)

- **Low recall (0.35).** The model is conservative — it misses diffuse,
  selective, small, or "old-looking" new clearings. Mostly a consequence of
  §1.1 (can't see year-specific change) and §1.2 (noisy positives), plus the
  ~98/2 class imbalance. It is the metric most likely to improve with the §3
  fixes.
- **Both precision and recall are bounded by label noise** (§1.2): some
  "false positives" are real clearings Hansen mis-dated or missed.
- **Single biome, single reference, no human-checked test set.** All metrics
  are vs one noisy source over one region (the Amazon arc). There is no
  cross-validation against PRODES/DETER/MapBiomas Alerta or expert labels, so
  the true error is unknown — only the *disagreement with Hansen* is measured.
- **Validation is optimistic vs test** (val F1 ≈ 0.52 vs test 0.43): the
  validation set drives checkpoint selection, so the disjoint test number is
  the one to trust and report.

---

## 3. What is NOT the problem (do not waste time here)

- **Architecture capacity.** Eliason et al. found a *simple* U-Net beating
  DeepLabV3+ on this task; the Jelas review concludes data is the primary
  hurdle; and our own phase-2 plateau shows capacity is not the bottleneck.
  Swapping the Attention Res-UNet for TransU-Net++, DeepLabV3+, or a heavier
  backbone will **not** fix a formulation/label problem and is likely to
  overfit our dataset further.
- **More augmentation / hyperparameter tuning.** Marginal at best given §1.
- **More single-image patches of the same kind.** We already saw diminishing
  returns: 2.4× more data moved honest F1 from 0.32 → 0.43, but the remaining
  gap is formulation-bound, not volume-bound.

---

## 4. What would actually move the needle (ranked)

1. **Bi-temporal input (highest expected impact, moderate effort).** Give the
   model year *Y−1* **and** year *Y* composites — either early-fused (stack to
   8 channels; we already have the multispectral-injection pattern for adapting
   `conv1`) or a Siamese encoder with a difference head. This aligns the
   architecture with the task and is the single change most likely to raise
   both recall and F1 toward the ~0.80 bi-temporal range. The downloader can
   fetch the *Y−1* composite per patch with the existing AOI/registry logic.
2. **Prior-year ignore mask (low effort, clean gain).** Exclude pixels with
   `lossyear ∈ [Y−3, Y−1]` from the loss and the metrics, so old clearings stop
   being counted as false negatives/positives. One extra mask band; expected to
   raise precision and de-noise training.
3. **SAR fusion (higher effort, robustness gain).** Add Sentinel-1 annual
   VV/VH statistics as extra channels for cloud-independent signal. Strong
   literature support; bigger engineering lift.
4. **Second reference for evaluation (low effort, high credibility).** Validate
   on a small PRODES/DETER/MapBiomas-Alerta or hand-checked set. This both
   gives a truer error estimate and lets the thesis *quantify* how much of the
   Hansen disagreement is the reference's fault rather than the model's.

---

## 5. How to frame the 0.43 honestly in the report

- **Do not compare to the F1 ≈ 0.95–0.98 papers** (Eliason, John & Zhang,
  Soundararajan). Those segment **static forest/non-forest** on the balanced
  Bragagnolo benchmark — a different, much easier and better-posed problem than
  single-image annual-loss attribution. Comparing them is comparing tasks.
- **The fair comparison** is annual change detection against an imperfect
  reference. There, the bi-temporal PRODES study at F1 ≈ 0.80
  (arXiv:2512.08075) is the relevant target, and the gap to it is explained by
  (a) our single-image formulation and (b) Hansen's ~25 % year-attribution
  noise — both named, both fixable.
- **The honest story:** within a deliberately constrained scope (single-image,
  single-reference, optical-only, Amazon case study), the pipeline reaches
  F1 ≈ 0.43 on a leakage-free spatial split, the limitations are *identified
  and quantified*, and a concrete, literature-backed path to the ~0.80 regime
  is laid out. That is a stronger thesis narrative than an unexplained high
  number.

---

## Update: the top-two fixes were implemented and validated (2026-06-13)

Two of the recommended fixes were carried out and confirm the diagnosis above.

**Bi-temporal input (fix #1) — the largest gain in the project.** Stacking the
year Y-1 composite under year Y (8-channel early fusion) plus the prior-year
ignore mask, trained on the same spatial split:

| Model | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Single-image | 0.272 | 0.428 | 0.539 | 0.354 |
| **Bi-temporal** | **0.376** | **0.547** | **0.710** | 0.445 |

+0.12 F1 and a large precision jump (0.54 -> 0.71): exactly the predicted
effect — with two dates the model stops calling already-bare ground "new loss."
The single-image plateau in phase-2 fine-tuning was the formulation ceiling,
and lifting the formulation lifted the ceiling.

**Second reference (fix #4) — reference noise quantified.** On a sample of test
patches (micro F1): model-vs-Hansen 0.40, model-vs-MapBiomas 0.42, and
Hansen-vs-MapBiomas only **0.35**. The two independent references agree with
each other *less* than the model agrees with either, and the model agrees
slightly more with MapBiomas (which it never trained on). This empirically
confirms §1.2: a large share of the apparent error is reference noise and
definitional difference, not model error.

Still open (future work): SAR was deliberately excluded to keep the optical-
only, cloud-by-compositing story; an ignore mask for sub-annual timing and a
larger human-checked validation set remain natural extensions.

## References used in this analysis
- Hansen GFC accuracy: Hansen et al. 2013 validation (year-correct 75.2 %;
  ±1 yr 96.7 %; loss 13 % FP / 12 % FN) — Global Forest Change dataset
  documentation; Global Forest Watch accuracy blog.
- Bi-temporal / change-detection norm: Sartor et al. 2024 [9];
  Soundararajan et al. 2025 [7]; Amazon CD with PRODES, F1 0.80
  (arXiv:2512.08075); 2024–2025 Siamese/transformer CD literature.
- SAR–optical fusion: Hansen et al. 2020 [13]; S1+S2 Amazon fusion under cloud
  (IEEE 10046410 / ISPRS 2023); near-real-time L8+S2+S1 fusion, ~91.6 % PA
  (Remote Sensing of Environment 2023).
- Architecture is secondary: Eliason et al. 2023 [11]; Jelas et al. 2024 [5].
