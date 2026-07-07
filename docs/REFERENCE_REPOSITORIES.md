# Code Repositories & Datasets Consulted

Reference list of all external code and data resources connected to this
project, for citation in the thesis. "Role" states exactly how each resource
relates to this TFG so the usage declaration is accurate.

## Companion code of papers in the bibliography

| Reference (TFG bibliography) | Repository | Role in this project |
|---|---|---|
| Eliason, Holubec & Mosk 2023, *Comparing Deep Learning Approaches to Image Segmentation for Monitoring Deforestation* [11] | https://github.com/jcblsn/rainforest-segmentation | Methodological reference: model comparison framework, 256² tiling, augmentation choices. TensorFlow/Keras (consulted, no code reused). |
| John & Zhang 2022, *An attention-based U-Net for detecting deforestation within satellite sensor imagery* [20] | https://github.com/davej23/attention-mechanism-unet | Official code (incl. pre-trained HDF5 models). Conceptual basis for choosing the Attention U-Net family for Amazon imagery. |
| Jamali et al. 2023, *TransU-Net++* [21] | https://github.com/aj1365/TransUNetplus2 | Official code, MIT license. Candidate architecture for future comparison experiments. |
| Soundararajan et al. 2025, *DeepLabV3+/EfficientNet-B08 multi-temporal detection* [7] | https://github.com/joesound212985/Deep-Learning-Driven-Multi-Temporal-DeeplabV3-Efficientenet-B08-for-Deforestation | Official code. Source of adopted practices: validation-set threshold sweeps, photometric augmentation, checkpoint-on-validation-metric. |
| Irvin et al. 2020, *ForestNet* [12] | https://stanfordmlgroup.github.io/projects/forestnet/ (dataset + project page) | Dataset/project reference for driver classification (out of scope here; cited as the "beyond detection" direction). |
| Sartor et al. 2024, *Deforestation monitoring in the Ivory Coast* [9] | No public code repository found (paper + arXiv only: https://arxiv.org/abs/2409.11186) | Methodological reference: non-overlapping ROI tiling — basis for this project's spatially blocked split. |

## Datasets

| Dataset | Location | Role |
|---|---|---|
| Hansen Global Forest Change v1.13 (2000–2024) | GEE asset `UMD/hansen/global_forest_change_2025_v1_13` · https://glad.earthengine.app/view/global-forest-change | Ground-truth labels (`lossyear` band) for training and temporal validation. |
| NASA HLS v2.0 (HLSS30 + HLSL30) | GEE assets `NASA/HLS/HLSS30/v002`, `NASA/HLS/HLSL30/v002` · https://lpdaac.usgs.gov/products/hlss30v002/ | Input imagery: harmonized Sentinel-2 + Landsat 8/9 surface reflectance at 30 m. |
| Bragagnolo et al. — Amazon & Atlantic Forest segmentation datasets | https://zenodo.org/records/4498086 (2021) · https://zenodo.org/records/3233081 (2019) | Benchmark used by [7], [11], [20]. Useful for a comparability experiment: evaluating this project's architecture on a public forest/non-forest benchmark. |

## Frameworks and libraries used directly in this project's code

| Library | Repository | Used for |
|---|---|---|
| PyTorch | https://github.com/pytorch/pytorch | Model, training, inference |
| torchvision | https://github.com/pytorch/vision | Pre-trained ResNet34 encoder (ImageNet weights) |
| Google Earth Engine Python API | https://github.com/google/earthengine-api | Server-side compositing and Hansen queries |
| geemap | https://github.com/gee-community/geemap | GeoTIFF export from Earth Engine |
| rasterio | https://github.com/rasterio/rasterio | Reading GeoTIFFs + recovering patch footprints (leakage audit) |
| scikit-learn | https://github.com/scikit-learn/scikit-learn | Train/val/test splitting |
| NumPy / pandas / matplotlib / seaborn / tqdm | github.com/numpy/numpy · github.com/pandas-dev/pandas · github.com/matplotlib/matplotlib · github.com/mwaskom/seaborn · github.com/tqdm/tqdm | Data handling, EDA, figures |

## Implementation-pattern references (not in the bibliography)

| Resource | Repository | Relation |
|---|---|---|
| Oktay et al. 2018, *Attention U-Net* (original attention-gate paper) | https://arxiv.org/abs/1804.03999 (official code: https://github.com/ozan-oktay/Attention-Gated-Networks) | The attention-gate design used in this project's decoder. |
| LeeJunHyun *Image_Segmentation* | https://github.com/LeeJunHyun/Image_Segmentation | Widely used PyTorch reference implementation of Attention U-Net; this project's `AttentionGate`/`ConvBlock` follow this standard formulation. |
| segmentation_models.pytorch | https://github.com/qubvel-org/segmentation_models.pytorch | Standard library for encoder–decoder segmentation models; useful for future architecture comparisons under identical training conditions. |

---
*All URLs verified on 2026-06-12. The Soundararajan repository is linked from
the paper's Data Availability Statement; the John & Zhang repository is the
one referenced from the publication; jcblsn/rainforest-segmentation is the
repository cited in the TFG bibliography entry [11].*
