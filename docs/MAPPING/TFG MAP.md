Proposal + Initial Report
[[TFG Informe Inicial-3-3.pdf]]

📌 1. Project Foundation

- [[1.0 Introduction and Global Context]]: FAO statistics on global forest area, the definition of deforestation, and the climate/biodiversity crisis.
    
- [[1.1 Project Objectives]]: Clear breakdown of the primary goal (building a semantic segmentation model) and secondary goals (analyzing multi-spectral data, handling cloud cover).
    
- [[1.2 Proposed Timeline & Milestones]]: Your Gantt chart or step-by-step roadmap to completion.

📚 2. Literature Review & State of the Art

- [[2.0 Traditional ML vs Deep Learning]]: Why Deep Learning (U-Net) outperforms SVMs and Random Forests for spatial feature extraction in satellite imagery.
    
- [[2.1 Deep Learning Architectures for Segmentation]]: Notes on U-Net, AResU-Net, DeepLab, and ForestNet.
    
- [[2.2 Sensor Fusion (Optical + SAR)]]: Research on combining Sentinel-1 (Radar) and Sentinel-2 (Optical) to bypass Amazonian cloud cover.
    
- [[2.3 Spatiotemporal Approaches]]: Notes on 3D CNNs and ConvLSTMs for analyzing deforestation over time rather than just static snapshots.

## 🛰️ 3. Data & Methodology

_The exact scientific rationale and engineering behind your datasets._

- [[3.0 Sentinel-2 Optical Data Rationale]]: Explanation of B2, B3, B4, and B8 (NIR). Why NIR is the "secret weapon" for detecting vegetation loss.
    
- [[3.1 NDVI (Normalized Difference Vegetation Index)]]: The math behind it and why it's a critical feature for the neural network.
    
- [[3.2 Hansen Global Forest Change Dataset]]: Information on your ground truth labels (`lossyear`), its strengths, and its limitations (annual vs. alert-based).
    
- [[3.3 The Cloud Cover Problem]]: How the Amazon's climate impacts optical data and the mathematical masking function (`mask_s2_clouds`) used to mitigate it.
    
- [[3.4 Harmonized Landsat Sentinel-2 (HLS)]]: Notes on increasing dataset frequency to 2-3 days using NASA's HLS.


## 4. Codebase & Implementation

_Documentation of your Python scripts and Google Earth Engine pipeline._

- [[4.0 Data Extraction (main.py)]]: Explanation of the GEE initialization, random coordinate generation in the Amazon basin, and parallel downloading of TIF files.
    
- [[4.1 Exploratory Data Analysis (eda.py)]]: Notes on class imbalance (calculating the % of deforested pixels vs intact forest) and spectral histograms.
    
- [[4.2 Visualization (visualize.py)]]: How the rasterio library is used to stack RGB bands and verify the spatial alignment of the satellite image with the Hansen mask.
    
- [[4.3 U-Net Model Architecture]]: (To be built) Documentation of your PyTorch/TensorFlow layers, input shapes `(H, W, 4)`, and chosen Loss Function (e.g., Focal Loss or Dice Loss to handle the class imbalance).

## 📈 5. Results & Evaluation

_Where you will document your model's performance._

- [[5.0 Evaluation Metrics]]: Definitions of IoU (Intersection over Union), F1-Score, Precision, and Recall in the context of semantic segmentation.
    
- [[5.1 Model Training Logs]]: Loss curves, hyperparameter tuning notes, and training vs. validation accuracy.
    
- [[5.2 Visual Predictions]]: Side-by-side comparisons of: `Ground Truth` vs `Model Prediction` vs `RGB Input`.