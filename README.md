# Stage 2: Implementation in Scientific Python and Generating Hallucinations on a Known Dataset

This repository contains the code, dataset, and quantitative outputs for Stage 2 of our project, focusing on generating and analyzing AI image hallucinations across three research-based approaches:
* **ReFIR (NeurIPS 2024):** Restoration hallucinations on blurred/downscaled images (`IMG_01`–`IMG_03`).
* **OmniPaint (ICCV 2025):** Lingering "ghost" artifacts during object inpainting/removal (`IMG_04`–`IMG_07`).
* **Magnet (NeurIPS 2024):** Composition and attribute bleeding using MiDaS depth maps and ControlNet (`IMG_08`–`IMG_10`).

## Quantitative Results Summary
![Area Percentage Chart](outputs_final/area_percentage_chart_final.png)

## Repository Structure
* `dataset_final/`
  * `original_images/`: 10 original images (`512x512`).
  * `hallucinated_images/`: The corresponding 10 generated/hallucinated images.
* `outputs_final/`
  * `segmentation_masks/`: Visual comparisons of CLIPSeg segmentation masks (`threshold = 0.25`).
  * `area_percentage_chart_final.png`: Summary bar chart comparing segmented object area percentages across all 10 images.
  * `quantitative_analysis_final.csv`: Raw quantitative results (`Image_ID`, `Paper`, `Object`, `Area_Percentage`).
  * `generation_settings_final.json`: Complete log of generation parameters and seeds for reproducibility.
* **Notebook (`.ipynb`):** Full Google Colab implementation including setup, model inference, CLIPSeg analysis, and export scripts.
