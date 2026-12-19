# AI Hallucinations – Stage 2

This repository contains the Stage 2 Scientific Python implementation for generating, segmenting, and analyzing visual object hallucinations across three image-generation models: **ReFIR**, **OmniPaint**, and **Magnet**.

---

## Project Overview

In accordance with the assignment guidelines, this project:
1. Selects a **well-known public dataset** containing images with **at least 2 distinct objects** per image (e.g., people, fruits, trees, etc.).
2. Uses **10 original images** and generates **10 modified images containing intentional object hallucinations**.
3. Applies **CLIPSeg** segmentation (`THRESHOLD = 0.25`) to compute the **pixel area percentage** occupied by each target object label in the generated images.
4. Documents the **exact prompts, generation settings, and model names/versions** used to create every image for full transparency and reproducibility.

> **Important Note on Measurement:**  
> CLIPSeg measures the **pixel area percentage** assigned to predefined text labels based on a probability threshold (`THRESHOLD = 0.25`). It does **not** verify whether an object truly exists in the image or measure overall model accuracy.

---

## Models Used

- **ReFIR** – *(add exact model version / checkpoint if applicable)*
- **OmniPaint** – *(add exact model version / checkpoint if applicable)*
- **Magnet** – *(add exact model version / checkpoint if applicable)*
- **Segmentation Model:** CLIPSeg (`THRESHOLD = 0.25`)

---

## Repository Structure

```text
├── Stage2_Notebook.ipynb          # Full Colab/Scientific Python notebook (replace with exact filename)
├── stage2_outputs.zip             # Exported archive of all final deliverables
│   ├── dataset_final/             # 10 original images and 10 generated (hallucinated) images
│   └── outputs_final/             # Segmentation masks, quantitative CSV results, plots, and JSON settings
│       └── generation_settings_final.json  # Exact prompts & generation parameters for reproducibility
└── README.md
