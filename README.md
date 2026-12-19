# AI Hallucinations – Stage 2

This repository contains the Stage 2 Scientific Python implementation for generating, segmenting, and analyzing visual object hallucinations across three image-generation and editing models: **ReFIR**, **OmniPaint**, and **Magnet**.

---

## Project Overview

In this project, we built an end-to-end experimental pipeline to generate and quantitatively analyze visual object hallucinations on real-world images:
1. We selected a **public dataset** containing images with **at least 2 distinct objects** per image.
2. We curated **10 original images** and generated **10 modified images containing intentional object hallucinations** using **ReFIR**, **OmniPaint**, and **Magnet**.
3. We applied **CLIPSeg** segmentation (`THRESHOLD = 0.25`) to compute the **pixel area percentage** assigned to each predefined target object label in the generated images.
4. We exported and documented the **exact prompts, generation settings, and model names/versions** (`generation_settings_final.json`) alongside all visual masks and CSV metrics for full transparency and reproducibility.

> **Important Note on Measurement:**  
> CLIPSeg measures the **pixel area percentage** assigned to predefined text labels based on a probability threshold (`THRESHOLD = 0.25`). It does **not** verify whether an object truly exists in the image or measure overall model accuracy.

---

## Background on the Evaluated Methods

To examine different forms of visual manipulation and potential hallucinations, this project draws on three recent image-generation and editing frameworks:

- **ReFIR (Reference-based Fine-grained Image Restoration / Editing):** Focuses on restoring or modifying target regions in an image using reference guidance and generative priors. When the prior conflicts with the original scene or introduces unsupported visual cues, the model may synthesize details or objects that were not present in the source image.
- **OmniPaint:** A unified diffusion-based framework designed for object-level image editing (such as object insertion, replacement, and removal) using text prompts and spatial masks. In hallucination testing, OmniPaint allows us to evaluate how effectively the model adheres to prompt constraints—or invents extra/unintended elements while blending edited regions into the scene.
- **Magnet:** A generative image manipulation method that targets attribute- and object-level binding across a scene. Because it operates over multiple visual concepts simultaneously, it can exhibit "binding" or leakage errors—assigning attributes, textures, or objects to unintended regions, which creates realistic-looking hallucinations.
- **Segmentation Model (CLIPSeg):** A zero-shot text-prompted segmentation model that produces pixel-level probability maps for predefined object labels. In our pipeline, a binary mask is created using `THRESHOLD = 0.25` to calculate the percentage of the image area associated with each target label.

---

## Repository Structure

```text
├── Stage2_Notebook.ipynb          # Full Colab/Scientific Python notebook (replace with exact filename)
├── stage2_outputs.zip             # Exported archive of all final deliverables
│   ├── dataset_final/             # 10 original images and 10 generated (hallucinated) images
│   └── outputs_final/             # Segmentation masks, quantitative CSV results, plots, and JSON settings
│       └── generation_settings_final.json  # Exact prompts & generation parameters for reproducibility
└── README.md
