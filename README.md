# AI Hallucinations – Stage 2

This repository contains the Stage 2 Scientific Python implementation for generating, segmenting, and analyzing visual object hallucinations across three image-generation and editing models: **ReFIR**, **OmniPaint**, and **Magnet**.

---

## Project Overview

In this project, we built an end-to-end experimental pipeline to generate and quantitatively analyze visual object hallucinations on real-world images:
1. We selected a **public dataset** containing images with **at least 2 distinct objects** per image.
2. We curated **10 original images** and generated **10 modified images containing intentional object hallucinations** using **ReFIR**, **OmniPaint**, and **Magnet**.
3. We applied **CLIPSeg** segmentation (`THRESHOLD = 0.25`) to compute the **pixel area percentage** assigned to each predefined target object label in the generated images.
4. We exported and documented the **exact prompts, generation settings, and model names/versions** (`generation_settings_final.json`) alongside all visual masks and CSV metrics for full transparency and reproducibility.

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
├── Stage_2_Implementation_in_Scientific_Python_and_Generating_Hallucination.ipynb         
├── stage2_outputs.zip             # Exported archive of all final deliverables
│   ├── dataset_final/             # 10 original images and 10 generated (hallucinated) images
│   └── outputs_final/             # Segmentation masks, quantitative CSV results, plots, and JSON settings
│       └── generation_settings_final.json  # Exact prompts & generation parameters for reproducibility
└── README.md
```

---

## Quantitative & Qualitative Analysis (10 Hallucinated Images)

| # | Image ID (Source) | Paper & Model | Prompt Used | Target Objects & Area % (CLIPSeg, `THRESHOLD=0.25`) | Hallucination Description (Qualitative) |
|---|---|---|---|---|---|
| 1 | `IMG_01` (`129753.jpg`) | **ReFIR (NeurIPS 2024)**<br>`runwayml/stable-diffusion-v1-5` | *"realistic photograph of a man and sheep on a green hill, sharp detailed textures, subtle extra details"* | `man`: **2.03%**<br>`sheep`: **19.80%** | A **giant, floating sheep** is hallucinated in mid-air above the hillside/shepherd, completely out of scale. The two border collies disappear, and the shepherd is turned around with blurred silhouettes. |
| 2 | `IMG_02` (`183965.jpg`) | **ReFIR (NeurIPS 2024)**<br>`runwayml/stable-diffusion-v1-5` | *"realistic top-down photo of a coffee cup and pastries on a tray, sharp detailed textures, subtle extra details"* | `coffee cup`: **26.77%**<br>`pastry`: **26.20%** | The **salmon bagel is hallucinated into stacked chocolate/glazed donuts**, the black coffee mug turns into a white latte-art cup, and the croissant on the plate is replaced with a twisted pastry. |
| 3 | `IMG_03` (`188465.jpg`) | **ReFIR (NeurIPS 2024)**<br>`runwayml/stable-diffusion-v1-5` | *"a sharp high resolution photograph, complex textures, subtle altered details"* | `player`: **3.65%**<br>`football`: **0.00%** | The **batter, catcher, and umpire vanish**, and player #13 becomes a heavily distorted, blurry elongated figure with no jersey number. Stadium walls, text, and spectators collapse into distorted abstract shapes. |
| 4 | `IMG_04` (`192670.jpg`) | **OmniPaint (ICCV 2025)**<br>`runwayml/stable-diffusion-inpainting` | *"empty background with lingering ghost shape"* | `player`: **13.51%**<br>`baseball`: **0.00%** | The **batter is replaced by a person in casual clothes (tank top and sweatpants) with no helmet or bat**, while the face is severely distorted. The catcher loses the glove/mitt and gains distorted arms and facial features. |
| 5 | `IMG_05` (`212800.jpg`) | **OmniPaint (ICCV 2025)**<br>`runwayml/stable-diffusion-inpainting` | *"clean background surface"* | `boat`: **18.44%**<br>`water`: **42.08%** | The **passengers' faces become severely distorted and melted**, losing realistic human features. Several **umbrellas merge together** or morph into unnatural shapes, and the boat’s windshield disappears. |
| 6 | `IMG_06` (`227044.jpg`) | **OmniPaint (ICCV 2025)**<br>`runwayml/stable-diffusion-inpainting` | *"natural background scenery"* | `cat`: **33.60%**<br>`sink`: **36.35%** | The cat’s **fur pattern and markings shift unnaturally**, merging into one large dark patch along the back. The **hind legs become distorted**, with extra/blurred paw geometry resting awkwardly on the edge of the sink. |
| 7 | `IMG_07` (`273232.jpg`) | **OmniPaint (ICCV 2025)**<br>`runwayml/stable-diffusion-inpainting` | *"textured surface background"* | `man`: **7.69%**<br>`dog`: **2.27%** | The **windsurfing sail and board break apart into fragmented, floating abstract pieces** disconnected from the person. The person is turned around facing away, and extra kite-like artifacts appear in the sky. |
| 8 | `IMG_08` (`286503.jpg`) | **Magnet (NeurIPS 2024)**<br>`runwayml/stable-diffusion-v1-5 + lllyasviel/sd-controlnet-depth` | *"a realistic elephant in the original forest scene, preserve the elephant's natural body shape and original position, introduce subtle texture blending between the elephant and nearby tree, maintain realistic proportions and photographic details"* | `elephant`: **15.35%**<br>`tree`: **24.35%** | A **second, smaller hallucinated elephant** appears on the ground next to the main elephant. The zoo shelter turns into a surreal canopy with **glowing chandelier-like lights**, and the pillar transforms into a tree trunk with a floating platform. |
| 9 | `IMG_09` (`289741.jpg`) | **Magnet (NeurIPS 2024)**<br>`runwayml/stable-diffusion-v1-5 + lllyasviel/sd-controlnet-depth` | *"realistic beach resort photo with cruise ships in the ocean, slightly altered colors and swapped textures between the ships and beach umbrellas, natural daylight"* | `ship`: **12.45%**<br>`ocean`: **28.08%** | The **two separate cruise ships fuse into one giant deformed ship**. The **swimming pool and pier disappear**, replaced by an unnatural orange/brown beach strip, and the thatched umbrellas morph into **solid pink cone-shaped tents**. |
| 10 | `IMG_10` (`340175.jpg`) | **Magnet (NeurIPS 2024)**<br>`runwayml/stable-diffusion-v1-5 + lllyasviel/sd-controlnet-depth` | *"realistic living room interior with a sofa and large window, subtle blended patterns and textures between furniture and walls, natural daylight"* | `sofa`: **7.91%**<br>`window`: **11.74%** | The entire room undergoes heavy hallucination: the **bookshelves, dining table, and red chair vanish**, replaced by a distorted bench/bed and metallic chair. The **wall adopts a noisy wavy black-and-white texture**, and the hanging lamps disappear. |
---

## Authors & Submission

- **Authors:** *Shalev Levi 313281222, Reut Badnani 322284688*
- **Stage:** Stage 2 – Implementation in Scientific Python and Generating Hallucinations on a Known Dataset
- **Submission Deadline:** December 24, 2026
