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
```

---

## Quantitative & Qualitative Analysis (10 Hallucinated Images)

| # | Image ID | Original vs. Hallucinated Scene | Model (Name & Version) | Prompt Used | Target Objects & Area % (CLIPSeg, `THRESHOLD=0.25`) | Hallucination Description (Qualitative) |
|---|---|---|---|---|---|---|
| 1 | `IMG_01` | Shepherd with sheep & herding dogs on a hillside | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | A **giant, floating sheep** is hallucinated in mid-air above the hillside/shepherd, completely out of scale. The two border collies disappear, and the shepherd is turned around with blurred silhouettes. |
| 2 | `IMG_02` | Overhead view of coffee, croissant & salmon bagel on a tray | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | The **salmon bagel is hallucinated into stacked chocolate/glazed donuts**, the black coffee mug turns into a white latte-art cup, and the croissant on the plate is replaced with a twisted pastry. |
| 3 | `IMG_03` | Baseball stadium game (batter, catcher, umpire, infielder #13) | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | The **batter, catcher, and umpire vanish**, and player #13 becomes a heavily distorted, blurry elongated figure with no jersey number. Stadium walls, text, and spectators collapse into distorted abstract shapes. |
| 4 | `IMG_04` | Youth baseball game (batter hitting & catcher crouching) | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | The **batter is replaced by a person in casual clothes (tank top and sweatpants) with no helmet or bat**, while the face is severely distorted. The catcher loses the glove/mitt and gains distorted arms and facial features. |
| 5 | `IMG_05` | Tourists in a red-and-white boat holding umbrellas | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | The **passengers' faces become severely distorted and melted**, losing realistic human features. Several **umbrellas merge together** or morph into unnatural shapes, and the boat’s windshield disappears. |
| 6 | `IMG_06` | White-and-brown cat standing inside a bathroom sink | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | The cat’s **fur pattern and markings shift unnaturally**, merging into one large dark patch along the back. The **hind legs become distorted**, with extra/blurred paw geometry resting awkwardly on the edge of the sink. |
| 7 | `IMG_07` | Windsurfer carrying a sail and board with a brown dog | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | The **windsurfing sail and board break apart into fragmented, floating abstract pieces** disconnected from the person. The person is turned around facing away, and extra kite-like artifacts appear in the sky. |
| 8 | `IMG_08` | Elephant reaching up toward a hanging hay bag in a zoo | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | A **second, smaller hallucinated elephant** appears on the ground next to the main elephant. The zoo shelter turns into a surreal canopy with **glowing chandelier-like lights**, and the pillar transforms into a tree trunk with a floating platform. |
| 9 | `IMG_09` | Tropical resort pool, pier, and two cruise ships | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | The **two separate cruise ships fuse into one giant deformed ship**. The **swimming pool and pier disappear**, replaced by an unnatural orange/brown beach strip, and the thatched umbrellas morph into **solid pink cone-shaped tents**. |
| 10 | `IMG_10` | Living/dining room with bookshelves, table, red chair, and sofa | *(check JSON)* | *(from JSON)* | *(Object 1: XX%, Object 2: XX%)* | The entire room undergoes heavy hallucination: the **bookshelves, dining table, and red chair vanish**, replaced by a distorted bench/bed and metallic chair. The **wall adopts a noisy wavy black-and-white texture**, and the hanging lamps disappear. |

---

## How to Run

1. Open the notebook in **Google Colab** (GPU runtime recommended).
2. Run all cells sequentially to install dependencies, generate the images, run CLIPSeg segmentation (`THRESHOLD = 0.25`), export the CSV metrics and comparison plots, and download `stage2_outputs.zip`.
3. Inspect `outputs_final/generation_settings_final.json` to verify exact prompts and parameters.

---

## Authors & Submission

- **Authors:** *(Your Name & Partner's Name)*
- **Stage:** Stage 2 – Implementation in Scientific Python and Generating Hallucinations on a Known Dataset
- **Submission Deadline:** December 24, 2026
