# Lab 7 — Visual Wake Words (VWW) using Transfer Learning

**Source file:** [`lab 7.ipynb`](../lab%207.ipynb)  
**Git Branch:** `lab-7`

## What This Lab Is About
This lab builds a **Visual Wake Words (`person` vs. `no_person`)** binary image classifier using **transfer learning** on **MobileNetV2 ($\alpha = 0.35$)** at `96 × 96 × 3` resolution, quantizes it to full **INT8 TFLite**, and tunes a recall-focused decision threshold for smart occupancy/lighting control.

### Pipeline & Workflow
1. **COCO 2017 Dataset & 0.5% Area Rule:** Downloads COCO 2017 validation images and annotations, labeling an image `person` if any non-crowd `person` bounding box covers `≥ 0.5%` of total image area. Samples **800 images per class** (`1,600` total) with a stratified `70:15:15` split (`1,120` train / `240` val / `240` test).
2. **Two-Stage Transfer Learning (`MobileNetV2, α=0.35`):**
   - **Stage 1 (Feature Extraction):** Frozen ImageNet backbone + `GlobalAveragePooling2D` + `Dropout(0.2)` + `Dense(2, Softmax)` trained for `8` epochs (`Adam(1e-3)`).
   - **Stage 2 (Fine-Tuning):** Unfreezes the top `30` layers (keeping `BatchNormalization` frozen) and fine-tunes for `8` epochs (`Adam(1e-5)`).
3. **Full INT8 Quantization & Live Camera Test:** Converts to `vww_int8.tflite` using `200` representative raw RGB samples (`0..255`), compares float vs. INT8 accuracy and file size (`< 1 MB` target), and tests `5` live smartphone photos.
4. **Threshold Selection:** Sweeps thresholds (`0.20–0.90`) on validation probabilities to pick the highest threshold achieving `≥ 95%` person recall, saving deployment parameters to `vww_metadata.json`.

## Possible / Expected Outcomes
*(Note: Requires Google Colab GPU runtime to download COCO 2017 val2017 (~1 GB) and train.)*
- **Model Compression:** Quantizing MobileNetV2 ($\alpha=0.35$) to `vww_int8.tflite` substantially reduces size relative to `vww_float.keras` while aiming to keep file size under `1 MB` and preserve classification accuracy.
- **Error Modes & Operational Threshold:** Common misclassifications involve tiny/distant people near the `0.5%` area boundary, partial occlusion, or printed photos; threshold tuning prioritizes high person recall so automated lighting does not turn off while someone is present.
