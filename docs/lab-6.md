# Lab 6B — Teach Your Phone to Hear "Stop" (`belt_kws_stop` on Edge Impulse)

**Source file:** [`lab 6 activity.pdf`](../lab%206%20activity.pdf)  
**Git Branch:** `lab-6b`

## What This Lab Is About
This activity (**Lab 6B**) validates the *"Shout STOP!"* voice emergency-stop keyword spotting project (`belt_kws_stop`) inside **Edge Impulse Studio** (`studio.edgeimpulse.com`), complementing the Colab DS-CNN pipeline from **Lab 5 & 6A** (`lab 5.ipynb`). It uses an **MFCC + Neural Network Classifier** impulse trained to distinguish **`STOP`**, **`UNKNOWN`**, and **`NOISE`** on 1-second audio windows.

### Workflow Shown in Activity
- **Impulse Pipeline:** `Audio (1 s windows) -> MFCC Feature Extraction -> Classifier (NOISE / STOP / UNKNOWN)`.
- **Model Testing:** Evaluates the trained impulse against held-out 1-second test samples (e.g., `noise_8`, `noise_23`, `noise_35`, `noise_167`, `noise_176`, `noise_198`, `noise_200`) and inspects cluster separation in the **Feature Explorer**.

## Observed Outcomes (Unoptimized Float32 Model Testing)
- **Overall Test Accuracy:** `92.81%`
- **Area Under ROC Curve (AUC):** `0.99`
- **Weighted Average Precision:** `0.94` | **Recall:** `0.94` | **F1 Score:** `0.94`
- **Confusion Matrix Breakdown:**
  - **`NOISE`:** `95.5%` correct (`4.5%` predicted `UNKNOWN`, F1 = `0.98`)
  - **`STOP`:** `82.6%` correct (`8.7%` predicted `UNKNOWN`, `8.7%` `UNCERTAIN`, F1 = `0.86`)
  - **`UNKNOWN`:** `93.8%` correct (`3.1%` predicted `STOP`, `3.1%` `UNCERTAIN`, F1 = `0.93`)
- **Feature Explorer:** Shows distinct clusters with isolated boundary misclassifications, explaining why `STOP` occasionally falls into `UNKNOWN` or `UNCERTAIN`.
