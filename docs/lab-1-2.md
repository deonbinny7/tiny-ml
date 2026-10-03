# Lab 1 & 2 — Real-Time Rotational Dynamics & Edge-AI Payload Safety System

**Source file:** [`lab 1 and 2.pdf`](../lab%201%20and%202.pdf)  
**Course:** Tiny Machine Learning (`MAI524B-5`) — Dept. of Computer Science, CHRIST (Deemed to be University)  
**Git Branch:** `lab-1-2`

## What This Lab Is About
This lab builds an end-to-end TinyML pipeline to predict **payload stability (`SAFE` vs. `FALL`)** on an autonomous mobile robot / rotating platform using smartphone gyroscope measurements recorded with **phyphox**.

### Pipeline & Workflow
1. **Data Collection (phyphox):** Tri-axial angular velocity (`gx`, `gy`, `gz` in rad/s) and absolute magnitude recorded at **99.68 Hz** (`5,334` samples over `53.50 s`).
2. **Preprocessing:** 4th-order Butterworth low-pass filter (`cutoff = 10.0 Hz`) followed by 1-second sliding windows (`100` samples, `50%` overlap / step `50`), producing **105 windows**.
3. **Feature Extraction:** 24 statistical features (`mean`, `std`, `min`, `max`, `rms`, `range`) computed across X, Y, Z, and magnitude.
4. **Thresholding & Labeling:** Windows with `mag_rms >= 1.6045 rad/s` (80th percentile) are labeled `FALL (1)` (21 windows) and the rest `SAFE (0)` (84 windows). Stratified `70 / 15 / 15` train/val/test split with `StandardScaler`.
5. **Model Comparison:** Trains and compares **Logistic Regression**, **Decision Tree (`max_depth=5`)**, and a **Tiny Neural Network** (`Input(24) -> Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(1, Sigmoid)`, **545 parameters / 2.13 KB**).
6. **Quantization & Deployment:** Converts the Tiny NN to Float32, Dynamic Range, and Full INT8 `.tflite`, verifies INT8 accuracy, runs permutation feature importance, and exports a C header (`model_int8.h`) for Arduino/ESP32 TFLite Micro.

## Observed Outcomes
- **Tiny NN Test Metrics (16 test windows):**
  - **Accuracy:** `93.75%`
  - **Precision:** `0.7500`
  - **Recall:** `1.0000` (zero missed `FALL` events; confusion matrix: 12 TN, 1 FP, 0 FN, 3 TP)
  - **F1 Score:** `0.8571`
- **TFLite Model Comparison:**
  - `model_float32.tflite`: **4.14 KB** | Accuracy `93.75%` | Recall `1.00`
  - `model_dynamic.tflite`: **4.14 KB** | Accuracy `93.75%` | Recall `1.00`
  - `model_int8.tflite`: **3.48 KB** | Accuracy `93.75%` | Recall `1.00`
- **Deliverables:** `model.keras`, `scaler.pkl`, `scaler.json`, `features.csv`, `model_float32.tflite`, `model_dynamic.tflite`, `model_int8.tflite`, `model_int8.h`, `confusion_matrix.png`, `feature_importance.png`, `model_comparison.csv`.
