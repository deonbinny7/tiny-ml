# Lab 3 — Multi-Class Human Activity Recognition & Model Quantization

**Source file:** [`lab 3.ipynb`](../lab%203.ipynb)  
**Git Branch:** `lab-3`

## What This Lab Is About
This lab implements a **three-class Human Activity Recognition (HAR)** pipeline (**Idle**, **Walking**, **Sit-ups**) using smartphone **Linear Acceleration (X, Y, Z)** recordings exported from **phyphox**, and systematically benchmarks four **TensorFlow Lite** quantization schemes.

### Pipeline & Workflow
1. **Input Data:** Reads `Raw Data.csv` directly from three uploaded phyphox ZIP archives (`Idle`, `Walking`, `Sit-ups`).
2. **Windowing & Features:** Segments signals into non-overlapping **1-second windows** (`100` samples at `100 Hz`), computes 3D acceleration magnitude $|a| = \sqrt{a_x^2 + a_y^2 + a_z^2}$, and extracts **3 statistical features** per window: `mean`, `std`, and `rms`.
3. **Model Architecture:** Stratified `75:25` train/test split. Normalization layer adapted on **training data only** inside a compact Keras MLP: `Input(3) -> Normalization -> Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(3, Softmax)`.
4. **TFLite Conversion (4 Variants):**
   - Float32 baseline (`har_float32.tflite`)
   - Dynamic-range quantization (`har_dynamic_range.tflite`)
   - Float16 weight quantization (`har_float16.tflite`)
   - Full-integer INT8 quantization (`har_full_integer_int8.tflite`) calibrated on up to 200 training vectors
5. **Benchmarking & Reporting:** Verifies input/output tensor dtypes, evaluates test accuracy, file size (KB), storage reduction (%), and average per-window inference latency.

## Possible / Expected Outcomes
*(Note: The notebook has not yet been executed with uploaded ZIP files in Colab; outcomes below reflect what the pipeline produces when run.)*
- **Activity Separation:** `Walking` exhibits the highest magnitude variance/RMS, `Sit-ups` shows moderate periodic variation, and `Idle` stays near zero linear acceleration, enabling high multi-class separability from just 3 features.
- **Quantization Trade-off:** `har_full_integer_int8.tflite` is expected to achieve the smallest footprint (with `int8` input/output tensors verified by the interpreter) while retaining near-baseline accuracy.
- **Generated Artifacts:** `har_quantization_benchmark.csv`, `har_quantization_report.txt`, and `har_tflite_models.zip`.
