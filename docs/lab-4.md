# Lab 4 — Quantization-Aware Training (QAT) vs. Post-Training Quantization (PTQ)

**Source file:** [`lab 4.ipynb`](../lab%204.ipynb)  
**Git Branch:** `lab-4`

## What This Lab Is About
This lab compares **Post-Training Quantization (PTQ)** against **Quantization-Aware Training (QAT)** on a multi-class HAR task (**Idle**, **Walking**, **Sit-ups**) using phyphox accelerometer data and `tensorflow_model_optimization` (`tfmot`), then exports the QAT INT8 model as a C header for microcontroller firmware.

### Pipeline & Workflow
1. **Data & Preprocessing:** Loads `idle.csv`, `walking.csv`, and `situps.csv` (100 Hz, trimmed 2 s from start/end → `5,600` samples / `56 s` per activity). Cuts 1-s windows (`100` samples) with `50%` overlap (`step=50`) → **333 windows** (`233` train / `50` val / `50` test), extracting `mean`, `std`, and `rms` of acceleration magnitude, scaled with `StandardScaler`.
2. **Path A (Baseline + PTQ):** Trains a float32 MLP (`3 -> 64 -> 32 -> 3`, `2,435` params / `9.51 KB`) and quantizes it to INT8 *after* training using a representative calibration dataset.
3. **Path B (QAT):** Wraps the trained baseline with `tfmot.quantization.keras.quantize_model()` (`2,453` params with fake-quantization nodes), fine-tunes for `20` epochs (`Adam(1e-4)`) so weights adapt to INT8 rounding, and converts to INT8 TFLite.
4. **C Header Export:** Converts the QAT INT8 model into `models/har_qat_int8.h` alongside `FEATURE_MEAN`, `FEATURE_SCALE`, and input/output quantization parameters.

## Observed Outcomes
| Model Variant | Size (KB) | Size Reduction | Test Accuracy | Avg Latency (µs/window) |
|---|---:|---:|---:|---:|
| **Baseline Float32** | `11.57` | `0.0%` | `100.0%` | `1.89` |
| **PTQ INT8** | `7.37` | `36.3%` | `100.0%` | `1.36` |
| **QAT INT8** | `5.41` | `53.2%` | `100.0%` | `1.27` |

- **Key Takeaway:** Both PTQ and QAT preserved `100.0%` accuracy on this cleanly separable dataset, and **QAT INT8** produced the smallest file (`5.41 KB` / `5,544` bytes in `har_qat_int8.h`) because QAT uses per-tensor quantization whereas PTQ stores per-channel scales and zero-points for each neuron.
