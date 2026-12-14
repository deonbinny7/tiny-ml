# Tiny Machine Learning Lab Works (`MAI524B-5`)

A complete collection of **TinyML, Edge AI, and Embedded IoT** laboratory experiments from **Tiny Machine Learning (`MAI524B-5`)** — Dept. of Computer Science, CHRIST (Deemed to be University) (2026).

This repository spans the full TinyML lifecycle—from **smartphone IMU data collection (`phyphox`)** and **model quantization (PTQ, Float16, Dynamic Range, QAT)** to **audio Keyword Spotting (KWS)**, **Edge Impulse validation**, **Visual Wake Words (VWW)**, and **live ESP32 TensorFlow Lite Micro deployment** over USB serial.

> **Branching Structure:** Each lab was developed and pushed on its own dedicated branch (`lab-1-2` through `lab-9`) and merged cleanly into `main`.

---

## Lab Index & Outcomes Overview

| Lab | Title | File | Branch | Domain & Model | Observed / Possible Outcome | Notes |
|---|---|---|---|---|---|---|
| **Lab 1 & 2** | Real-Time Rotational Dynamics & Edge-AI Payload Safety System | [`lab 1 and 2.pdf`](lab%201%20and%202.pdf) | `lab-1-2` | Gyroscope (`phyphox`) · LR / DT / Tiny NN (`24→16→8→1`) | **Observed:** `93.75%` acc, `1.00` recall, `0.8571` F1; INT8 TFLite `3.48 KB` + `model_int8.h` | [Notes](docs/lab-1-2.md) |
| **Lab 3** | Multi-Class Human Activity Recognition & Model Quantization | [`lab 3.ipynb`](lab%203.ipynb) | `lab-3` | Linear Accel (`phyphox`) · MLP (`3→16→8→3`) | **Expected:** Benchmarks Float32, Dynamic Range, Float16 & Full INT8 size, accuracy & latency | [Notes](docs/lab-3.md) |
| **Lab 4** | Quantization-Aware Training (QAT) vs. Post-Training Quantization (PTQ) | [`lab 4.ipynb`](lab%204.ipynb) | `lab-4` | Accelerometer (`phyphox`) · MLP (`3→64→32→3`) + `tfmot` | **Observed:** `100.0%` acc across all 3; QAT INT8 `5.41 KB` (`53.2%` reduction) vs PTQ `7.37 KB` | [Notes](docs/lab-4.md) |
| **Lab 5 & 6A** | "Shout STOP!" Keyword Spotting for Voice Emergency Stop | [`lab 5.ipynb`](lab%205.ipynb) | `lab-5-6a` | Audio (`16 kHz`, `49×10` MFCC) · DS-CNN | **Expected:** Full INT8 `kws_int8.tflite` `< 100 KB` (`< 1%` drop) + miss vs. false-alarm sweep | [Notes](docs/lab-5.md) |
| **Lab 6B** | Teach Your Phone to Hear "Stop" (`belt_kws_stop`) | [`lab 6 activity.pdf`](lab%206%20activity.pdf) | `lab-6b` | Edge Impulse Studio · MFCC + NN Classifier | **Observed:** `92.81%` test accuracy, `0.99` ROC AUC, `0.94` weighted F1 (`NOISE`/`STOP`/`UNKNOWN`) | [Notes](docs/lab-6.md) |
| **Lab 7** | Visual Wake Words using Transfer Learning | [`lab 7.ipynb`](lab%207.ipynb) | `lab-7` | COCO 2017 (`96×96×3`) · MobileNetV2 (`α=0.35`) | **Expected:** Full INT8 `vww_int8.tflite` (`< 1 MB` target), `≥ 95%` recall threshold + 5-photo test | [Notes](docs/lab-7.md) |
| **Lab 8** | Voice-Controlled LED on ESP32 (Log-Mel KWS) | [`lab 8 activity.pdf`](lab%208%20activity.pdf) | `lab-8` | Log-Mel CNN (`silence`/`unknown`/`on`/`off`) · ESP32 | **Expected:** On-device INT8 ESP32 LED switching via serial mic stream; threshold (`0.70` vs `0.90`) & distance (`30 cm` / `1 m`) study | [Notes](docs/lab-8.md) |
| **Lab 9** | Independent Visual Wake Words Person Detection on ESP32 | [`lab 9.ipynb`](lab%209.ipynb) | `lab-9` | COCO 2017 (`96×96×1` gray) · Scratch DS-CNN · ESP32 | **Expected:** `vww_lab9_grayscale_int8.tflite`, TFLite Micro sketch (`180 KiB` arena), OpenCV webcam serial client + 10-scene test | [Notes](docs/lab-9.md) |

---

## Detailed Lab Breakdown

### Lab 1 & 2 — Real-Time Rotational Dynamics & Edge-AI Payload Safety System
- **What it is:** Uses a smartphone gyroscope (`phyphox`, `5,334` samples at `99.68 Hz`) on a rotating platform to predict whether an unanchored robot payload stays `SAFE` (`0`) or suffers a `FALL` (`1`). Applies a 4th-order `10 Hz` Butterworth low-pass filter, `1 s` windows (`50%` overlap → `105` windows), extracts `24` statistical features, labels using the 80th percentile of `mag_rms` (`1.6045 rad/s`), and compares Logistic Regression, Decision Tree, and a `545`-parameter Tiny Neural Network.
- **Outcome:** Tiny NN achieved **`93.75%` accuracy**, **`0.7500` precision**, **`1.0000` recall** (0 missed falls), and **`0.8571` F1** on the test split. Full INT8 quantization shrank the model from `4.14 KB` (Float32) to **`3.48 KB`** with zero metric loss, exported to `model_int8.h`.

### Lab 3 — Multi-Class Human Activity Recognition & Model Quantization
- **What it is:** Classifies **Idle**, **Walking**, and **Sit-ups** from `phyphox` Linear Acceleration (`X/Y/Z`) ZIP exports using non-overlapping `100`-sample (`1 s`) windows, `3` magnitude features (`mean`, `std`, `rms`), and an MLP (`3 → 16 → 8 → 3`) with an embedded `Normalization` layer.
- **Possible Outcome:** Benchmarks **Float32**, **Dynamic Range**, **Float16**, and **Full Integer INT8** TFLite models on file size, storage reduction, test accuracy, and interpreter latency, exporting `har_quantization_benchmark.csv`, `har_quantization_report.txt`, and `har_tflite_models.zip`.

### Lab 4 — Quantization-Aware Training (QAT) vs. Post-Training Quantization (PTQ)
- **What it is:** Trains a baseline `3 → 64 → 32 → 3` HAR MLP (`2,435` params) on `333` overlapping `1 s` accelerometer windows (`Idle`, `Walking`, `Sit-ups`), then compares **PTQ INT8** against **QAT INT8** (`tfmot.quantization.keras.quantize_model`) fine-tuned for `20` epochs.
- **Outcome:** All three variants achieved **`100.0%` test accuracy** (`Baseline Float32`: `11.57 KB`, `1.89 µs/window`; `PTQ INT8`: `7.37 KB` / `36.3%` reduction, `1.36 µs/window`; `QAT INT8`: **`5.41 KB` / `53.2%` reduction**, `1.27 µs/window`). QAT is smaller than PTQ because it uses per-tensor rather than per-channel quantization, and is exported as `models/har_qat_int8.h` (`5,544` bytes).

### Lab 5 & 6A — "Shout STOP!" Keyword Spotting (KWS)
- **What it is:** Trains a **Depthwise-Separable CNN (`ds_cnn_kws`)** on `mini_speech_commands` (`16 kHz`, `1 s` audio) to detect **`stop`** vs. **`_unknown_`** vs. synthesized factory **`_silence_`** noise, using speaker-wise `80/10/10` splits, `49 × 10` MFCC features, and on-the-fly `±100 ms` time-shift + `5–20 dB` SNR noise augmentation.
- **Possible Outcome:** Produces `kws_int8.tflite` (`< 100 KB` target, `< 1%` accuracy drop vs. float32), `kws_config.json`, and a safety threshold sweep (`P(stop)` `0.1–0.9`) illustrating the trade-off between missed emergency stops and false alarms.

### Lab 6B — Teach Your Phone to Hear "Stop" (`belt_kws_stop` on Edge Impulse)
- **What it is:** Validates the conveyor-belt voice emergency stop impulse (`MFCC → Neural Network Classifier`) in **Edge Impulse Studio** across `NOISE`, `STOP`, and `UNKNOWN`.
- **Outcome:** Achieved **`92.81%` test accuracy**, **`0.99` ROC AUC**, and **`0.94` weighted F1** (`NOISE`: `95.5%`, `STOP`: `82.6%`, `UNKNOWN`: `93.8%`).

### Lab 7 — Visual Wake Words (VWW) using Transfer Learning
- **What it is:** Binary `person` vs. `no_person` classification on a balanced **COCO 2017** subset (`800` images/class, labeled using the `≥ 0.5%` person bounding-box area rule) resized to `96 × 96 × 3` RGB, using two-stage transfer learning on **MobileNetV2 (`α = 0.35`)**.
- **Possible Outcome:** Exports full-INT8 `vww_int8.tflite` (`< 1 MB` target), tests `5` live smartphone photos, and tunes a validation threshold achieving `≥ 95%` person recall in `vww_metadata.json`.

### Lab 8 — Voice-Controlled LED on ESP32 (Log-Mel KWS over USB Serial)
- **What it is:** Submitted ESP32 hardware activity (`lab 8 activity.pdf`) running a 4-class **log-mel spectrogram CNN** (`silence`, `unknown`, `on`, `off`) quantized to INT8 (`model_data.h` + `kws_esp32.ino`), fed live microphone features from `laptop_kws.py` (`kws_meta.json`) over serial to toggle the ESP32 on-board LED using confidence thresholding (`0.70` vs. `0.90`) and cooldowns.
- **Possible Outcome:** Demonstrates reliable on-device LED switching for `"on"`/`"off"`, quantifies `arena_used` on ESP32, and evaluates robustness across unseen words and `30 cm` vs. `1 m` phone playback distances.

### Lab 9 — Independent Visual Wake Words Person Detection on ESP32
- **What it is:** Standalone, microcontroller-first VWW pipeline trained from scratch on **96 × 96 × 1 grayscale** COCO 2017 images (independent of Lab 7) using a compact depthwise-separable CNN, quantized to full INT8, and deployed to an **ESP32** running **TensorFlow Lite Micro** (`180 KiB` tensor arena, `921600` baud) paired with an OpenCV/PySerial webcam client (`vww_lab9_webcam.py`).
- **Possible Outcome:** Generates `vww_lab9_grayscale_int8.tflite`, `model_data.h` / `model_data.cpp`, `VWW_Lab9_ESP32.ino`, and `vww_lab9_webcam.py`, enabling real-time ESP32 inference with LED feedback and round-trip latency measurements across a 10-scene evaluation worksheet.

---

## Repository Structure

```text
tiny-ml/
├── README.md
├── .gitignore
├── lab 1 and 2.pdf          # Lab 1 & 2 full report (Payload Safety System)
├── lab 3.ipynb              # Lab 3 (Multi-Class HAR & 4x TFLite Quantization)
├── lab 4.ipynb              # Lab 4 (QAT vs PTQ HAR + C header export)
├── lab 5.ipynb              # Lab 5 & 6A (Shout STOP! KWS DS-CNN)
├── lab 6 activity.pdf       # Lab 6B (Edge Impulse belt_kws_stop validation)
├── lab 7.ipynb              # Lab 7 (VWW MobileNetV2 Transfer Learning)
├── lab 8 activity.pdf       # Lab 8 (ESP32 Voice-Controlled LED hardware demo)
├── lab 9.ipynb              # Lab 9 (Standalone Grayscale VWW on ESP32)
└── docs/                    # Per-lab summaries and outcome notes
    ├── lab-1-2.md
    ├── lab-3.md
    ├── lab-4.md
    ├── lab-5.md
    ├── lab-6.md
    ├── lab-7.md
    ├── lab-8.md
    └── lab-9.md
```

### Git Branches
- `main` — Merged repository containing all labs, per-lab notes, and this `README.md`.
- `lab-1-2` — Lab 1 & 2 (`lab 1 and 2.pdf`, `docs/lab-1-2.md`)
- `lab-3` — Lab 3 (`lab 3.ipynb`, `docs/lab-3.md`)
- `lab-4` — Lab 4 (`lab 4.ipynb`, `docs/lab-4.md`)
- `lab-5-6a` — Lab 5 & 6A (`lab 5.ipynb`, `docs/lab-5.md`)
- `lab-6b` — Lab 6B (`lab 6 activity.pdf`, `docs/lab-6.md`)
- `lab-7` — Lab 7 (`lab 7.ipynb`, `docs/lab-7.md`)
- `lab-8` — Lab 8 (`lab 8 activity.pdf`, `docs/lab-8.md`)
- `lab-9` — Lab 9 (`lab 9.ipynb`, `docs/lab-9.md`)

---

## Tech Stack & Tools
- **ML & Quantization:** Python, TensorFlow / Keras, TensorFlow Lite, TensorFlow Model Optimization Toolkit (`tfmot`), scikit-learn, SciPy, NumPy, Pandas, Matplotlib, Seaborn
- **Data & Edge Platforms:** `phyphox` (Smartphone IMU), Google Speech Commands & Mini Speech Commands, COCO 2017, Edge Impulse Studio
- **Embedded & Host Integration:** ESP32 / Arduino IDE, TensorFlow Lite Micro (`tflite-micro`), OpenCV (`cv2`), PySerial

## Running the Notebooks
1. **Colab / Jupyter (`lab 3.ipynb`, `lab 4.ipynb`, `lab 5.ipynb`, `lab 7.ipynb`, `lab 9.ipynb`):** Open in Google Colab (select a **T4 GPU** runtime for `lab 5.ipynb`, `lab 7.ipynb`, and `lab 9.ipynb`).
2. **Sensor Data (`lab 3.ipynb`, `lab 4.ipynb`):** Upload your `phyphox` recordings (ZIP/CSV) when prompted.
3. **ESP32 Deployment (`lab 8`, `lab 9.ipynb`):** Flash the generated `.ino`, `model_data.h`, and `model_data.cpp` using the Arduino IDE with a compatible TensorFlow Lite Micro library, close the Serial Monitor, and run the Python host serial client (`pip install opencv-python pyserial numpy`).
