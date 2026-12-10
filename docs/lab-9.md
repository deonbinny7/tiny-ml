# Lab 9 — Independent Visual Wake Words Person Detection on ESP32

**Source file:** [`lab 9.ipynb`](../lab%209.ipynb)  
**Git Branch:** `lab-9`

## What This Lab Is About
This lab implements a **standalone, microcontroller-first Visual Wake Words system** from scratch (independent of Lab 7's MobileNetV2) and deploys it onto a physical **ESP32** using **TensorFlow Lite Micro**, paired with a live laptop webcam client over high-speed USB serial.

### Pipeline & Workflow
1. **Grayscale COCO 2017 Dataset:** Labels COCO 2017 validation images using the `0.5%` person bounding-box area rule (`800` per class, `70:15:15` split) and decodes inputs as **96 × 96 × 1 grayscale**.
2. **Compact CNN from Scratch:** `Rescaling(1/255) -> Conv2D(8, 3×3, s=2) -> 3 × [DepthwiseConv2D(3×3, s=2) + Pointwise Conv2D(16/24/32)] -> GlobalAveragePooling2D -> Dropout(0.2) -> Dense(2, Softmax)` — intentionally sized to fit within ESP32 SRAM constraints.
3. **Full INT8 Quantization & C-Array Export:** Converts to `vww_lab9_grayscale_int8.tflite` and generates `model_data.h` / `model_data.cpp`.
4. **ESP32 Firmware (`VWW_Lab9_ESP32.ino`):** Allocates a `180 KiB` tensor arena (`kArenaSize = 180 * 1024`), registers only the 8 required TFLite Micro ops, listens at `921600` baud for `"VWW1"` + `9,216` INT8 grayscale pixels, toggles `GPIO 2` LED on detection, and replies with `'R' + float32 score + uint8 decision`.
5. **Laptop Client & 10-Scene Evaluation:** Generates `vww_lab9_webcam.py` (OpenCV + PySerial) to stream webcam frames and display live predictions and round-trip latency, plus a 10-scene physical evaluation worksheet (near, far, partial, empty, photo, low light, multiple people, seated, chair, poster).

## Possible / Expected Outcomes
*(Note: Training and INT8 export run in Colab GPU; physical inference runs on the ESP32 + laptop webcam client.)*
- **On-Device Execution:** Demonstrates end-to-end quantized CNN inference on an ESP32 without needing PSRAM-heavy MobileNetV2 backbones.
- **Physical Failure Analysis:** The 10-scene evaluation highlights real-world embedded vision trade-offs—such as `96 × 96` grayscale resolution limits for far/partial people, sensitivity to low lighting/blur, and false positives on printed person posters.
