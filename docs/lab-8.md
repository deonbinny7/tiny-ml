# Lab 8 — Voice-Controlled LED on ESP32 (Log-Mel KWS over USB Serial)

**Source file:** [`lab 8 activity.pdf`](../lab%208%20activity.pdf)  
**Git Branch:** `lab-8`

## What This Lab Is About
This lab builds and demonstrates a **voice-controlled LED system on an ESP32** (`lab 8 activity.pdf` captures the physical ESP32 hardware demo from the submitted lab activity). A small CNN trained on **1-second log-mel spectrograms** detects the spoken keywords **`"on"`** and **`"off"`** (alongside **`silence`** and **`unknown`**), is quantized to full **INT8 TensorFlow Lite**, and runs on-device inference on the ESP32 while a laptop streams audio features over USB serial.

### Aim & Learning Objectives
- Convert 1 second of audio into a **log-mel spectrogram** ("listening to a picture of sound" rather than raw waveform samples).
- Train a compact 4-class CNN (`silence`, `unknown`, `on`, `off`) on the **Google Speech Commands** dataset (`kws_esp32.ipynb`).
- Apply **full INT8 quantization** with a representative dataset and compare float vs. INT8 test accuracy and confusion matrices.
- Export the model as a C byte array (`model_data.h`) and register only the required TFLite Micro operators in `kws_esp32.ino`, recording `arena_used` at startup.
- Stream live microphone features from the laptop (`laptop_kws.py` + `kws_meta.json`) over serial to the ESP32, using a **confidence threshold** and **cooldown** to drive reliable on-board LED switching.

### Lab Tasks & Testing Protocol
1. **Train:** Run `kws_esp32.ipynb`, report float vs. INT8 accuracy and confusion matrix.
2. **Deploy:** Flash `kws_esp32.ino` + `model_data.h` to the ESP32 and record `arena_used`.
3. **Connect & Demonstrate:** Run `laptop_kws.py` with `kws_meta.json`, test `"on"` (`10×`), `"off"` (`10×`), and `5` other words (e.g., `"yes"`, `"stop"`, your name).
4. **Threshold Tuning:** Compare `THRESHOLD = 0.70` vs. `0.90` for false triggers vs. missed commands.
5. **Distance Robustness:** Play recorded `"on"` / `"off"` clips from a phone at **`30 cm`** and **`1 m`** from the laptop microphone.

## Possible / Expected Outcomes
- **On-Device Keyword Switching:** The ESP32 reliably toggles its on-board LED on `"on"` / `"off"` commands while ignoring `silence` and `unknown` words, with minimal accuracy drop from float32 to INT8.
- **Threshold & Distance Trade-offs:** Higher threshold (`0.90`) reduces accidental LED toggles from background/unknown speech at the expense of slightly more missed activations, especially at `1 m` playback distance compared to `30 cm`.
