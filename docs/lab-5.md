# Lab 5 & 6A — "Shout STOP!" Keyword Spotting (KWS) for Voice Emergency Stop

**Source file:** [`lab 5.ipynb`](../lab%205.ipynb)  
**Git Branch:** `lab-5-6a`

## What This Lab Is About
This notebook covers **Lab 5 and Lab 6A**: building an embedded **Keyword Spotting (KWS)** model to detect the emergency command **`"stop"`** against **`_unknown_`** spoken words and **`_silence_`** (synthesized industrial/machine noise), preparing it for Edge Impulse / mobile deployment in **Lab 6B** (`lab 6 activity.pdf`).

### Pipeline & Workflow
1. **Dataset & Speaker-Wise Split:** Uses TensorFlow's `mini_speech_commands` (`16 kHz`, 1-second mono WAV clips) balanced across `stop`, `_unknown_` (sampled across the other 7 words), and synthesized `_silence_` clips (white/pink/brown noise, 50/100/150 Hz hum, and clicks). Splits **by speaker ID** (`80/10/10`) so test voices are completely unseen during training.
2. **MFCC Feature Extraction:** Computes STFT (`30 ms` / `480`-sample window, `20 ms` / `320`-sample hop, `512` FFT) → `40` Mel bins (`20–4000 Hz`) → log → `10` MFCC coefficients (`49 × 10 × 1` input tensor), normalized with training mean/std.
3. **Architecture:** Lightweight **Depthwise-Separable CNN (`ds_cnn_kws`)**: `Conv2D(64, (10,4), stride=(2,2))` + 4 × `[DepthwiseConv2D(3×3) + Pointwise Conv2D(64, 1×1)]` + `GlobalAveragePooling2D` + `Dropout(0.2)` + `Dense(3, Softmax)`.
4. **Noise-Robust Training & Safety Evaluation:** Augments training audio on the fly with `±100 ms` time shifts and `5–20 dB SNR` factory noise (`p=0.8`). Evaluates **miss rate vs. false-alarm rate** across `P(stop)` thresholds (`0.1` to `0.9`), prioritizing low miss rates for safety-critical emergency stops.
5. **INT8 Export:** Converts to `kws_float.tflite` and full-integer `kws_int8.tflite` (200 representative MFCCs) and writes `kws_config.json` for Lab 6.

## Possible / Expected Outcomes
*(Note: Execute the notebook in Colab/GPU to generate run metrics.)*
- **Accuracy & Footprint:** The DS-CNN is designed to fit comfortably under `100 KB` as `kws_int8.tflite` with `< 1%` accuracy drop compared to the float32 model.
- **Safety Operating Point:** Lowering the `P(stop)` decision threshold reduces dangerous misses (failing to halt machinery) at the cost of a controlled increase in false alarms.
