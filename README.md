# TinyML on a microcontroller: keyword spotting and gesture recognition on Arduino Nano 33 BLE Sense

![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![TFLite Micro](https://img.shields.io/badge/TensorFlow%20Lite-Micro-FF6F00?logo=tensorflow&logoColor=white)
![Edge Impulse](https://img.shields.io/badge/Edge%20Impulse-3B47C2)
![Arduino](https://img.shields.io/badge/Arduino-C%2B%2B-00979D?logo=arduino&logoColor=white)
![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)

Two neural networks trained, compressed and deployed on an **nRF52840 microcontroller (64 MHz Cortex-M4, 256 KB RAM, 1 MB flash)**,
with no cloud, no OS and no floating-point inference:

1. **Keyword spotting:** recognises the spoken words *"Accra"* and *"Las Vegas"* from the on-board microphone, in real time.
2. **Gesture recognition:** classifies rock / paper / scissors from an OV7670 camera, using a CNN that int8
   quantization made 4× smaller.

> Final project for *Edge Computing for Machine Learning* at Åbo Akademi University (2025), by a team of two.
> Full write-up: [project report (PDF)](docs/EdgeML25-project-report.pdf).

## Results

| | Keyword spotting | Gesture recognition |
|---|---|---|
| Input | 2.5 s audio window, on-board PDM microphone | 176×144 camera frame → 32×32 grayscale |
| Model | MFCC features + 1D CNN (Edge Impulse) | 3-layer CNN (Keras) → TFLite Micro |
| Accuracy | **96.6 %** validation · **90.1 %** test (int8) | **90.3 %** test (full int8), baseline float 89.8 % |
| Model footprint | 14.5 KB RAM · 50.4 KB flash | **17.1 KB** (from 69.9 KB float) · 16 KB tensor arena |
| Latency on device | 176 ms feature extraction + **15 ms** inference | - |
| Data | 5 min 14 s of audio we collected ourselves | TFDS `rock_paper_scissors` (2,520 images, 90/10 train/val split) |

<p align="center">
  <img src="docs/images/rps-capture-pipeline.png" width="760" alt="Camera frame, the 32x32 grayscale image the model sees, and the on-device prediction">
  <br><em>Gesture pipeline on the device: camera frame → 32×32 grayscale input → int8 inference (Paper: 171/255).</em>
</p>

## 1. Keyword spotting with Edge Impulse

**Pipeline:** data collection → MFCC → 1D CNN → int8 quantization → EON-compiled Arduino library → continuous on-device inference.

- **Building the dataset ourselves.** We recorded our own voices at different speeds and pitches, added 80
  text-to-speech samples (Google TTS and TTSMaker) for speaker variety, and recorded a *Noise* class
  (silence, classroom, gibberish). The train/test split was done **by hand**, so every source (our voices, each TTS engine, each noise type)
  appears in both sets.
- **Features:** 13 MFCC coefficients, 20 ms frames, 32 mel filters, 256-point FFT. The feature explorer was used
  to find mislabelled or untrimmed clips, which we re-labelled or dropped.
- **Training:** 100 epochs, lr 0.001, batch 32, with *add noise* (high) and *mask time bands* (low) augmentation.
- **The window size mattered more than the model.** With a 1 s window, test accuracy was only **68.2 %**. The phrase
  "What is the weather in Las Vegas" doesn't fit in one second. Moving to a 2.5 s window, plus further tuning,
  brought it to **90 %**.
- **Deployment detail:** we initialised the microphone with `PDM.begin(1, 16000)` so its sample rate matches
  the 16 kHz training audio.

<p align="center">
  <img src="docs/images/kws-live-predictions.png" width="620" alt="Serial monitor showing live keyword predictions">
</p>

## 2. Gesture recognition with TensorFlow Lite Micro

**Pipeline:** Keras CNN → pruning experiments → post-training quantization → `.tflite` → C array (`xxd -i`) → Arduino sketch with camera capture.

**Pruning** (`PolynomialDecay` schedule, `tensorflow_model_optimization`):

| Pruned layers | Sparsity 0.3 | 0.5 | 0.8 |
|---|---|---|---|
| Whole model | 0.914 | 0.909 | 0.893 |
| Conv layers only | 0.911 | 0.914 | 0.903 |

**Post-training quantization:**

| Method | Test acc. | Size | Runs on integer-only hardware? |
|---|---|---|---|
| Float baseline | 0.898 | 69.9 KB | - |
| Dynamic range | 0.911 | 15.5 KB | ✗ (activations stay float) |
| Int8, float I/O | 0.903 | 17.1 KB | partially |
| **Full int8 (uint8 I/O)** | **0.903** | **17.1 KB** | ✓ **deployed** |

We deployed **full integer** quantization even though dynamic range scored slightly higher: dynamic range keeps
activations in float, while full int8 runs the whole graph, including input and output, in integer arithmetic.
That is the format optimised MCU kernels (CMSIS-NN) and integer-only NPUs expect, and it avoids converting
camera bytes to float on the device.

**On the device** ([`rock_paper.ino`](gesture-recognition/rock_paper/rock_paper.ino)): on a `c` keypress the
sketch captures a QCIF RGB565 frame, converts it to grayscale, downsamples it to 32×32, writes it straight into
the uint8 input tensor and runs inference in a 16 KB tensor arena. For debugging, it also streams the
processed frame over serial so we could view in the notebook exactly what the model saw.

### What I'd do next

- **Shrink the model further with pruning.** Unstructured pruning zeroes weights but doesn't shrink a dense `.h5`
  or `.tflite` file (both stayed 69.9 KB). The 4× reduction came from quantization. To also get the size benefit
  of pruning: strip the pruning wrappers, quantize the *pruned* model, and compress (or use structured pruning).
- **Make on-device preprocessing match training.** Training used `tf.image.resize` (bilinear) on the whole
  image; the sketch uses stride sampling, which crops the frame to 160×128. Matching the resize method and
  aspect ratio would reduce the train/serve skew.
- **Close the domain gap.** The training set is rendered hands on a white background. Fine-tuning on a few hundred
  OV7670 captures would help more than any further architecture change.

## Repository layout

```
keyword-spotting/
  nano_ble33_sense_microphone_continuous/   Continuous-inference sketch (Edge Impulse SDK)
gesture-recognition/
  train_prune_quantize.ipynb                Training, pruning and quantization experiments (Colab)
  model_full_int_quant.tflite               Deployed int8 model
  rock_paper/                               Arduino sketch + model.h (model as C array) + image.h (test image)
  tools/convert_image_to_uint.py            PNG → 32×32 uint8 C array, for testing without the camera
docs/                                       Project report and figures
```

## Running it

**Hardware:** Arduino Nano 33 BLE Sense; OV7670 camera wired as in the
[Arduino_OV767X](https://github.com/arduino-libraries/Arduino_OV767X) docs (D0–D7, PCLK, XCLK, VSYNC, HREF).

**Keyword spotting:** open the public [Edge Impulse project](https://studio.edgeimpulse.com/public/653225/live),
clone it, choose *Deployment → Arduino library*, add the ZIP in the Arduino IDE (*Sketch → Include Library →
Add .ZIP Library*), then upload the sketch in `keyword-spotting/`.

**Gesture recognition:** install `Arduino_TensorFlowLite` and `Arduino_OV767X`, upload `gesture-recognition/rock_paper/`,
open the serial monitor at 9600 baud and send `c` to capture and classify. To regenerate the model header:

```bash
xxd -i model_full_int_quant.tflite > rock_paper/model.h   # then rename the array to `model`
```

<details>
<summary>Troubleshooting: "No device found on ttyACM0" on Ubuntu</summary>

- Double-tap RESET to enter the bootloader, then pick the port again.
- `sudo usermod -a -G dialout $USER` and log in again.
- `sudo systemctl stop ModemManager`: it grabs new serial devices and interrupts uploads.
</details>

## Team

Alexis Gbeckor-Kove · **Thanh Phuc Tran**
