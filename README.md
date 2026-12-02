# TinyML on Arduino Nano 33 BLE Sense

![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![TFLite Micro](https://img.shields.io/badge/TensorFlow%20Lite-Micro-FF6F00?logo=tensorflow&logoColor=white)
![Edge Impulse](https://img.shields.io/badge/Edge%20Impulse-3B47C2)
![Arduino](https://img.shields.io/badge/Arduino-C%2B%2B-00979D?logo=arduino&logoColor=white)
![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)

This is our final project for the Edge Computing for Machine Learning course at Åbo Akademi University in 2025.
I did it together with Alexis Gbeckor-Kove. We trained two small neural networks and ran them on an Arduino
Nano 33 BLE Sense:

1. A keyword spotting model that listens through the board's microphone and recognises "Accra" and "Las Vegas".
2. An image classifier that recognises rock, paper and scissors from an OV7670 camera.

The full report is in [docs/EdgeML25-project-report.pdf](docs/EdgeML25-project-report.pdf).

## Results

| | Keyword spotting | Rock, paper, scissors |
|---|---|---|
| Input | 2.5 s of audio from the microphone | Camera image shrunk to 32×32 grayscale |
| Model | MFCC features and a 1D CNN, made in Edge Impulse | Small CNN in Keras, run with TensorFlow Lite Micro |
| Accuracy | 96.6% validation, 90.1% test (int8) | 90.3% test (int8), 89.8% before quantization |
| Size | 14.5 KB RAM and 50.4 KB flash | 17.1 KB, down from 69.9 KB |
| Time on the board | About 176 ms for the features and 15 ms for the model | |

<p align="center">
  <img src="docs/images/rps-capture-pipeline.png" width="760" alt="Camera picture, the 32x32 grayscale image the model gets, and the prediction on the board">
  <br><em>The camera picture, the 32×32 image the model gets, and the prediction printed by the board.</em>
</p>

## Keyword spotting

We built this model in Edge Impulse. We recorded ourselves saying "What is the weather in Accra" and "What is the
weather in Las Vegas" at different speeds and pitches, and added 80 clips made with Google Text-to-Speech and
TTSMaker. For the noise class we recorded silence, a classroom and some gibberish. In total we had about 5 minutes
of audio. We split the data into train and test by hand so that every source was in both sets.

The model uses MFCC features (13 coefficients, 20 ms frames and 32 filters) and a 1D CNN. We trained it for 100
epochs with noise and time masking as augmentation, and used the int8 version on the board. We also used the
feature explorer in Edge Impulse to find clips that were labelled wrong or had too much silence, and fixed or
removed them.

Our first version used a 1 second window and only got 68.2% test accuracy, because the sentence is longer than a
second. We changed the window to 2.5 seconds, kept tuning, and ended up at 90.1% test accuracy with the int8 model.

On the board we set the microphone to 16 kHz with `PDM.begin(1, 16000)` to match the training audio. This is what the
board printed while we were testing it:

<p align="center">
  <img src="docs/images/kws-live-predictions.png" width="620" alt="Serial monitor showing the predictions from the board">
</p>

## Rock, paper, scissors

We trained a small CNN in Keras on the `rock_paper_scissors` dataset from TensorFlow Datasets, with the images
resized to 32×32 grayscale. It got 89.8% test accuracy and was 69.9 KB. Then we tried to make it smaller.

First we tried pruning with a PolynomialDecay schedule, on the whole model and on the conv layers only:

| Pruned layers | Sparsity 0.3 | 0.5 | 0.8 |
|---|---|---|---|
| Whole model | 0.914 | 0.909 | 0.893 |
| Conv layers only | 0.911 | 0.914 | 0.903 |

Then we tried three kinds of post-training quantization:

| Method | Test accuracy | Size |
|---|---|---|
| Original float model | 0.898 | 69.9 KB |
| Dynamic range | 0.911 | 15.5 KB |
| Int8 with float input and output | 0.903 | 17.1 KB |
| Full int8 | 0.903 | 17.1 KB |

We used full int8 on the board. Dynamic range scored a bit higher, but it keeps the activations in float. With full
int8 the whole model runs on integers, including the input and output, so the camera pixels can go straight into
the model as uint8.

The [Arduino sketch](gesture-recognition/rock_paper/rock_paper.ino) waits for you to send `c` in the serial
monitor. Then it takes a picture, converts it to grayscale, shrinks it to 32×32 and runs the model. It also prints
the image over serial, which we used in the notebook to check what the model was actually seeing.

### What we would improve

- Pruning didn't make the saved model smaller, because the pruned weights are still stored as zeros, so the size
  reduction came from quantization. We also noticed that the deployed model was quantized from the original model.
  Next time we would quantize the pruned model and compress it.
- The sketch shrinks the image by picking every 5th pixel across and every 4th pixel down, which also crops it to
  160×128. In training we used `tf.image.resize` on the whole image. Using the same resize method on the board
  should make the predictions more reliable.
- The training images are rendered hands on a white background, and they look quite different from our camera
  pictures. Adding some of our own camera pictures to the training data would probably help a lot.

## Repo layout

```
keyword-spotting/
  nano_ble33_sense_microphone_continuous/   Sketch that runs the Edge Impulse model on the microphone
gesture-recognition/
  train_prune_quantize.ipynb                Training, pruning and quantization (Colab)
  model_full_int_quant.tflite               The int8 model we used
  rock_paper/                               Arduino sketch, model.h (the model as a C array) and image.h (a test image)
  tools/convert_image_to_uint.py            Turns a PNG into a 32×32 C array for testing without the camera
docs/                                       Report and images
```

## Running it

You need an Arduino Nano 33 BLE Sense and, for the second project, an OV7670 camera wired as shown in the
[Arduino_OV767X](https://github.com/arduino-libraries/Arduino_OV767X) docs.

For keyword spotting, open our public [Edge Impulse project](https://studio.edgeimpulse.com/public/653225/live),
clone it and export it as an Arduino library. Add the ZIP in the Arduino IDE with Sketch → Include Library →
Add .ZIP Library, then upload the sketch in `keyword-spotting/`.

For rock, paper, scissors, install the `Arduino_TensorFlowLite` and `Arduino_OV767X` libraries, upload
`gesture-recognition/rock_paper/`, open the serial monitor at 9600 baud and send `c`. If you retrain the model, you
can make a new header with:

```bash
xxd -i model_full_int_quant.tflite > rock_paper/model.h   # then rename the array to `model`
```

<details>
<summary>If you get "No device found on ttyACM0" on Ubuntu</summary>

- Press RESET twice to enter the bootloader, then select the port again.
- Run `sudo usermod -a -G dialout $USER` and log in again.
- Run `sudo systemctl stop ModemManager`, because it can grab the serial port during upload.
</details>

## Team

Alexis Gbeckor-Kove · Thanh Phuc Tran
