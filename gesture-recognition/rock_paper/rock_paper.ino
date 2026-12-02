#include <Arduino.h>
#include <Arduino_OV767X.h>

#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model.h"

// TensorFlow Lite globals
tflite::AllOpsResolver tflOpsResolver;
const tflite::Model* tflModel = nullptr;
tflite::MicroInterpreter* tflInterpreter = nullptr;
TfLiteTensor* tflInputTensor = nullptr;
TfLiteTensor* tflOutputTensor = nullptr;

constexpr int tensorArenaSize = 16 * 1024;
byte tensorArena[tensorArenaSize] __attribute__((aligned(16)));

unsigned short cameraPixels[176 * 144]; // Original camera frame

void setup() {
  Serial.begin(9600);
  while (!Serial);
  Serial.println("Starting Camera + TensorFlow");

  // Initialize camera
  if (!Camera.begin(QCIF, RGB565, 1)) {
    Serial.println("Camera init failed!");
    while (1);
  }

  // TensorFlow Lite setup
  tflModel = tflite::GetModel(model);
  if (tflModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    while (1);
  }

  tflInterpreter = new tflite::MicroInterpreter(tflModel, tflOpsResolver, tensorArena, tensorArenaSize);
  if (tflInterpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed!");
    while (1);
  }

  tflInputTensor = tflInterpreter->input(0);
  tflOutputTensor = tflInterpreter->output(0);

  Serial.println("Setup complete. Send 'c' to capture and classify.");
}

void loop() {
  if (Serial.read() == 'c') {
    Serial.println("Capturing frame...");

    Camera.readFrame(cameraPixels);

    int camW = Camera.width();   // 176
    int camH = Camera.height();  // 144
    int targetW = 32;
    int targetH = 32;

    if (tflInputTensor->bytes != (targetW * targetH)) {
      Serial.println("Error: Input tensor size mismatch!");
      return;
    }

    // Convert entire image to grayscale first
    uint8_t fullGray[176 * 144];

    for (int y = 0; y < camH; y++) {
      for (int x = 0; x < camW; x++) {
        int index = y * camW + x;
        uint16_t pixel = cameraPixels[index];

        uint8_t r = (pixel >> 11) & 0x1F;
        uint8_t g = (pixel >> 5) & 0x3F;
        uint8_t b = pixel & 0x1F;

        uint8_t gray = ((r << 3) + (g << 2) + (b << 3)) / 3;
        fullGray[index] = gray;
      }
    }

    // Downscale the grayscale image
    for (int y = 0; y < targetH; y++) {
      for (int x = 0; x < targetW; x++) {
        int srcX = x * (camW / targetW);
        int srcY = y * (camH / targetH);
        int srcIndex = srcY * camW + srcX;

        tflInputTensor->data.uint8[y * targetW + x] = fullGray[srcIndex];
        Serial.print(fullGray[srcIndex]);
        Serial.print("-");
      }
    }
    Serial.println(" ");


    int numPixels = Camera.width() * Camera.height();

    for (int i = 0; i < numPixels; i++) {
      unsigned short p = fullGray[i];

      if (p < 0x1000) {
        Serial.print('0');
      }

      if (p < 0x0100) {
        Serial.print('0');
      }

      if (p < 0x0010) {
        Serial.print('0');
      }

      Serial.print(p, HEX);
    }
    Serial.println(" ");

    // Run inference
    if (tflInterpreter->Invoke() != kTfLiteOk) {
      Serial.println("Model invocation failed!");
      return;
    }

    // Print output
    int outputSize = 1;
    for (int i = 0; i < tflOutputTensor->dims->size; i++) {
      outputSize *= tflOutputTensor->dims->data[i];
    }

       const char* labels[] = {"Rock", "Paper", "Scissors"};

    Serial.println("Inference Results:");
    for (int i = 0; i < outputSize; i++) {
      Serial.print("  ");
      Serial.print(labels[i]);
      Serial.print(": ");
      Serial.print(tflOutputTensor->data.uint8[i]);
      Serial.println("/255");
      }
  }
}
