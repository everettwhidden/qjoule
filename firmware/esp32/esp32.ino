#include <vector>
#include "layers.h"
#include "weights.h"

void loop() {

}

void setup() {
  Serial.begin(115200);
  delay(1000);

  const int pin = 25;
  pinMode(pin, OUTPUT);
  
  const int n_in = 784;
  const int n_hidden = 64;
  const int n_out = 10;

  // float 32
  std::vector<float> y(n_hidden, 0);
  std::vector<float> y2(n_out, 0);
  delay(2000);
  digitalWrite(pin, HIGH);
  unsigned long start = micros();

  for (int i = 0; i < 1000; i++) {
    linear(W1, test_x, b1, y.data(), n_in, n_hidden);
    relu(y);
    linear(W2, y.data(), b2, y2.data(), n_hidden, n_out);
  }

  unsigned long end = micros();
  digitalWrite(pin, LOW);
  const float time_per_run = (end - start) / 1000.0;

  Serial.println("float32: esp32 vs pytorch");
  Serial.printf("float32: %.2f us per run\n", time_per_run);
  for (int i = 0; i < 10; i++) {
    Serial.printf("%d: %.4f %.4f\n", i, y2[i], test_y[i]);
  }
  delay(2000);

  // int4 weights
  std::vector<float> y_4bit(n_hidden, 0);
  std::vector<float> y2_4bit(n_out, 0);
  digitalWrite(pin, HIGH);
  unsigned long start_int4 = micros();
  
  for (int i = 0; i < 1000; i++) {
    linear_4bit(W1_4bit, W1_4bit_s, test_x, b1, y_4bit.data(), n_in, n_hidden);
    relu(y_4bit);
    linear_4bit(W2_4bit, W2_4bit_s, y_4bit.data(), b2, y2_4bit.data(), n_hidden, n_out);
  }

  unsigned long end_int4 = micros();
  digitalWrite(pin, LOW);
  const float time_per_run_int4 = (end_int4 - start_int4) / 1000.0;

  Serial.println("int4 weights: esp32 vs pytorch");
  Serial.printf("int4: %.2f us per run\n", time_per_run_int4);
  for (int i = 0; i < 10; i++) {
    Serial.printf("%d: %.4f %.4f\n", i, y2_4bit[i], test_y_4bit[i]);
  }
  delay(2000);

}