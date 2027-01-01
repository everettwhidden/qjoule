#include <vector>
#include "layers.h"
#include "weights.h"

void loop() {

}

void setup() {
  Serial.begin(115200);
  delay(1000);
  
  const int n_in = 784;
  const int n_hidden = 64;
  const int n_out = 10;

  // float 32
  std::vector<float> y(n_hidden, 0);
  std::vector<float> y2(n_out, 0);
  linear(W1, test_x, b1, y.data(), n_in, n_hidden);
  relu(y);
  linear(W2, y.data(), b2, y2.data(), n_hidden, n_out);

  Serial.println("float32: esp32 vs pytorch");
  for (int i = 0; i < 10; i++) {
    Serial.print(i);
    Serial.print(": ");
    Serial.print(y2[i], 4);
    Serial.print("  ");
    Serial.println(test_y[i], 4);
  }

  // int4 weights
  std::vector<float> y_4bit(n_hidden, 0);
  std::vector<float> y2_4bit(n_out, 0);
  linear_4bit(W1_4bit, W1_4bit_s, test_x, b1, y_4bit.data(), n_in, n_hidden);
  relu(y_4bit);
  linear_4bit(W2_4bit, W2_4bit_s, y_4bit.data(), b2, y2_4bit.data(), n_hidden, n_out);

  Serial.println("int4 weights: esp32 vs pytorch");
  for (int i = 0; i < 10; i++) {
    Serial.print(i);
    Serial.print(": ");
    Serial.print(y2_4bit[i], 4);
    Serial.print("  ");
    Serial.println(test_y_4bit[i], 4);
    }

}