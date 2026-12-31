#include <iostream>
#include <vector>
#include "esp32/weights.h"
#include "esp32/layers.h"

int main() {
    const int n_in = 784;
    const int n_hidden = 64;
    const int n_out = 10;
    
    // float version , compare later
    std::vector<float> y(n_hidden, 0);
    std::vector<float> y2(n_out, 0);

    linear(W1, test_x, b1, y.data(), n_in, n_hidden);
    relu(y);
    linear(W2, y.data(), b2, y2.data(), n_hidden, n_out);      // layer 1 output is layer 2 input
    /* for (int i = 0; i < n_out; i++) {
        std::cout << y2[i] << "\n";
    } */

    // 4-bit version 
    std::vector<float> y_4bit(n_hidden, 0);
    std::vector<float> y2_4bit(n_out, 0);
    linear_4bit(W1_4bit, W1_4bit_s, test_x, b1, y_4bit.data(), n_in, n_hidden);
    relu(y_4bit);
    linear_4bit(W2_4bit, W2_4bit_s, y_4bit.data(), b2, y2_4bit.data(), n_hidden, n_out);
    std::cout << "4 bit output" << "  " << "test 4 bit output\n";
    for (int i = 0; i < n_out; i++) {
        std::cout << y2_4bit[i] << "      " << test_y_4bit[i] << "\n";
    }
    
}