#include <iostream>
#include <vector>
#include "weights.h"


void linear (const float* W, const float* x, const float* b, float* y, const int n_in, const int n_out) {
    for (int i = 0; i < n_out; i++ ){                // i over rows
        float sum = b[i];
        for (int j = 0; j < n_in; j++){              // j over columns, i * n_in gets to start of row, j is how far u are through the row
            sum += W[j + (i * n_in)] * x[j];
        }
        y[i] = sum;
        
    }
}

void linear_4bit (const uint8_t* W, const float W_4bit_s, const float* x, const float* b, float* y, const int n_in, const int n_out) {
    for (int i = 0; i < n_out; i++) {
        float sum = b[i];
        for (int j = 0; j < n_in/2; j++){
            float second = W[i * (n_in/2) + j] % 16;
            float first = (W[i * (n_in/2) + j] - second)/16;
            if (second > 7) {
                second = second - 16;
            }
            if (first > 7) {
                first = first - 16;
            }
            first = first * W_4bit_s;
            second = second * W_4bit_s;
            first = first * x[2 * j];
            second = second * x[2 * j + 1];
            sum += first + second;
        }
        y[i] = sum;
        
    }
}

void relu(std::vector<float>& h) {
    for (int i = 0; i < h.size(); i++){
        if (h[i] < 0) {
            h[i] = 0;
        }
    }
}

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