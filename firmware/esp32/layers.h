#pragma once
#include <vector>
#include <cstdint>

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
