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

void linear_4bit (const float* W, const float* x, const float* b, float* y, const int n_in, const int n_out) {
    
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
    std::vector<float> y(n_hidden, 0);
    std::vector<float> y2(n_out, 0);

    linear(W1, test_x, b1, y.data(), n_in, n_hidden);
    relu(y);
    linear(W2, y.data(), b2, y2.data(), n_hidden, n_out);      // layer 1 output is layer 2 input
    for (int i = 0; i < n_out; i++) {
        std::cout << y2[i] << "\n";
    }
}