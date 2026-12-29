#include <iostream>
#include <vector>

void linear (const std::vector<float>& W, const std::vector<float>& x, const std::vector<float>& b, std::vector<float>& y, const int n_in, const int n_out) {
    for (int i = 0; i < n_out; i++ ){                // i over rows
        float sum = b[i];
        for (int j = 0; j < n_in; j++){              // j over columns, i * n_in gets to start of row, j is how far u are through the row
            sum += W[j + (i * n_in)] * x[j];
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
    const std::vector<float> W = {1, 2, 3, 0, -1, 1};
    const std::vector<float> x = {1, 0, 2};
    const std::vector<float> b = {1, 1};
    const int n_in = 3;
    const int n_out = 2;
    std::vector<float> y(n_out, 0);

    linear(W, x, b, y, n_in, n_out);
    for (int i = 0; i < n_out; i++) {
        std::cout << y[i] << "\n";
    }

    std::vector<float> h = {8, -3, 0, -0.5, 2};
    relu(h);
    for (int i = 0; i < h.size(); i++) {
        std::cout << h[i] << "\n";
    }
}