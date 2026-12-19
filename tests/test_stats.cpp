// Test the same segment summary formulas used by cuda/rows.cu on the CPU.
#include "naive.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

void check(const std::vector<float>& x, int width) {
    const int n = static_cast<int>(x.size());
    const float peak = *std::max_element(x.begin(), x.end());
    double denominator = 0., squares = 0.;
    for (double v : x) {
        denominator += std::exp(v - peak);
        squares += v * v;
    }
    std::vector<float> soft(n, NAN), rms_out(n, NAN), gamma(n);
    for (int j = 0; j < n; ++j) gamma[j] = 0.5f + (j % 5) * 0.25f;
    rows::naive_softmax(x.data(), soft.data(), n);
    rows::naive_rmsnorm(x.data(), gamma.data(), rms_out.data(), n, 1e-6f);

    rows::Softmax total{peak, 0};
    rows::RmsNorm rms{0};
    for (int i = 0; i < n; i += width) {
        const int end = std::min(n, i + width);
        rows::Softmax part{*std::max_element(x.begin() + i, x.begin() + end), 0};
        double partial = 0;
        for (int j = i; j < end; ++j) {
            part.sum += std::exp(x[j] - part.peak);
            partial += double(x[j]) * x[j];
        }
        total.sum += part.contribution(peak);
        rms.squares += static_cast<float>(partial);
    }
    double row_sum = 0;
    for (int j = 0; j < n; ++j) {
        const double v = x[j];
        const double ref = std::exp(v - peak) / denominator;
        row_sum += soft[j];
        assert(std::abs(soft[j] - ref) <= 1e-6 + 1e-4 * ref);
        assert(std::abs(total.output(v) - ref) <= 1e-6 + 1e-4 * ref);
        const double scaled = v / std::sqrt(squares / n + 1e-6);
        const double weighted = scaled * gamma[j];
        assert(std::abs(rms_out[j] - weighted) <= 1e-6 + 1e-4 * std::abs(weighted));
        assert(std::abs(v * rms.scale(n, 1e-6f) - scaled) <= 1e-6 + 1e-4 * std::abs(scaled));
    }
    assert(std::abs(row_sum - 1.0) <= 1e-4);
}

int main() {
    check({1, 2, 3, 4}, 2);
    check({0}, 2048);
    check({-1000, 0, 1000, 999}, 2);
    check(std::vector<float>(257, -1000), 2048);
    for (int n : {17, 2048, 2049, 4097, 32768}) {
        std::vector<float> x(n);
        for (int j = 0; j < n; ++j) x[j] = std::sin(j * 0.07) + 0.001 * j;
        check(x, 2048);
        x.back() = 1000;
        check(x, 2048);
    }
    std::cout << "CPU naive rows and segment formulas passed\n";
}
