#pragma once
#include "stats.h"

#ifdef __CUDACC__
#define ROW_INLINE __host__ __device__ inline
#else
#define ROW_INLINE inline
#endif

namespace rows {
// One thread owns the entire row. The CPU test exercises these same loops.
ROW_INLINE void naive_softmax(const float* x, float* y, int n) {
    float peak = x[0];
    for (int j = 1; j < n; ++j) peak = fmaxf(peak, x[j]);
    float sum = 0.f;
    for (int j = 0; j < n; ++j) sum += expf(x[j] - peak);
    const Softmax stats{peak, sum};
    for (int j = 0; j < n; ++j) y[j] = stats.output(x[j]);
}

ROW_INLINE void naive_rmsnorm(const float* x, const float* gamma, float* y, int n, float eps) {
    float squares = 0.f;
    for (int j = 0; j < n; ++j) squares += x[j] * x[j];
    const float scale = RmsNorm{squares}.scale(n, eps);
    for (int j = 0; j < n; ++j) y[j] = x[j] * scale * gamma[j];
}
}  // namespace rows
#undef ROW_INLINE
