#pragma once
#include <math.h>

#ifdef __CUDACC__
#define ROW_HD __host__ __device__
#else
#define ROW_HD
#endif

namespace rows {
// A summary represents a nonempty segment. For softmax the sum is
// normalized to this segment's maximum, not the row's maximum.
struct Softmax {
    float peak, sum;

    ROW_HD float contribution(float row_peak) const { return sum * expf(peak - row_peak); }

    ROW_HD float output(float x) const { return expf(x - peak) / sum; }
};

struct RmsNorm {
    float squares;

    ROW_HD float scale(int n, float eps) const { return 1.0f / sqrtf(squares / n + eps); }
};
}  // namespace rows
#undef ROW_HD
