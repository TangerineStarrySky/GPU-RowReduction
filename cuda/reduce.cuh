#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>

namespace rows {
constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kSegment = 2048;

template <bool Max>
__device__ __forceinline__ float identity() {
    return Max ? -CUDART_INF_F : 0.0f;
}

template <bool Max>
__device__ __forceinline__ float combine(float a, float b) {
    return Max ? fmaxf(a, b) : a + b;
}

template <bool Max>
__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
    for (int offset = kWarp / 2; offset; offset >>= 1)
        v = combine<Max>(v, __shfl_down_sync(0xffffffffu, v, offset));
    return __shfl_sync(0xffffffffu, v, 0);
}

// Every lane participates, including those with no input columns.
template <bool Max, bool WarpOnly>
__device__ __forceinline__ float reduce(float v) {
    v = warp_reduce<Max>(v);
    if constexpr (WarpOnly) {
        return v;
    } else {
        __shared__ float partial[kWarps];
        const int lane = threadIdx.x % kWarp;
        const int warp = threadIdx.x / kWarp;
        if (lane == 0) partial[warp] = v;
        __syncthreads();
        if (warp == 0) {
            float a = lane < kWarps ? partial[lane] : identity<Max>();
            a = warp_reduce<Max>(a);
            if (lane == 0) partial[0] = a;
        }
        __syncthreads();
        float result = partial[0];
        __syncthreads();  // Safe to reuse shared storage on the next reduction.
        return result;
    }
}
}  // namespace rows
