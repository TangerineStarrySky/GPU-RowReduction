#include "reduce.cuh"
#include "naive.h"

#include <limits.h>
#include <type_traits>

namespace rows {
template <bool Soft>
using Summary = std::conditional_t<Soft, Softmax, RmsNorm>;

// RMSNorm's last stage needs the row scale, not the raw sum of squares.
template <bool Soft>
using Final = std::conditional_t<Soft, Softmax, float>;

template <bool Soft>
__device__ Final<Soft> finalize(Summary<Soft> stats, int n, float eps) {
    if constexpr (Soft)
        return stats;
    else
        return stats.scale(n, eps);
}

template <bool WarpOnly>
__device__ __forceinline__ int rank_in_row() {
    return WarpOnly ? threadIdx.x % kWarp : threadIdx.x;
}

template <bool Soft, bool WarpOnly>
__device__ Summary<Soft> summarize(const float* x, int count) {
    constexpr int stride = WarpOnly ? kWarp : kThreads;
    const int first = rank_in_row<WarpOnly>();
    float sum = 0.f;
    if constexpr (Soft) {
        float peak = identity<true>();
        for (int j = first; j < count; j += stride) peak = fmaxf(peak, x[j]);
        peak = reduce<true, WarpOnly>(peak);
        for (int j = first; j < count; j += stride) sum += expf(x[j] - peak);
        return {peak, reduce<false, WarpOnly>(sum)};
    } else {
        for (int j = first; j < count; j += stride) sum += x[j] * x[j];
        return {reduce<false, WarpOnly>(sum)};
    }
}

template <bool Soft, bool WarpOnly>
__device__ void normalize(const float* x, const float* gamma, float* y, int count,
                          Final<Soft> stats) {
    constexpr int stride = WarpOnly ? kWarp : kThreads;
    const int first = rank_in_row<WarpOnly>();
    if constexpr (Soft) {
        for (int j = first; j < count; j += stride) y[j] = stats.output(x[j]);
    } else {
        for (int j = first; j < count; j += stride) y[j] = x[j] * stats * gamma[j];
    }
}

template <bool Soft>
__global__ void naive_row(const float* x, const float* gamma, float* y, int m, int n, float eps) {
    const int row = blockIdx.x * kThreads + threadIdx.x;
    if (row >= m) return;
    const size_t start = size_t(row) * n;
    if constexpr (Soft)
        naive_softmax(x + start, y + start, n);
    else
        naive_rmsnorm(x + start, gamma, y + start, n, eps);
}

template <bool Soft, bool WarpOnly>
__global__ void single_row(const float* x, const float* gamma, float* y, int m, int n, float eps) {
    const int row = WarpOnly ? blockIdx.x * kWarps + threadIdx.x / kWarp : blockIdx.x;
    if (row >= m) return;  // Entire warp or entire block exits together.
    const size_t start = size_t(row) * n;
    auto stats = summarize<Soft, WarpOnly>(x + start, n);
    normalize<Soft, WarpOnly>(x + start, gamma, y + start, n, finalize<Soft>(stats, n, eps));
}

template <bool Soft>
__global__ void segment_stats(const float* x, Summary<Soft>* parts, int n, int segments) {
    const int row = blockIdx.x / segments;
    const int col = (blockIdx.x % segments) * kSegment;
    parts += blockIdx.x;
    auto stats = summarize<Soft, false>(x + size_t(row) * n + col, min(kSegment, n - col));
    if (threadIdx.x == 0) *parts = stats;
}

template <bool Soft>
__global__ void merge_stats(const Summary<Soft>* parts, Final<Soft>* totals, int segments, int n,
                            float eps) {
    parts += size_t(blockIdx.x) * segments;
    float sum = 0.f;
    if constexpr (Soft) {
        float peak = identity<true>();
        for (int i = threadIdx.x; i < segments; i += kThreads) peak = fmaxf(peak, parts[i].peak);
        peak = reduce<true, false>(peak);
        for (int i = threadIdx.x; i < segments; i += kThreads) sum += parts[i].contribution(peak);
        sum = reduce<false, false>(sum);
        if (threadIdx.x == 0) totals[blockIdx.x] = {peak, sum};
    } else {
        for (int i = threadIdx.x; i < segments; i += kThreads) sum += parts[i].squares;
        sum = reduce<false, false>(sum);
        if (threadIdx.x == 0) totals[blockIdx.x] = RmsNorm{sum}.scale(n, eps);
    }
}

template <bool Soft>
__global__ void segment_output(const float* x, const float* gamma, float* y,
                               const Final<Soft>* totals, int n, int segments) {
    const int row = blockIdx.x / segments;
    const int col = (blockIdx.x % segments) * kSegment;
    const size_t start = size_t(row) * n + col;
    normalize<Soft, false>(x + start, Soft ? nullptr : gamma + col, y + start,
                           min(kSegment, n - col), totals[row]);
}

template <bool Soft>
cudaError_t launch(int strategy, const float* x, const float* gamma, float* y, int m, int n,
                   float eps, void* workspace, size_t bytes, cudaStream_t stream) {
    const int segments = (n - 1) / kSegment + 1;
    // Strategy IDs are shared with CUDA_METHODS in rowbench/plan.py.
    if (strategy == 3) {
        naive_row<Soft><<<(m - 1) / kThreads + 1, kThreads, 0, stream>>>(x, gamma, y, m, n, eps);
    } else if (strategy == 0) {
        single_row<Soft, true>
            <<<(m - 1) / kWarps + 1, kThreads, 0, stream>>>(x, gamma, y, m, n, eps);
    } else if (strategy == 1 || segments == 1) {
        single_row<Soft, false><<<m, kThreads, 0, stream>>>(x, gamma, y, m, n, eps);
    } else {
        const size_t blocks = size_t(m) * segments;
        if (!workspace || blocks > INT_MAX || bytes < (blocks + m) * sizeof(Summary<Soft>))
            return cudaErrorInvalidValue;
        auto* parts = static_cast<Summary<Soft>*>(workspace);
        static_assert(sizeof(Summary<Soft>) == sizeof(Final<Soft>));
        auto* totals = reinterpret_cast<Final<Soft>*>(parts + blocks);
        segment_stats<Soft><<<blocks, kThreads, 0, stream>>>(x, parts, n, segments);
        auto err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        merge_stats<Soft><<<m, kThreads, 0, stream>>>(parts, totals, segments, n, eps);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        segment_output<Soft><<<blocks, kThreads, 0, stream>>>(x, gamma, y, totals, n, segments);
    }
    return cudaGetLastError();
}
}  // namespace rows

// Pointers and the stream belong to the caller. No allocations or synchronization.
extern "C" const char* launch_rows(int soft, int strategy, const float* x, const float* gamma,
                                   float* y, int m, int n, float eps, void* workspace, size_t bytes,
                                   cudaStream_t stream) {
    if (m < 1 || n < 1 || n > INT_MAX - rows::kThreads || !x || !y || (!soft && !gamma) ||
        strategy < 0 || strategy > 3)
        return "invalid shape, strategy or device buffer";
    const cudaError_t status =
        soft ? rows::launch<true>(strategy, x, gamma, y, m, n, eps, workspace, bytes, stream)
             : rows::launch<false>(strategy, x, gamma, y, m, n, eps, workspace, bytes, stream);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
