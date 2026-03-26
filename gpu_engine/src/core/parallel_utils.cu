#include "parallel_utils.h"

#include "gpu_memory.h"

#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace webaster::gpu {

float parallelReduceSum(const float* d_in, std::size_t n) {
    if (n == 0) {
        return 0.f;
    }
    thrust::device_ptr<const float> ptr(d_in);
    return thrust::reduce(thrust::device, ptr, ptr + static_cast<std::ptrdiff_t>(n), 0.f, thrust::plus<float>());
}

float parallelReduceMin(const float* d_in, std::size_t n) {
    if (n == 0) {
        return 0.f;
    }
    thrust::device_ptr<const float> ptr(d_in);
    return *thrust::min_element(thrust::device, ptr, ptr + static_cast<std::ptrdiff_t>(n));
}

float parallelReduceMax(const float* d_in, std::size_t n) {
    if (n == 0) {
        return 0.f;
    }
    thrust::device_ptr<const float> ptr(d_in);
    return *thrust::max_element(thrust::device, ptr, ptr + static_cast<std::ptrdiff_t>(n));
}

void parallelScanInclusive(const float* d_in, float* d_out, std::size_t n) {
    if (n == 0) {
        return;
    }
    thrust::device_ptr<const float> in(d_in);
    thrust::device_ptr<float> out(d_out);
    thrust::inclusive_scan(thrust::device, in, in + static_cast<std::ptrdiff_t>(n), out);
}

void parallelScanExclusive(const float* d_in, float* d_out, std::size_t n) {
    if (n == 0) {
        return;
    }
    thrust::device_ptr<const float> in(d_in);
    thrust::device_ptr<float> out(d_out);
    thrust::exclusive_scan(thrust::device, in, in + static_cast<std::ptrdiff_t>(n), out);
}

void parallelSortKeys(const int* d_keys_in, int* d_keys_out, std::size_t n) {
    if (n == 0) {
        return;
    }
    thrust::device_ptr<const int> in(d_keys_in);
    thrust::device_ptr<int> out(d_keys_out);
    thrust::copy(thrust::device, in, in + static_cast<std::ptrdiff_t>(n), out);
    thrust::sort(thrust::device, out, out + static_cast<std::ptrdiff_t>(n));
}

void parallelCompact(const int* d_flags, const float* d_in, float* d_out, int* d_count, std::size_t n) {
    if (n == 0) {
        return;
    }
    thrust::device_ptr<const int> flags(d_flags);
    thrust::device_ptr<const float> in(d_in);
    thrust::device_ptr<float> out(d_out);
    auto end = thrust::copy_if(thrust::device, in, in + static_cast<std::ptrdiff_t>(n), flags, out,
                               [] __device__(int f) { return f != 0; });
    int cnt = static_cast<int>(end - out);
    if (d_count) {
        memcpy_h2d_sync(d_count, &cnt, sizeof(int));
    }
}

void parallelFill(float* d_out, std::size_t n, float value) {
    if (n == 0) {
        return;
    }
    thrust::device_ptr<float> ptr(d_out);
    thrust::fill(thrust::device, ptr, ptr + static_cast<std::ptrdiff_t>(n), value);
}

void parallelCopy(const float* d_src, float* d_dst, std::size_t n) {
    if (n == 0) {
        return;
    }
    thrust::device_ptr<const float> src(d_src);
    thrust::device_ptr<float> dst(d_dst);
    thrust::copy(thrust::device, src, src + static_cast<std::ptrdiff_t>(n), dst);
}

} // namespace webaster::gpu
