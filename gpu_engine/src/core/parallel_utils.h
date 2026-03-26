#pragma once

/**
 * Thin wrappers around Thrust and small custom CUDA kernels for common parallel
 * primitives used by solvers, assembly, and mesh utilities.
 */

#include <cstddef>
#include <cstdint>

namespace webaster::gpu {

float parallelReduceSum(const float* d_in, std::size_t n);
float parallelReduceMin(const float* d_in, std::size_t n);
float parallelReduceMax(const float* d_in, std::size_t n);

void parallelScanInclusive(const float* d_in, float* d_out, std::size_t n);
void parallelScanExclusive(const float* d_in, float* d_out, std::size_t n);

void parallelSortKeys(const int* d_keys_in, int* d_keys_out, std::size_t n);

void parallelCompact(const int* d_flags, const float* d_in, float* d_out, int* d_count, std::size_t n);

void parallelFill(float* d_out, std::size_t n, float value);

void parallelCopy(const float* d_src, float* d_dst, std::size_t n);

} // namespace webaster::gpu
