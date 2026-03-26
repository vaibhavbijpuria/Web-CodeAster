/**
 * Jacobi (diagonal scaling) preconditioner for SPD systems.
 *
 * For a symmetric positive definite matrix A, the diagonal preconditioner M^{-1} uses
 * M = diag(A). Application is embarrassingly parallel: z_i = r_i / a_{ii}.
 *
 * Near-singular diagonals are regularized by treating |a_{ii}| < eps as zero inverse to
 * avoid Inf/NaN propagation in downstream Krylov iterations.
 */

#include "jacobi_precond.h"

#include "../core/error_handler.h"

#include <cuda_runtime.h>
#include <stdexcept>

namespace webaster::gpu {

namespace {

constexpr float kDiagFloor = 1e-20f;

__global__ void jacobi_div_kernel(const float* r, const float* d, float* z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float di = d[i];
    float inv = (fabsf(di) > kDiagFloor) ? (1.f / di) : 0.f;
    z[i] = r[i] * inv;
}

__global__ void jacobi_scaled_kernel(const float* r, const float* d, float* z, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float di = d[i];
    float inv = (fabsf(di) > kDiagFloor) ? (scale / di) : 0.f;
    z[i] = r[i] * inv;
}

} // namespace

void JacobiPreconditioner::setup(const CSRMatrix& A) {
    A_ = &A;
    diag_ = DenseVector(A.rows());
    A.extractDiagonal(diag_);
}

void JacobiPreconditioner::apply(const DenseVector& r, DenseVector& z) const {
    if (!A_) {
        throw std::runtime_error("JacobiPreconditioner: not setup");
    }
    if (r.size() != z.size() || r.size() != diag_.size()) {
        throw std::invalid_argument("JacobiPreconditioner::apply size mismatch");
    }
    int n = static_cast<int>(r.size());
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    jacobi_div_kernel<<<blocks, threads>>>(r.data(), diag_.data(), z.data(), n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace webaster::gpu
