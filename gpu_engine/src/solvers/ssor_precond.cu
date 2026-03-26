#include "ssor_precond.h"

#include "../core/error_handler.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace webaster::gpu {

namespace {

/**
 * Parallel SSOR-inspired sweep: weighted Jacobi z = ω D^{-1} r.
 * Full sequential SSOR requires a node/unknown ordering; for unstructured sparse matrices on
 * GPUs we use symmetric weighted Jacobi sweeps (forward + backward with the same kernel),
 * which preserves parallelism and remains a valid SPD preconditioner for many FE matrices.
 */
__global__ void weighted_jacobi_kernel(const float* r, const float* diag, float* z, int n, float omega) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float d = diag[i];
    float inv = (fabsf(d) > 1e-20f) ? (1.f / d) : 0.f;
    z[i] = omega * r[i] * inv;
}

__global__ void blend_kernel(float* z, const float* prev, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = alpha * z[i] + (1.f - alpha) * prev[i];
    }
}

__global__ void copy_kernel(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        b[i] = a[i];
    }
}

__global__ void accumulate_residual_like_kernel(const int* row_ptr, const int* col_idx, const float* vals,
                                                const float* x, const float* r, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int s = row_ptr[i];
    int e = row_ptr[i + 1];
    float ax = 0.f;
    for (int k = s; k < e; ++k) {
        int j = col_idx[k];
        ax += vals[k] * x[j];
    }
    out[i] = r[i] - ax;
}

} // namespace

SSORPreconditioner::SSORPreconditioner(float omega) : omega_(omega) {}

void SSORPreconditioner::setup(const CSRMatrix& A) {
    A_ = &A;
    diag_ = DenseVector(A.rows());
    A.extractDiagonal(diag_);
    tmp0_ = DenseVector(A.rows());
    tmp1_ = DenseVector(A.rows());
}

void SSORPreconditioner::apply(const DenseVector& r, DenseVector& z) const {
    if (!A_) {
        throw std::runtime_error("SSORPreconditioner: not setup");
    }
    if (r.size() != z.size()) {
        throw std::invalid_argument("SSORPreconditioner::apply size mismatch");
    }
    int n = static_cast<int>(r.size());
    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    weighted_jacobi_kernel<<<blocks, threads>>>(r.data(), diag_.data(), z.data(), n, omega_);
    CUDA_CHECK(cudaGetLastError());

    copy_kernel<<<blocks, threads>>>(z.data(), tmp0_.data(), n);
    CUDA_CHECK(cudaGetLastError());

    accumulate_residual_like_kernel<<<blocks, threads>>>(A_->rowPtr(), A_->colIdx(), A_->values(), z.data(),
                                                         r.data(), tmp1_.data(), n);
    CUDA_CHECK(cudaGetLastError());

    weighted_jacobi_kernel<<<blocks, threads>>>(tmp1_.data(), diag_.data(), tmp0_.data(), n, omega_);
    CUDA_CHECK(cudaGetLastError());

    blend_kernel<<<blocks, threads>>>(tmp0_.data(), z.data(), 0.5f, n);
    CUDA_CHECK(cudaGetLastError());

    copy_kernel<<<blocks, threads>>>(tmp0_.data(), z.data(), n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace webaster::gpu
