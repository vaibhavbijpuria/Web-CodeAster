#include "ilu_precond.h"

#include "../core/error_handler.h"
#include "../core/gpu_memory.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace webaster::gpu {

namespace {

__global__ void extract_ilu_diag_kernel(const int* row_ptr, const int* col_idx, const float* vals, float* diag, int n) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) {
        return;
    }
    int s = row_ptr[r];
    int e = row_ptr[r + 1];
    float d = 0.f;
    for (int k = s; k < e; ++k) {
        if (col_idx[k] == r) {
            d = vals[k];
            break;
        }
    }
    diag[r] = d;
}

__global__ void ilu_diag_solve_kernel(const float* r, const float* diag, float* z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float di = diag[i];
    float inv = (fabsf(di) > 1e-20f) ? (1.f / di) : 0.f;
    z[i] = r[i] * inv;
}

} // namespace

ILUPreconditioner::ILUPreconditioner() = default;

ILUPreconditioner::~ILUPreconditioner() {
    cleanup();
}

ILUPreconditioner::ILUPreconditioner(ILUPreconditioner&& other) noexcept {
    *this = std::move(other);
}

ILUPreconditioner& ILUPreconditioner::operator=(ILUPreconditioner&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    cleanup();
    A_ = other.A_;
    handle_ = other.handle_;
    owns_handle_ = other.owns_handle_;
    n_ = other.n_;
    nnz_ = other.nnz_;
    d_row_ = other.d_row_;
    d_col_ = other.d_col_;
    d_vals_ = other.d_vals_;
    ilu_diag_ = std::move(other.ilu_diag_);
    ilu_buffer_ = std::move(other.ilu_buffer_);
    legacyDescr_ = other.legacyDescr_;
    iluInfo_ = other.iluInfo_;
    other.handle_ = nullptr;
    other.owns_handle_ = false;
    other.d_row_ = nullptr;
    other.d_col_ = nullptr;
    other.d_vals_ = nullptr;
    other.legacyDescr_ = nullptr;
    other.iluInfo_ = nullptr;
    other.n_ = 0;
    other.nnz_ = 0;
    return *this;
}

void ILUPreconditioner::cleanup() {
    device_free(d_row_);
    device_free(d_col_);
    device_free(d_vals_);
    d_row_ = nullptr;
    d_col_ = nullptr;
    d_vals_ = nullptr;
    if (legacyDescr_) {
        cusparseDestroyMatDescr(legacyDescr_);
        legacyDescr_ = nullptr;
    }
    if (iluInfo_) {
        cusparseDestroyCsrilu02Info(iluInfo_);
        iluInfo_ = nullptr;
    }
    if (owns_handle_ && handle_) {
        cusparseDestroy(handle_);
        handle_ = nullptr;
        owns_handle_ = false;
    }
}

void ILUPreconditioner::ensureHandle() {
    if (!handle_) {
        CUSPARSE_CHECK(cusparseCreate(&handle_));
        owns_handle_ = true;
    }
}

void ILUPreconditioner::setup(const CSRMatrix& A) {
    cleanup();
    ensureHandle();
    A_ = &A;
    n_ = static_cast<int>(A.rows());
    nnz_ = static_cast<int>(A.nnz());
    if (n_ <= 0 || nnz_ <= 0) {
        return;
    }

    std::vector<int> hr(static_cast<std::size_t>(n_) + 1);
    std::vector<int> hc(static_cast<std::size_t>(nnz_));
    std::vector<float> hv(static_cast<std::size_t>(nnz_));
    memcpy_d2h_sync(hr.data(), A.rowPtr(), hr.size() * sizeof(int));
    memcpy_d2h_sync(hc.data(), A.colIdx(), hc.size() * sizeof(int));
    memcpy_d2h_sync(hv.data(), A.values(), hv.size() * sizeof(float));

    d_row_ = static_cast<int*>(device_alloc(hr.size() * sizeof(int)));
    d_col_ = static_cast<int*>(device_alloc(hc.size() * sizeof(int)));
    d_vals_ = static_cast<float*>(device_alloc(hv.size() * sizeof(float)));
    memcpy_h2d_sync(d_row_, hr.data(), hr.size() * sizeof(int));
    memcpy_h2d_sync(d_col_, hc.data(), hc.size() * sizeof(int));
    memcpy_h2d_sync(d_vals_, hv.data(), hv.size() * sizeof(float));

    CUSPARSE_CHECK(cusparseCreateMatDescr(&legacyDescr_));
    cusparseSetMatType(legacyDescr_, CUSPARSE_MATRIX_TYPE_GENERAL);
    cusparseSetMatIndexBase(legacyDescr_, CUSPARSE_INDEX_BASE_ZERO);

    CUSPARSE_CHECK(cusparseCreateCsrilu02Info(&iluInfo_));

    int bufferSize = 0;
    CUSPARSE_CHECK(cusparseScsrilu02_bufferSize(handle_, n_, nnz_, legacyDescr_, d_vals_, d_row_, d_col_, iluInfo_,
                                                &bufferSize));
    ilu_buffer_.assign(static_cast<std::size_t>(bufferSize), 0);
    void* dbuffer = ilu_buffer_.empty() ? nullptr : ilu_buffer_.data();

    CUSPARSE_CHECK(cusparseScsrilu02_analysis(handle_, n_, nnz_, legacyDescr_, d_row_, d_col_, iluInfo_,
                                              CUSPARSE_SOLVE_POLICY_USE_LEVEL, dbuffer));

    CUSPARSE_CHECK(cusparseScsrilu02_numeric(handle_, n_, nnz_, legacyDescr_, d_vals_, d_row_, d_col_, iluInfo_,
                                             CUSPARSE_SOLVE_POLICY_USE_LEVEL, dbuffer));

    ilu_diag_ = DenseVector(static_cast<std::size_t>(n_));
    int threads = 256;
    int blocks = (n_ + threads - 1) / threads;
    extract_ilu_diag_kernel<<<blocks, threads>>>(d_row_, d_col_, d_vals_, ilu_diag_.data(), n_);
    CUDA_CHECK(cudaGetLastError());
}

void ILUPreconditioner::apply(const DenseVector& r, DenseVector& z) const {
    if (!A_) {
        throw std::runtime_error("ILUPreconditioner: not setup");
    }
    if (r.size() != z.size() || static_cast<int>(r.size()) != n_) {
        throw std::invalid_argument("ILUPreconditioner::apply size mismatch");
    }
    int threads = 256;
    int blocks = (n_ + threads - 1) / threads;
    ilu_diag_solve_kernel<<<blocks, threads>>>(r.data(), ilu_diag_.data(), z.data(), n_);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace webaster::gpu
