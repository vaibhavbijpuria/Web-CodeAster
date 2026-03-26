#include "sparse_matrix.h"

#include "gpu_memory.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace webaster::gpu {

namespace {

__global__ void extract_diag_kernel(const int* row_ptr, const int* col_idx, const float* vals,
                                    float* diag, int nrows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) {
        return;
    }
    float d = 0.f;
    for (int k = row_ptr[r]; k < row_ptr[r + 1]; ++k) {
        if (col_idx[k] == r) {
            d = vals[k];
            break;
        }
    }
    diag[r] = d;
}

__global__ void scale_nnz_kernel(float* vals, int nnz, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nnz) {
        vals[i] *= s;
    }
}

__global__ void add_same_pattern_kernel(float* a, const float* b, int nnz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nnz) {
        a[i] += b[i];
    }
}

} // namespace

CSRMatrix::CSRMatrix() = default;

CSRMatrix::CSRMatrix(std::size_t nrows, std::size_t ncols, std::size_t nnz,
                     const std::vector<int>& host_row_ptr,
                     const std::vector<int>& host_col_idx,
                     const std::vector<float>& host_values) {
    nrows_ = nrows;
    ncols_ = ncols;
    nnz_ = nnz;
    if (host_row_ptr.size() != nrows + 1) {
        throw std::invalid_argument("CSRMatrix: row_ptr length must be nrows+1");
    }
    if (host_col_idx.size() != nnz || host_values.size() != nnz) {
        throw std::invalid_argument("CSRMatrix: col_idx/values length must equal nnz");
    }
    alloc_from_host(host_row_ptr, host_col_idx, host_values);
}

CSRMatrix::~CSRMatrix() {
    free_device();
    if (owns_cusparse_ && cusparse_) {
        cusparseDestroy(cusparse_);
    }
}

void CSRMatrix::free_device() {
    device_free(row_ptr_);
    device_free(col_idx_);
    device_free(values_);
    row_ptr_ = nullptr;
    col_idx_ = nullptr;
    values_ = nullptr;
}

void CSRMatrix::alloc_from_host(const std::vector<int>& host_row_ptr,
                                const std::vector<int>& host_col_idx,
                                const std::vector<float>& host_values) {
    free_device();
    if (nnz_ == 0 && nrows_ > 0) {
        row_ptr_ = static_cast<int*>(device_alloc((nrows_ + 1) * sizeof(int)));
        memcpy_h2d_sync(row_ptr_, host_row_ptr.data(), (nrows_ + 1) * sizeof(int));
        return;
    }
    row_ptr_ = static_cast<int*>(device_alloc((nrows_ + 1) * sizeof(int)));
    col_idx_ = static_cast<int*>(device_alloc(nnz_ * sizeof(int)));
    values_ = static_cast<float*>(device_alloc(nnz_ * sizeof(float)));
    memcpy_h2d_sync(row_ptr_, host_row_ptr.data(), (nrows_ + 1) * sizeof(int));
    memcpy_h2d_sync(col_idx_, host_col_idx.data(), nnz_ * sizeof(int));
    memcpy_h2d_sync(values_, host_values.data(), nnz_ * sizeof(float));
}

void CSRMatrix::ensure_cusparse() const {
    if (!cusparse_) {
        CUSPARSE_CHECK(cusparseCreate(const_cast<cusparseHandle_t*>(&cusparse_)));
        const_cast<CSRMatrix*>(this)->owns_cusparse_ = true;
    }
}

CSRMatrix::CSRMatrix(const CSRMatrix& other)
    : nrows_(other.nrows_), ncols_(other.ncols_), nnz_(other.nnz_),
      row_ptr_(nullptr), col_idx_(nullptr), values_(nullptr), cusparse_(nullptr), owns_cusparse_(false) {
    std::vector<int> rp(nrows_ + 1), ci(nnz_);
    std::vector<float> va(nnz_);
    if (nrows_ > 0) {
        memcpy_d2h_sync(rp.data(), other.row_ptr_, (nrows_ + 1) * sizeof(int));
    }
    if (nnz_ > 0) {
        memcpy_d2h_sync(ci.data(), other.col_idx_, nnz_ * sizeof(int));
        memcpy_d2h_sync(va.data(), other.values_, nnz_ * sizeof(float));
    }
    alloc_from_host(rp, ci, va);
}

CSRMatrix& CSRMatrix::operator=(const CSRMatrix& other) {
    if (this == &other) {
        return *this;
    }
    nrows_ = other.nrows_;
    ncols_ = other.ncols_;
    nnz_ = other.nnz_;
    std::vector<int> rp(nrows_ + 1), ci(nnz_);
    std::vector<float> va(nnz_);
    if (nrows_ > 0) {
        memcpy_d2h_sync(rp.data(), other.row_ptr_, (nrows_ + 1) * sizeof(int));
    }
    if (nnz_ > 0) {
        memcpy_d2h_sync(ci.data(), other.col_idx_, nnz_ * sizeof(int));
        memcpy_d2h_sync(va.data(), other.values_, nnz_ * sizeof(float));
    }
    free_device();
    alloc_from_host(rp, ci, va);
    return *this;
}

CSRMatrix::CSRMatrix(CSRMatrix&& other) noexcept
    : nrows_(other.nrows_), ncols_(other.ncols_), nnz_(other.nnz_),
      row_ptr_(other.row_ptr_), col_idx_(other.col_idx_), values_(other.values_),
      cusparse_(other.cusparse_), owns_cusparse_(other.owns_cusparse_) {
    other.nrows_ = 0;
    other.ncols_ = 0;
    other.nnz_ = 0;
    other.row_ptr_ = nullptr;
    other.col_idx_ = nullptr;
    other.values_ = nullptr;
    other.cusparse_ = nullptr;
    other.owns_cusparse_ = false;
}

CSRMatrix& CSRMatrix::operator=(CSRMatrix&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_device();
    if (owns_cusparse_ && cusparse_) {
        cusparseDestroy(cusparse_);
    }
    nrows_ = other.nrows_;
    ncols_ = other.ncols_;
    nnz_ = other.nnz_;
    row_ptr_ = other.row_ptr_;
    col_idx_ = other.col_idx_;
    values_ = other.values_;
    cusparse_ = other.cusparse_;
    owns_cusparse_ = other.owns_cusparse_;
    other.nrows_ = 0;
    other.ncols_ = 0;
    other.nnz_ = 0;
    other.row_ptr_ = nullptr;
    other.col_idx_ = nullptr;
    other.values_ = nullptr;
    other.cusparse_ = nullptr;
    other.owns_cusparse_ = false;
    return *this;
}

CSRMatrix CSRMatrix::from_numpy(const pybind11::array_t<int>& row_ptr,
                                const pybind11::array_t<int>& col_idx,
                                const pybind11::array_t<float>& values,
                                std::size_t nrows,
                                std::size_t ncols) {
    pybind11::buffer_info br = row_ptr.request();
    pybind11::buffer_info bc = col_idx.request();
    pybind11::buffer_info bv = values.request();
    if (br.ndim != 1 || bc.ndim != 1 || bv.ndim != 1) {
        throw std::invalid_argument("CSRMatrix::from_numpy expects 1-D arrays");
    }
    std::size_t nnz = static_cast<std::size_t>(bc.shape[0]);
    std::vector<int> hrp(static_cast<std::size_t>(br.shape[0]));
    std::vector<int> hci(nnz);
    std::vector<float> hva(nnz);
    std::memcpy(hrp.data(), br.ptr, hrp.size() * sizeof(int));
    std::memcpy(hci.data(), bc.ptr, nnz * sizeof(int));
    std::memcpy(hva.data(), bv.ptr, nnz * sizeof(float));
    return CSRMatrix(nrows, ncols, nnz, hrp, hci, hva);
}

void CSRMatrix::spmv(const DenseVector& x, DenseVector& y, float alpha, float beta) const {
    if (x.size() != ncols_ || y.size() != nrows_) {
        throw std::invalid_argument("CSRMatrix::spmv dimension mismatch");
    }
    ensure_cusparse();
    cusparseSpMatDescr_t matA = nullptr;
    cusparseDnVecDescr_t vecX = nullptr;
    cusparseDnVecDescr_t vecY = nullptr;

    CUSPARSE_CHECK(cusparseCreateCsr(&matA, static_cast<int64_t>(nrows_), static_cast<int64_t>(ncols_),
                                     static_cast<int64_t>(nnz_), row_ptr_, col_idx_, values_,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                     CUDA_R_32F));
    CUSPARSE_CHECK(
        cusparseCreateDnVec(&vecX, static_cast<int64_t>(ncols_), const_cast<float*>(x.data()), CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecY, static_cast<int64_t>(nrows_), y.data(), CUDA_R_32F));

    size_t bufferSize = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(
        cusparse_, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
        CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize));

    void* dBuffer = nullptr;
    if (bufferSize > 0) {
        CUDA_CHECK(cudaMalloc(&dBuffer, bufferSize));
    }

    CUSPARSE_CHECK(cusparseSpMV(cusparse_, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY,
                                CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, dBuffer));

    if (dBuffer) {
        CUDA_CHECK(cudaFree(dBuffer));
    }
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cusparseDestroySpMat(matA);
}

void CSRMatrix::extractDiagonal(DenseVector& diag) const {
    if (diag.size() != nrows_) {
        throw std::invalid_argument("CSRMatrix::extractDiagonal: diag size must equal nrows");
    }
    int threads = 256;
    int blocks = static_cast<int>((nrows_ + threads - 1) / threads);
    extract_diag_kernel<<<blocks, threads>>>(row_ptr_, col_idx_, values_, diag.data(),
                                             static_cast<int>(nrows_));
    CUDA_CHECK(cudaGetLastError());
}

void CSRMatrix::getRow(std::size_t rowIndex, std::vector<float>& outHost) const {
    if (rowIndex >= nrows_) {
        throw std::out_of_range("CSRMatrix::getRow");
    }
    int start = 0;
    int end = 0;
    memcpy_d2h_sync(&start, row_ptr_ + rowIndex, sizeof(int));
    memcpy_d2h_sync(&end, row_ptr_ + rowIndex + 1, sizeof(int));
    int len = end - start;
    outHost.assign(ncols_, 0.f);
    std::vector<int> cols(static_cast<std::size_t>(len));
    std::vector<float> vals(static_cast<std::size_t>(len));
    if (len > 0) {
        memcpy_d2h_sync(cols.data(), col_idx_ + start, len * sizeof(int));
        memcpy_d2h_sync(vals.data(), values_ + start, len * sizeof(float));
        for (int i = 0; i < len; ++i) {
            int c = cols[static_cast<std::size_t>(i)];
            if (c >= 0 && static_cast<std::size_t>(c) < ncols_) {
                outHost[static_cast<std::size_t>(c)] = vals[static_cast<std::size_t>(i)];
            }
        }
    }
}

void CSRMatrix::scale(float s) {
    if (nnz_ == 0) {
        return;
    }
    int threads = 256;
    int blocks = static_cast<int>((nnz_ + threads - 1) / threads);
    scale_nnz_kernel<<<blocks, threads>>>(values_, static_cast<int>(nnz_), s);
    CUDA_CHECK(cudaGetLastError());
}

void CSRMatrix::add(const CSRMatrix& other) {
    if (nrows_ != other.nrows_ || ncols_ != other.ncols_ || nnz_ != other.nnz_) {
        throw std::invalid_argument("CSRMatrix::add requires identical dimensions and nnz");
    }
    std::vector<int> ca(nnz_), cb(nnz_);
    memcpy_d2h_sync(ca.data(), col_idx_, nnz_ * sizeof(int));
    memcpy_d2h_sync(cb.data(), other.col_idx_, nnz_ * sizeof(int));
    if (ca != cb) {
        throw std::invalid_argument("CSRMatrix::add requires identical sparsity pattern");
    }
    int threads = 256;
    int blocks = static_cast<int>((nnz_ + threads - 1) / threads);
    add_same_pattern_kernel<<<blocks, threads>>>(values_, other.values_, static_cast<int>(nnz_));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace webaster::gpu
