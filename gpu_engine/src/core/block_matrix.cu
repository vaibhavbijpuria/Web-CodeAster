#include "block_matrix.h"

#include "gpu_memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace webaster::gpu {

namespace {

__global__ void block_spmv_kernel_bs3(const int* row_ptr, const int* col_idx, const float* blocks, const float* x,
                                      float* y, int numBlocks, int nnzBlocks) {
    int br = blockIdx.x * blockDim.x + threadIdx.x;
    if (br >= numBlocks) {
        return;
    }
    const int bs = 3;
    float accum[3]{};
    int s = row_ptr[br];
    int e = row_ptr[br + 1];
    for (int k = s; k < e; ++k) {
        int bc = col_idx[k];
        const float* B = blocks + static_cast<std::size_t>(k) * 9;
        for (int i = 0; i < bs; ++i) {
            for (int j = 0; j < bs; ++j) {
                float xj = x[bc * bs + j];
                accum[i] += B[i * bs + j] * xj;
            }
        }
    }
    for (int i = 0; i < bs; ++i) {
        y[br * bs + i] = accum[i];
    }
}

__global__ void block_spmv_kernel_bs2(const int* row_ptr, const int* col_idx, const float* blocks, const float* x,
                                      float* y, int numBlocks) {
    int br = blockIdx.x * blockDim.x + threadIdx.x;
    if (br >= numBlocks) {
        return;
    }
    const int bs = 2;
    float accum[2]{};
    int s = row_ptr[br];
    int e = row_ptr[br + 1];
    for (int k = s; k < e; ++k) {
        int bc = col_idx[k];
        const float* B = blocks + static_cast<std::size_t>(k) * 4;
        for (int i = 0; i < bs; ++i) {
            for (int j = 0; j < bs; ++j) {
                float xj = x[bc * bs + j];
                accum[i] += B[i * bs + j] * xj;
            }
        }
    }
    for (int i = 0; i < bs; ++i) {
        y[br * bs + i] = accum[i];
    }
}

__global__ void block_spmv_kernel_bs6(const int* row_ptr, const int* col_idx, const float* blocks, const float* x,
                                    float* y, int numBlocks) {
    int br = blockIdx.x * blockDim.x + threadIdx.x;
    if (br >= numBlocks) {
        return;
    }
    const int bs = 6;
    float accum[6]{};
    int s = row_ptr[br];
    int e = row_ptr[br + 1];
    for (int k = s; k < e; ++k) {
        int bc = col_idx[k];
        const float* B = blocks + static_cast<std::size_t>(k) * 36;
        for (int i = 0; i < bs; ++i) {
            for (int j = 0; j < bs; ++j) {
                float xj = x[bc * bs + j];
                accum[i] += B[i * bs + j] * xj;
            }
        }
    }
    for (int i = 0; i < bs; ++i) {
        y[br * bs + i] = accum[i];
    }
}

__global__ void scale_blocks_kernel(float* blocks, int nBlocks, int bs, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nBlocks * bs * bs;
    if (i < n) {
        blocks[i] *= s;
    }
}

__global__ void extract_diag_blocks_kernel(const int* row_ptr, const int* col_idx, const float* blocks, float* out,
                                           int numBlocks, int bs) {
    int br = blockIdx.x * blockDim.x + threadIdx.x;
    if (br >= numBlocks) {
        return;
    }
    int s = row_ptr[br];
    int e = row_ptr[br + 1];
    for (int k = s; k < e; ++k) {
        if (col_idx[k] == br) {
            const float* B = blocks + static_cast<std::size_t>(k) * bs * bs;
            for (int t = 0; t < bs * bs; ++t) {
                out[static_cast<std::size_t>(br) * bs * bs + static_cast<std::size_t>(t)] = B[t];
            }
            return;
        }
    }
}

} // namespace

BlockCSRMatrix::BlockCSRMatrix() = default;

BlockCSRMatrix::BlockCSRMatrix(int blockSize, int numBlocks, const std::vector<int>& host_row_ptr,
                               const std::vector<int>& host_col_idx,
                               const std::vector<float>& host_block_values) {
    blockSize_ = blockSize;
    numBlocks_ = numBlocks;
    if (blockSize_ != 2 && blockSize_ != 3 && blockSize_ != 6) {
        throw std::invalid_argument("BlockCSRMatrix: block size must be 2, 3, or 6");
    }
    if (host_row_ptr.size() != static_cast<std::size_t>(numBlocks_) + 1) {
        throw std::invalid_argument("BlockCSRMatrix: row_ptr length mismatch");
    }
    nnzBlocks_ = host_col_idx.size();
    if (host_block_values.size() != nnzBlocks_ * static_cast<std::size_t>(blockSize_) * static_cast<std::size_t>(blockSize_)) {
        throw std::invalid_argument("BlockCSRMatrix: block_values length mismatch");
    }
    row_ptr_ = static_cast<int*>(device_alloc((numBlocks_ + 1) * sizeof(int)));
    col_idx_ = static_cast<int*>(device_alloc(nnzBlocks_ * sizeof(int)));
    block_values_ = static_cast<float*>(device_alloc(host_block_values.size() * sizeof(float)));
    memcpy_h2d_sync(row_ptr_, host_row_ptr.data(), (numBlocks_ + 1) * sizeof(int));
    memcpy_h2d_sync(col_idx_, host_col_idx.data(), nnzBlocks_ * sizeof(int));
    memcpy_h2d_sync(block_values_, host_block_values.data(), host_block_values.size() * sizeof(float));
}

BlockCSRMatrix::~BlockCSRMatrix() {
    free_device();
}

void BlockCSRMatrix::free_device() {
    device_free(row_ptr_);
    device_free(col_idx_);
    device_free(block_values_);
    row_ptr_ = nullptr;
    col_idx_ = nullptr;
    block_values_ = nullptr;
}

BlockCSRMatrix::BlockCSRMatrix(BlockCSRMatrix&& other) noexcept
    : blockSize_(other.blockSize_), numBlocks_(other.numBlocks_), nnzBlocks_(other.nnzBlocks_),
      row_ptr_(other.row_ptr_), col_idx_(other.col_idx_), block_values_(other.block_values_) {
    other.numBlocks_ = 0;
    other.nnzBlocks_ = 0;
    other.row_ptr_ = nullptr;
    other.col_idx_ = nullptr;
    other.block_values_ = nullptr;
}

BlockCSRMatrix& BlockCSRMatrix::operator=(BlockCSRMatrix&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_device();
    blockSize_ = other.blockSize_;
    numBlocks_ = other.numBlocks_;
    nnzBlocks_ = other.nnzBlocks_;
    row_ptr_ = other.row_ptr_;
    col_idx_ = other.col_idx_;
    block_values_ = other.block_values_;
    other.numBlocks_ = 0;
    other.nnzBlocks_ = 0;
    other.row_ptr_ = nullptr;
    other.col_idx_ = nullptr;
    other.block_values_ = nullptr;
    return *this;
}

void BlockCSRMatrix::spmvBlocked(const DenseVector& x, DenseVector& y, float alpha, float beta) const {
    const int n = numBlocks_ * blockSize_;
    if (x.size() != static_cast<std::size_t>(n) || y.size() != static_cast<std::size_t>(n)) {
        throw std::invalid_argument("BlockCSRMatrix::spmvBlocked dimension mismatch");
    }
    DenseVector tmp(static_cast<std::size_t>(n));
    tmp.fill(0.f);
    int threads = 256;
    int blocks = (numBlocks_ + threads - 1) / threads;
    if (blockSize_ == 3) {
        block_spmv_kernel_bs3<<<blocks, threads>>>(row_ptr_, col_idx_, block_values_, x.data(), tmp.data(),
                                                     numBlocks_, static_cast<int>(nnzBlocks_));
    } else if (blockSize_ == 2) {
        block_spmv_kernel_bs2<<<blocks, threads>>>(row_ptr_, col_idx_, block_values_, x.data(), tmp.data(),
                                                     numBlocks_);
    } else {
        block_spmv_kernel_bs6<<<blocks, threads>>>(row_ptr_, col_idx_, block_values_, x.data(), tmp.data(),
                                                     numBlocks_);
    }
    CUDA_CHECK(cudaGetLastError());
    tmp.scale(alpha);
    if (beta == 0.f) {
        y.copy(tmp);
    } else if (beta == 1.f) {
        y += tmp;
    } else {
        y.scale(beta);
        y += tmp;
    }
}

void BlockCSRMatrix::extractBlockDiagonal(DenseVector& diagBlocks) const {
    const int bs = blockSize_;
    diagBlocks = DenseVector(static_cast<std::size_t>(numBlocks_) * static_cast<std::size_t>(bs) *
                             static_cast<std::size_t>(bs));
    diagBlocks.fill(0.f);
    int threads = 256;
    int blocks = (numBlocks_ + threads - 1) / threads;
    extract_diag_blocks_kernel<<<blocks, threads>>>(row_ptr_, col_idx_, block_values_, diagBlocks.data(), numBlocks_,
                                                      bs);
    CUDA_CHECK(cudaGetLastError());
}

void BlockCSRMatrix::scale(float s) {
    int bs = blockSize_;
    int n = static_cast<int>(nnzBlocks_) * bs * bs;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    scale_blocks_kernel<<<blocks, threads>>>(block_values_, static_cast<int>(nnzBlocks_), bs, s);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace webaster::gpu
