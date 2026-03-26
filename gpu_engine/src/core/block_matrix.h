#pragma once

/**
 * Block sparse row (BSR-style) storage with dense sub-blocks on the diagonal and
 * optional off-diagonal blocks. Used for structural systems where each node carries
 * multiple DOFs (2, 3, or 6) and block operations amortize index overhead.
 */

#include "dense_vector.h"
#include "error_handler.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

class BlockCSRMatrix {
public:
    BlockCSRMatrix();
    BlockCSRMatrix(int blockSize, int numBlocks, const std::vector<int>& host_row_ptr,
                   const std::vector<int>& host_col_idx, const std::vector<float>& host_block_values);

    ~BlockCSRMatrix();

    BlockCSRMatrix(const BlockCSRMatrix&) = delete;
    BlockCSRMatrix& operator=(const BlockCSRMatrix&) = delete;
    BlockCSRMatrix(BlockCSRMatrix&& other) noexcept;
    BlockCSRMatrix& operator=(BlockCSRMatrix&& other) noexcept;

    int blockSize() const { return blockSize_; }
    int numBlocks() const { return numBlocks_; }
    std::size_t rows() const { return static_cast<std::size_t>(numBlocks_) * static_cast<std::size_t>(blockSize_); }
    std::size_t nnzBlocks() const { return nnzBlocks_; }

    void spmvBlocked(const DenseVector& x, DenseVector& y, float alpha = 1.f, float beta = 0.f) const;

    void extractBlockDiagonal(DenseVector& diagBlocks) const;

    void scale(float s);

private:
    void free_device();

    int blockSize_{3};
    int numBlocks_{0};
    std::size_t nnzBlocks_{0};

    int* row_ptr_{nullptr};
    int* col_idx_{nullptr};
    float* block_values_{nullptr};
};

} // namespace webaster::gpu
