#pragma once

#include "dense_vector.h"
#include "error_handler.h"

#include <cusparse.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

class CSRMatrix {
public:
    CSRMatrix();
    CSRMatrix(std::size_t nrows, std::size_t ncols, std::size_t nnz,
              const std::vector<int>& host_row_ptr,
              const std::vector<int>& host_col_idx,
              const std::vector<float>& host_values);

    ~CSRMatrix();

    CSRMatrix(const CSRMatrix& other);
    CSRMatrix& operator=(const CSRMatrix& other);

    CSRMatrix(CSRMatrix&& other) noexcept;
    CSRMatrix& operator=(CSRMatrix&& other) noexcept;

    static CSRMatrix from_numpy(const pybind11::array_t<int>& row_ptr,
                                const pybind11::array_t<int>& col_idx,
                                const pybind11::array_t<float>& values,
                                std::size_t nrows,
                                std::size_t ncols);

    void spmv(const DenseVector& x, DenseVector& y, float alpha = 1.f, float beta = 0.f) const;

    void extractDiagonal(DenseVector& diag) const;
    void getRow(std::size_t rowIndex, std::vector<float>& outHost) const;
    void scale(float s);
    void add(const CSRMatrix& other);

    std::size_t rows() const { return nrows_; }
    std::size_t cols() const { return ncols_; }
    std::size_t nnz() const { return nnz_; }

    const int* rowPtr() const { return row_ptr_; }
    const int* colIdx() const { return col_idx_; }
    const float* values() const { return values_; }

    int* rowPtr() { return row_ptr_; }
    int* colIdx() { return col_idx_; }
    float* values() { return values_; }

private:
    void free_device();
    void alloc_from_host(const std::vector<int>& host_row_ptr,
                         const std::vector<int>& host_col_idx,
                         const std::vector<float>& host_values);
    void ensure_cusparse() const;

    std::size_t nrows_{0};
    std::size_t ncols_{0};
    std::size_t nnz_{0};

    int* row_ptr_{nullptr};
    int* col_idx_{nullptr};
    float* values_{nullptr};

    mutable cusparseHandle_t cusparse_{nullptr};
    mutable bool owns_cusparse_{false};
};

} // namespace webaster::gpu
