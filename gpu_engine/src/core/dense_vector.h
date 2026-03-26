#pragma once

#include "error_handler.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstddef>
#include <memory>

namespace webaster::gpu {

class DenseVector {
public:
    DenseVector();
    explicit DenseVector(std::size_t n);
    DenseVector(std::size_t n, float fillValue);
    ~DenseVector();

    DenseVector(const DenseVector& other);
    DenseVector& operator=(const DenseVector& other);

    DenseVector(DenseVector&& other) noexcept;
    DenseVector& operator=(DenseVector&& other) noexcept;

    static DenseVector from_numpy(const pybind11::array_t<float>& arr);
    pybind11::array_t<float> to_numpy() const;

    std::size_t size() const { return size_; }
    float* data() { return data_; }
    const float* data() const { return data_; }

    float dot(const DenseVector& other) const;
    void axpy(float a, const DenseVector& x);
    float norm() const;
    void scale(float s);
    void fill(float v);
    void copy(const DenseVector& other);

    DenseVector operator+(const DenseVector& other) const;
    DenseVector operator-(const DenseVector& other) const;
    DenseVector& operator+=(const DenseVector& other);
    DenseVector& operator-=(const DenseVector& other);
    DenseVector& operator*=(float s);
    DenseVector operator*(float s) const;

private:
    void ensure_cublas() const;
    void alloc_if_needed(std::size_t n);

    std::size_t size_{0};
    float* data_{nullptr};
    mutable cublasHandle_t cublas_{nullptr};
    mutable bool owns_cublas_{false};
};

} // namespace webaster::gpu
