#include "dense_vector.h"

#include "gpu_memory.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace webaster::gpu {

namespace {

__global__ void vector_add_kernel(const float* a, const float* b, float* out, std::size_t n) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

__global__ void vector_sub_kernel(const float* a, const float* b, float* out, std::size_t n) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] - b[i];
    }
}

__global__ void vector_fill_kernel(float* x, float v, std::size_t n) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = v;
    }
}

void launch_vector_op_dim(std::size_t n, dim3& blocks, dim3& threads) {
    threads = dim3(256);
    blocks = dim3(static_cast<unsigned>((n + 255) / 256));
}

} // namespace

DenseVector::DenseVector() = default;

DenseVector::DenseVector(std::size_t n) {
    alloc_if_needed(n);
    fill(0.f);
}

DenseVector::DenseVector(std::size_t n, float fillValue) {
    alloc_if_needed(n);
    fill(fillValue);
}

DenseVector::~DenseVector() {
    device_free(data_);
    if (owns_cublas_ && cublas_) {
        cublasDestroy(cublas_);
    }
}

DenseVector::DenseVector(const DenseVector& other)
    : size_(0), data_(nullptr), cublas_(nullptr), owns_cublas_(false) {
    alloc_if_needed(other.size_);
    if (size_ > 0) {
        memcpy_d2d_sync(data_, other.data_, size_ * sizeof(float));
    }
}

DenseVector& DenseVector::operator=(const DenseVector& other) {
    if (this == &other) {
        return *this;
    }
    alloc_if_needed(other.size_);
    if (size_ > 0) {
        memcpy_d2d_sync(data_, other.data_, size_ * sizeof(float));
    }
    return *this;
}

DenseVector::DenseVector(DenseVector&& other) noexcept
    : size_(other.size_), data_(other.data_), cublas_(other.cublas_), owns_cublas_(other.owns_cublas_) {
    other.size_ = 0;
    other.data_ = nullptr;
    other.cublas_ = nullptr;
    other.owns_cublas_ = false;
}

DenseVector& DenseVector::operator=(DenseVector&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    device_free(data_);
    if (owns_cublas_ && cublas_) {
        cublasDestroy(cublas_);
    }
    size_ = other.size_;
    data_ = other.data_;
    cublas_ = other.cublas_;
    owns_cublas_ = other.owns_cublas_;
    other.size_ = 0;
    other.data_ = nullptr;
    other.cublas_ = nullptr;
    other.owns_cublas_ = false;
    return *this;
}

void DenseVector::ensure_cublas() const {
    if (!cublas_) {
        CUBLAS_CHECK(cublasCreate(const_cast<cublasHandle_t*>(&cublas_)));
        const_cast<DenseVector*>(this)->owns_cublas_ = true;
    }
}

void DenseVector::alloc_if_needed(std::size_t n) {
    if (n == size_ && data_) {
        return;
    }
    device_free(data_);
    data_ = nullptr;
    size_ = n;
    if (n > 0) {
        data_ = static_cast<float*>(device_alloc(n * sizeof(float)));
    }
}

DenseVector DenseVector::from_numpy(const pybind11::array_t<float>& arr) {
    pybind11::buffer_info info = arr.request();
    if (info.ndim != 1) {
        throw std::invalid_argument("DenseVector::from_numpy expects 1-D array");
    }
    std::size_t n = static_cast<std::size_t>(info.shape[0]);
    DenseVector out(n);
    const float* src = static_cast<const float*>(info.ptr);
    memcpy_h2d_sync(out.data_, src, n * sizeof(float));
    return out;
}

pybind11::array_t<float> DenseVector::to_numpy() const {
    if (size_ == 0) {
        return pybind11::array_t<float>({0}, {sizeof(float)});
    }
    std::vector<float> host(size_);
    memcpy_d2h_sync(host.data(), data_, size_ * sizeof(float));
    return pybind11::array_t<float>(static_cast<pybind11::ssize_t>(size_), host.data());
}

float DenseVector::dot(const DenseVector& other) const {
    if (size_ != other.size_) {
        throw std::invalid_argument("DenseVector::dot size mismatch");
    }
    ensure_cublas();
    float result = 0.f;
    CUBLAS_CHECK(cublasSdot(cublas_, static_cast<int>(size_), data_, 1, other.data_, 1, &result));
    return result;
}

void DenseVector::axpy(float a, const DenseVector& x) {
    if (size_ != x.size_) {
        throw std::invalid_argument("DenseVector::axpy size mismatch");
    }
    ensure_cublas();
    CUBLAS_CHECK(cublasSaxpy(cublas_, static_cast<int>(size_), &a, x.data_, 1, data_, 1));
}

float DenseVector::norm() const {
    if (size_ == 0) {
        return 0.f;
    }
    ensure_cublas();
    float result = 0.f;
    CUBLAS_CHECK(cublasSnrm2(cublas_, static_cast<int>(size_), data_, 1, &result));
    return result;
}

void DenseVector::scale(float s) {
    if (size_ == 0) {
        return;
    }
    ensure_cublas();
    CUBLAS_CHECK(cublasSscal(cublas_, static_cast<int>(size_), &s, data_, 1));
}

void DenseVector::fill(float v) {
    if (size_ == 0) {
        return;
    }
    dim3 blocks, threads;
    launch_vector_op_dim(size_, blocks, threads);
    vector_fill_kernel<<<blocks, threads>>>(data_, v, size_);
    CUDA_CHECK(cudaGetLastError());
}

void DenseVector::copy(const DenseVector& other) {
    alloc_if_needed(other.size_);
    if (size_ > 0) {
        memcpy_d2d_sync(data_, other.data_, size_ * sizeof(float));
    }
}

DenseVector DenseVector::operator+(const DenseVector& other) const {
    if (size_ != other.size_) {
        throw std::invalid_argument("DenseVector::operator+ size mismatch");
    }
    DenseVector out(size_);
    dim3 blocks, threads;
    launch_vector_op_dim(size_, blocks, threads);
    vector_add_kernel<<<blocks, threads>>>(data_, other.data_, out.data_, size_);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

DenseVector DenseVector::operator-(const DenseVector& other) const {
    if (size_ != other.size_) {
        throw std::invalid_argument("DenseVector::operator- size mismatch");
    }
    DenseVector out(size_);
    dim3 blocks, threads;
    launch_vector_op_dim(size_, blocks, threads);
    vector_sub_kernel<<<blocks, threads>>>(data_, other.data_, out.data_, size_);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

DenseVector& DenseVector::operator+=(const DenseVector& other) {
    axpy(1.f, other);
    return *this;
}

DenseVector& DenseVector::operator-=(const DenseVector& other) {
    axpy(-1.f, other);
    return *this;
}

DenseVector& DenseVector::operator*=(float s) {
    scale(s);
    return *this;
}

DenseVector DenseVector::operator*(float s) const {
    DenseVector out(*this);
    out *= s;
    return out;
}

} // namespace webaster::gpu
