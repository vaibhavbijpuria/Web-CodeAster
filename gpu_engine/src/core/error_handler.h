#pragma once

#include <cuda_runtime.h>
#include <cusparse.h>
#include <cublas_v2.h>
#include <stdexcept>
#include <sstream>
#include <string>

namespace webaster::gpu {

class GPUError : public std::runtime_error {
public:
    explicit GPUError(const std::string& msg) : std::runtime_error(msg) {}
};

class CUDAError : public GPUError {
public:
    explicit CUDAError(const std::string& msg) : GPUError("CUDA: " + msg) {}
};

class MemoryError : public GPUError {
public:
    explicit MemoryError(const std::string& msg) : GPUError("Memory: " + msg) {}
};

class SolverError : public GPUError {
public:
    explicit SolverError(const std::string& msg) : GPUError("Solver: " + msg) {}
};

inline void throw_cuda_error(cudaError_t err, const char* file, int line, const char* expr) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << file << ":" << line << " " << expr << " -> " << cudaGetErrorString(err);
        throw CUDAError(oss.str());
    }
}

inline void throw_cusparse_error(cusparseStatus_t st, const char* file, int line, const char* expr) {
    if (st != CUSPARSE_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << file << ":" << line << " " << expr << " -> cusparse status " << static_cast<int>(st);
        throw GPUError(oss.str());
    }
}

inline void throw_cublas_error(cublasStatus_t st, const char* file, int line, const char* expr) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << file << ":" << line << " " << expr << " -> cublas status " << static_cast<int>(st);
        throw GPUError(oss.str());
    }
}

#define CUDA_CHECK(call) \
    do { \
        cudaError_t _cuda_err_##__LINE__ = (call); \
        if (_cuda_err_##__LINE__ != cudaSuccess) { \
            webaster::gpu::throw_cuda_error(_cuda_err_##__LINE__, __FILE__, __LINE__, #call); \
        } \
    } while (0)

#define CUSPARSE_CHECK(call) \
    do { \
        cusparseStatus_t _cusparse_st_##__LINE__ = (call); \
        if (_cusparse_st_##__LINE__ != CUSPARSE_STATUS_SUCCESS) { \
            webaster::gpu::throw_cusparse_error(_cusparse_st_##__LINE__, __FILE__, __LINE__, #call); \
        } \
    } while (0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t _cublas_st_##__LINE__ = (call); \
        if (_cublas_st_##__LINE__ != CUBLAS_STATUS_SUCCESS) { \
            webaster::gpu::throw_cublas_error(_cublas_st_##__LINE__, __FILE__, __LINE__, #call); \
        } \
    } while (0)

class ErrorHandler {
public:
    static void check_cuda(cudaError_t err, const char* file, int line, const char* expr) {
        throw_cuda_error(err, file, line, expr);
    }

    static void check_cusparse(cusparseStatus_t st, const char* file, int line, const char* expr) {
        throw_cusparse_error(st, file, line, expr);
    }

    static void check_cublas(cublasStatus_t st, const char* file, int line, const char* expr) {
        throw_cublas_error(st, file, line, expr);
    }

    static void sync_and_check(const char* file, int line) {
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

} // namespace webaster::gpu
