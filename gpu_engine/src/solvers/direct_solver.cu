#include "direct_solver.h"

#include "../core/gpu_memory.h"

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cublas_v2.h>

#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace webaster::gpu {

namespace {

inline void throw_cusolver_error(cusolverStatus_t st, const char* file, int line, const char* expr) {
    if (st != CUSOLVER_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << file << ":" << line << " " << expr << " -> cusolver status " << static_cast<int>(st);
        throw std::runtime_error(oss.str());
    }
}

#define CUSOLVER_CHECK(call) \
    do { \
        cusolverStatus_t _cusolver_st_##__LINE__ = (call); \
        throw_cusolver_error(_cusolver_st_##__LINE__, __FILE__, __LINE__, #call); \
    } while (0)

} // namespace

DirectSolver::DirectSolver() {
    cusolverDnHandle_t h = nullptr;
    CUSOLVER_CHECK(cusolverDnCreate(&h));
    cusolver_ = h;
}

DirectSolver::~DirectSolver() {
    free_cusolver();
}

void DirectSolver::free_cusolver() {
    if (cusolver_) {
        cusolverDnDestroy(static_cast<cusolverDnHandle_t>(cusolver_));
        cusolver_ = nullptr;
    }
}

DirectSolver::DirectSolver(DirectSolver&& other) noexcept : cusolver_(other.cusolver_) {
    other.cusolver_ = nullptr;
}

DirectSolver& DirectSolver::operator=(DirectSolver&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_cusolver();
    cusolver_ = other.cusolver_;
    other.cusolver_ = nullptr;
    return *this;
}

bool DirectSolver::solveLu(const std::vector<float>& host_A, std::size_t n, const std::vector<float>& host_b,
                           std::vector<float>& host_x) {
    if (n == 0) {
        return true;
    }
    if (host_A.size() != n * n || host_b.size() != n) {
        return false;
    }
    cusolverDnHandle_t h = static_cast<cusolverDnHandle_t>(cusolver_);

    float* d_A = static_cast<float*>(device_alloc(n * n * sizeof(float)));
    float* d_b = static_cast<float*>(device_alloc(n * sizeof(float)));
    memcpy_h2d_sync(d_A, host_A.data(), n * n * sizeof(float));
    memcpy_h2d_sync(d_b, host_b.data(), n * sizeof(float));

    int* d_piv = static_cast<int*>(device_alloc(n * sizeof(int)));
    int lwork = 0;
    CUSOLVER_CHECK(cusolverDnSgetrf_bufferSize(h, static_cast<int>(n), static_cast<int>(n), d_A,
                                               static_cast<int>(n), &lwork));
    float* d_work = nullptr;
    if (lwork > 0) {
        d_work = static_cast<float*>(device_alloc(static_cast<std::size_t>(lwork) * sizeof(float)));
    }
    int* d_info = static_cast<int*>(device_alloc(sizeof(int)));
    CUSOLVER_CHECK(cusolverDnSgetrf(h, static_cast<int>(n), static_cast<int>(n), d_A, static_cast<int>(n), d_work,
                                    d_piv, d_info));
    CUSOLVER_CHECK(cusolverDnSgetrs(h, CUBLAS_OP_N, static_cast<int>(n), 1, d_A, static_cast<int>(n), d_piv, d_b,
                                    static_cast<int>(n), d_info));

    host_x.resize(n);
    memcpy_d2h_sync(host_x.data(), d_b, n * sizeof(float));

    device_free(d_A);
    device_free(d_b);
    device_free(d_piv);
    device_free(d_work);
    device_free(d_info);
    return true;
}

bool DirectSolver::solveCholesky(const std::vector<float>& host_A, std::size_t n, const std::vector<float>& host_b,
                                 std::vector<float>& host_x) {
    if (n == 0) {
        return true;
    }
    if (host_A.size() != n * n || host_b.size() != n) {
        return false;
    }
    cusolverDnHandle_t h = static_cast<cusolverDnHandle_t>(cusolver_);

    float* d_A = static_cast<float*>(device_alloc(n * n * sizeof(float)));
    float* d_b = static_cast<float*>(device_alloc(n * sizeof(float)));
    memcpy_h2d_sync(d_A, host_A.data(), n * n * sizeof(float));
    memcpy_h2d_sync(d_b, host_b.data(), n * sizeof(float));

    int lwork = 0;
    CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(h, CUBLAS_FILL_MODE_LOWER, static_cast<int>(n), d_A,
                                               static_cast<int>(n), &lwork));
    float* d_work = nullptr;
    if (lwork > 0) {
        d_work = static_cast<float*>(device_alloc(static_cast<std::size_t>(lwork) * sizeof(float)));
    }
    int* d_info = static_cast<int*>(device_alloc(sizeof(int)));
    CUSOLVER_CHECK(cusolverDnSpotrf(h, CUBLAS_FILL_MODE_LOWER, static_cast<int>(n), d_A, static_cast<int>(n), d_work,
                                    lwork, d_info));
    CUSOLVER_CHECK(cusolverDnSpotrs(h, CUBLAS_FILL_MODE_LOWER, static_cast<int>(n), 1, d_A, static_cast<int>(n), d_b,
                                    static_cast<int>(n), d_info));

    host_x.resize(n);
    memcpy_d2h_sync(host_x.data(), d_b, n * sizeof(float));

    device_free(d_A);
    device_free(d_b);
    device_free(d_work);
    device_free(d_info);
    return true;
}

bool DirectSolver::solveCholeskyDevice(const float* d_A, std::size_t n, const float* d_b, float* d_x) {
    if (n == 0) {
        return true;
    }
    cusolverDnHandle_t h = static_cast<cusolverDnHandle_t>(cusolver_);

    float* d_Acopy = static_cast<float*>(device_alloc(n * n * sizeof(float)));
    float* d_bcopy = static_cast<float*>(device_alloc(n * sizeof(float)));
    memcpy_d2d_sync(d_Acopy, d_A, n * n * sizeof(float));
    memcpy_d2d_sync(d_bcopy, d_b, n * sizeof(float));

    int lwork = 0;
    CUSOLVER_CHECK(cusolverDnSpotrf_bufferSize(h, CUBLAS_FILL_MODE_LOWER, static_cast<int>(n), d_Acopy,
                                               static_cast<int>(n), &lwork));
    float* d_work = nullptr;
    if (lwork > 0) {
        d_work = static_cast<float*>(device_alloc(static_cast<std::size_t>(lwork) * sizeof(float)));
    }
    int* d_info = static_cast<int*>(device_alloc(sizeof(int)));
    CUSOLVER_CHECK(cusolverDnSpotrf(h, CUBLAS_FILL_MODE_LOWER, static_cast<int>(n), d_Acopy, static_cast<int>(n),
                                      d_work, lwork, d_info));
    CUSOLVER_CHECK(cusolverDnSpotrs(h, CUBLAS_FILL_MODE_LOWER, static_cast<int>(n), 1, d_Acopy, static_cast<int>(n),
                                    d_bcopy, static_cast<int>(n), d_info));

    memcpy_d2d_sync(d_x, d_bcopy, n * sizeof(float));

    device_free(d_Acopy);
    device_free(d_bcopy);
    device_free(d_work);
    device_free(d_info);
    return true;
}

} // namespace webaster::gpu
