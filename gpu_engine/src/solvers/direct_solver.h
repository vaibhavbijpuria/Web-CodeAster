#pragma once

/**
 * Dense direct linear solvers backed by cuSOLVER for small systems (subspace methods,
 * coarsest multigrid solves, and element-level inversions).
 */

#include "../core/dense_vector.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

class DirectSolver {
public:
    DirectSolver();
    ~DirectSolver();

    DirectSolver(const DirectSolver&) = delete;
    DirectSolver& operator=(const DirectSolver&) = delete;
    DirectSolver(DirectSolver&& other) noexcept;
    DirectSolver& operator=(DirectSolver&& other) noexcept;

    /**
     * Solve A * x = b with general square A using LU factorization (SGETRF/SGETRS).
     */
    bool solveLu(const std::vector<float>& host_A, std::size_t n, const std::vector<float>& host_b,
                 std::vector<float>& host_x);

    /**
     * Solve A * x = b for symmetric positive definite A using Cholesky (SPOTRF/SPOTRS).
     */
    bool solveCholesky(const std::vector<float>& host_A, std::size_t n, const std::vector<float>& host_b,
                       std::vector<float>& host_x);

    /** Device-pointer Cholesky solve (A, b, x reside on GPU). */
    bool solveCholeskyDevice(const float* d_A, std::size_t n, const float* d_b, float* d_x);

private:
    void free_cusolver();

    void* cusolver_{nullptr};
};

} // namespace webaster::gpu
