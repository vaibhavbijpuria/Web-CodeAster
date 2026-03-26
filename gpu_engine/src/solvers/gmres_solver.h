#pragma once

#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "convergence_monitor.h"
#include "preconditioner.h"

namespace webaster::gpu {

/**
 * Restarted GMRES(m) with left preconditioning (M \u2248 A^{-1}).
 * Arnoldi orthogonalization uses modified Gram-Schmidt with cuBLAS level-1 APIs.
 */
class GMRESSolver {
public:
    struct SolverResult {
        int iterations{0};
        float finalResidual{0.f};
        bool converged{false};
        float elapsed_ms{0.f};
    };

    GMRESSolver(float tolerance = 1e-8f, int maxIterations = 10000, int restart = 30);

    SolverResult solve(const CSRMatrix& A, const DenseVector& b, DenseVector& x, Preconditioner* M);

private:
    float tol_;
    int maxIter_;
    int restart_;
    ConvergenceMonitor monitor_;
};

} // namespace webaster::gpu
