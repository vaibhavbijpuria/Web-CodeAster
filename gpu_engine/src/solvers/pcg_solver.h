#pragma once

#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "convergence_monitor.h"
#include "preconditioner.h"

namespace webaster::gpu {

class PCGSolver {
public:
    struct SolverResult {
        int iterations{0};
        float finalResidual{0.f};
        bool converged{false};
        float elapsed_ms{0.f};
    };

    PCGSolver(float tolerance = 1e-8f, int maxIterations = 10000);

    SolverResult solve(const CSRMatrix& A, const DenseVector& b, DenseVector& x, Preconditioner& M);

private:
    float tol_;
    int maxIter_;
    ConvergenceMonitor monitor_;
};

} // namespace webaster::gpu
