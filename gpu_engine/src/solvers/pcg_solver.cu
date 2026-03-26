#include "pcg_solver.h"

#include "../core/error_handler.h"
#include "../core/timer.h"

#include <cmath>
#include <stdexcept>

namespace webaster::gpu {

PCGSolver::PCGSolver(float tolerance, int maxIterations) : tol_(tolerance), maxIter_(maxIterations) {}

PCGSolver::SolverResult PCGSolver::solve(const CSRMatrix& A, const DenseVector& b, DenseVector& x,
                                         Preconditioner& M) {
    SolverResult out{};
    if (b.size() != x.size() || b.size() != A.rows()) {
        throw std::invalid_argument("PCGSolver::solve dimension mismatch");
    }
    GPUTimer timer;
    timer.start();

    DenseVector r(b.size());
    DenseVector z(b.size());
    DenseVector p(b.size());
    DenseVector Ap(b.size());

    A.spmv(x, Ap, 1.f, 0.f);
    r.copy(b);
    r.axpy(-1.f, Ap);

    M.apply(r, z);
    p.copy(z);
    float rz_old = r.dot(z);
    float rz0 = rz_old;
    if (rz0 <= 0.f) {
        rz0 = 1.f;
    }

    monitor_.reset();
    monitor_.record(0, std::sqrt(std::fabs(r.dot(r)) / rz0));

    for (int k = 0; k < maxIter_; ++k) {
        monitor_.markIterationStart();
        A.spmv(p, Ap, 1.f, 0.f);
        float denom = p.dot(Ap);
        float alpha = (std::fabs(denom) > 1e-30f) ? (rz_old / denom) : 0.f;
        x.axpy(alpha, p);
        r.axpy(-alpha, Ap);
        M.apply(r, z);
        float rz_new = r.dot(z);
        float resRel = std::sqrt(std::fabs(r.dot(r)) / rz0);
        monitor_.markIterationEnd();
        monitor_.record(k + 1, resRel);
        out.finalResidual = resRel;
        if (resRel < tol_) {
            out.iterations = k + 1;
            out.converged = true;
            timer.stop();
            out.elapsed_ms = timer.elapsed_ms();
            return out;
        }
        float beta = (rz_old > 1e-30f) ? (rz_new / rz_old) : 0.f;
        p.scale(beta);
        p.axpy(1.f, z);
        rz_old = rz_new;
    }
    out.iterations = maxIter_;
    out.converged = false;
    timer.stop();
    out.elapsed_ms = timer.elapsed_ms();
    return out;
}

} // namespace webaster::gpu
