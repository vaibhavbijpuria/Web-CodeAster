#include "cg_solver.h"

#include "../core/error_handler.h"
#include "../core/timer.h"

#include <cmath>
#include <stdexcept>

namespace webaster::gpu {

CGSolver::CGSolver(float tolerance, int maxIterations) : tol_(tolerance), maxIter_(maxIterations) {}

CGSolver::SolverResult CGSolver::solve(const CSRMatrix& A, const DenseVector& b, DenseVector& x) {
    SolverResult out{};
    if (b.size() != x.size() || b.size() != A.rows()) {
        throw std::invalid_argument("CGSolver::solve dimension mismatch");
    }
    GPUTimer timer;
    timer.start();

    DenseVector r(b.size());
    DenseVector p(b.size());
    DenseVector Ap(b.size());

    A.spmv(x, Ap, 1.f, 0.f);
    r.copy(b);
    r.axpy(-1.f, Ap);

    p.copy(r);
    float rr_old = r.dot(r);
    float rr0 = rr_old;
    if (rr0 <= 0.f) {
        rr0 = 1.f;
    }

    monitor_.reset();
    monitor_.record(0, std::sqrt(rr_old / rr0));

    for (int k = 0; k < maxIter_; ++k) {
        monitor_.markIterationStart();
        A.spmv(p, Ap, 1.f, 0.f);
        float denom = p.dot(Ap);
        float alpha = (std::fabs(denom) > 1e-30f) ? (rr_old / denom) : 0.f;
        x.axpy(alpha, p);
        r.axpy(-alpha, Ap);
        float rr_new = r.dot(r);
        float resRel = std::sqrt(rr_new / rr0);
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
        float beta = (rr_old > 1e-30f) ? (rr_new / rr_old) : 0.f;
        p.scale(beta);
        p.axpy(1.f, r);
        rr_old = rr_new;
    }
    out.iterations = maxIter_;
    out.converged = false;
    timer.stop();
    out.elapsed_ms = timer.elapsed_ms();
    return out;
}

} // namespace webaster::gpu
