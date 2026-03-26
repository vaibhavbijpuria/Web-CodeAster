#include "gmres_solver.h"

#include "../core/error_handler.h"
#include "../core/timer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace webaster::gpu {

namespace {

void apply_preconditioned_operator(const CSRMatrix& A, Preconditioner* M, const DenseVector& v, DenseVector& tmpA,
                                   DenseVector& out) {
    A.spmv(v, tmpA, 1.f, 0.f);
    if (M) {
        M->apply(tmpA, out);
    } else {
        out.copy(tmpA);
    }
}

bool solve_dense_spd_gauss(std::vector<float>& A, std::vector<float>& b, std::vector<float>& y, int n) {
    for (int k = 0; k < n; ++k) {
        int piv = k;
        float maxv = std::fabs(A[static_cast<std::size_t>(k) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)]);
        for (int r = k + 1; r < n; ++r) {
            float v = std::fabs(A[static_cast<std::size_t>(k) + static_cast<std::size_t>(r) * static_cast<std::size_t>(n)]);
            if (v > maxv) {
                maxv = v;
                piv = r;
            }
        }
        if (piv != k) {
            for (int c = 0; c < n; ++c) {
                std::swap(A[static_cast<std::size_t>(c) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)],
                          A[static_cast<std::size_t>(c) + static_cast<std::size_t>(piv) * static_cast<std::size_t>(n)]);
            }
            std::swap(b[static_cast<std::size_t>(k)], b[static_cast<std::size_t>(piv)]);
        }
        float akk = A[static_cast<std::size_t>(k) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)];
        if (std::fabs(akk) < 1e-24f) {
            return false;
        }
        for (int r = k + 1; r < n; ++r) {
            float f = A[static_cast<std::size_t>(k) + static_cast<std::size_t>(r) * static_cast<std::size_t>(n)] / akk;
            for (int c = k; c < n; ++c) {
                A[static_cast<std::size_t>(c) + static_cast<std::size_t>(r) * static_cast<std::size_t>(n)] -=
                    f * A[static_cast<std::size_t>(c) + static_cast<std::size_t>(k) * static_cast<std::size_t>(n)];
            }
            b[static_cast<std::size_t>(r)] -= f * b[static_cast<std::size_t>(k)];
        }
    }
    y.assign(static_cast<std::size_t>(n), 0.f);
    for (int r = n - 1; r >= 0; --r) {
        float sum = b[static_cast<std::size_t>(r)];
        for (int c = r + 1; c < n; ++c) {
            sum -= A[static_cast<std::size_t>(c) + static_cast<std::size_t>(r) * static_cast<std::size_t>(n)] *
                   y[static_cast<std::size_t>(c)];
        }
        float diag = A[static_cast<std::size_t>(r) + static_cast<std::size_t>(r) * static_cast<std::size_t>(n)];
        if (std::fabs(diag) < 1e-30f) {
            return false;
        }
        y[static_cast<std::size_t>(r)] = sum / diag;
    }
    return true;
}

bool solve_least_squares_normal(const std::vector<float>& H, int rows, int cols, int ld, float beta,
                                std::vector<float>& y) {
    std::vector<float> HtH(static_cast<std::size_t>(cols) * static_cast<std::size_t>(cols), 0.f);
    std::vector<float> Htb(static_cast<std::size_t>(cols), 0.f);
    for (int i = 0; i < cols; ++i) {
        for (int j = 0; j < cols; ++j) {
            float s = 0.f;
            for (int k = 0; k < rows; ++k) {
                float hki = H[static_cast<std::size_t>(k) + static_cast<std::size_t>(i) * static_cast<std::size_t>(ld)];
                float hkj = H[static_cast<std::size_t>(k) + static_cast<std::size_t>(j) * static_cast<std::size_t>(ld)];
                s += hki * hkj;
            }
            HtH[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(cols)] = s;
        }
        float s2 = 0.f;
        for (int k = 0; k < rows; ++k) {
            float hki = H[static_cast<std::size_t>(k) + static_cast<std::size_t>(i) * static_cast<std::size_t>(ld)];
            float rhs = (k == 0) ? beta : 0.f;
            s2 += hki * rhs;
        }
        Htb[static_cast<std::size_t>(i)] = s2;
    }
    return solve_dense_spd_gauss(HtH, Htb, y, cols);
}

} // namespace

GMRESSolver::GMRESSolver(float tolerance, int maxIterations, int restart)
    : tol_(tolerance), maxIter_(maxIterations), restart_(restart) {
    if (restart_ < 2) {
        restart_ = 2;
    }
}

GMRESSolver::SolverResult GMRESSolver::solve(const CSRMatrix& A, const DenseVector& b, DenseVector& x,
                                             Preconditioner* M) {
    SolverResult out{};
    if (b.size() != x.size() || b.size() != A.rows()) {
        throw std::invalid_argument("GMRESSolver::solve dimension mismatch");
    }
    GPUTimer timer;
    timer.start();

    const int n = static_cast<int>(b.size());
    DenseVector r(n);
    DenseVector Ax(n);
    DenseVector z(n);
    DenseVector w(n);
    DenseVector tmpA(n);

    float bnorm = b.norm();
    if (bnorm < 1e-30f) {
        bnorm = 1.f;
    }

    int total_iters = 0;
    float resRel = 1.f;

    const int ld = restart_ + 1;

    while (total_iters < maxIter_) {
        A.spmv(x, Ax, 1.f, 0.f);
        r.copy(b);
        r.axpy(-1.f, Ax);
        if (M) {
            M->apply(r, z);
        } else {
            z.copy(r);
        }
        float beta = z.norm();
        resRel = beta / bnorm;
        if (resRel < tol_) {
            out.iterations = total_iters;
            out.converged = true;
            out.finalResidual = resRel;
            timer.stop();
            out.elapsed_ms = timer.elapsed_ms();
            return out;
        }

        std::vector<DenseVector> V(static_cast<std::size_t>(restart_ + 1));
        for (auto& v : V) {
            v = DenseVector(static_cast<std::size_t>(n));
        }
        V[0].fill(0.f);
        V[0].axpy(1.f / beta, z);

        std::vector<float> H(static_cast<std::size_t>(ld) * static_cast<std::size_t>(restart_), 0.f);
        int j = 0;
        for (; j < restart_; ++j) {
            apply_preconditioned_operator(A, M, V[static_cast<std::size_t>(j)], tmpA, w);
            for (int i = 0; i <= j; ++i) {
                float h_ij = w.dot(V[static_cast<std::size_t>(i)]);
                H[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * static_cast<std::size_t>(ld)] = h_ij;
                w.axpy(-h_ij, V[static_cast<std::size_t>(i)]);
            }
            float h_next = w.norm();
            H[static_cast<std::size_t>(j + 1) + static_cast<std::size_t>(j) * static_cast<std::size_t>(ld)] = h_next;
            if (h_next < 1e-30f) {
                j++;
                break;
            }
            V[static_cast<std::size_t>(j + 1)].fill(0.f);
            V[static_cast<std::size_t>(j + 1)].axpy(1.f / h_next, w);
        }

        int cols = j;
        int rows = cols + 1;
        std::vector<float> y;
        if (!solve_least_squares_normal(H, rows, cols, ld, beta, y)) {
            out.iterations = total_iters;
            out.converged = false;
            out.finalResidual = resRel;
            timer.stop();
            out.elapsed_ms = timer.elapsed_ms();
            return out;
        }

        for (int i = 0; i < cols; ++i) {
            x.axpy(y[static_cast<std::size_t>(i)], V[static_cast<std::size_t>(i)]);
        }

        total_iters += cols;
    }

    out.iterations = total_iters;
    out.converged = false;
    out.finalResidual = resRel;
    timer.stop();
    out.elapsed_ms = timer.elapsed_ms();
    return out;
}

} // namespace webaster::gpu
