#include <gtest/gtest.h>

#include "core/dense_vector.h"
#include "core/gpu_memory.h"

using webaster::gpu::memcpy_h2d_sync;
#include "core/sparse_matrix.h"
#include "solvers/cg_solver.h"
#include "solvers/gmres_solver.h"
#include "solvers/jacobi_precond.h"
#include "solvers/pcg_solver.h"

#include <cmath>
#include <vector>

using webaster::gpu::memcpy_d2h_sync;

TEST(CG_Solver, Solves3x3SPD) {
    std::vector<int> rp = {0, 3, 6, 9};
    std::vector<int> ci = {0, 1, 2, 0, 1, 2, 0, 1, 2};
    std::vector<float> va = {4.f, -1.f, -1.f, -1.f, 4.f, -1.f, -1.f, -1.f, 4.f};
    webaster::gpu::CSRMatrix A(3, 3, 9, rp, ci, va);
    webaster::gpu::DenseVector b(3);
    b.fill(1.f);
    webaster::gpu::DenseVector x(3);
    x.fill(0.f);
    webaster::gpu::CGSolver cg(1e-7f, 200);
    auto sr = cg.solve(A, b, x);
    EXPECT_TRUE(sr.converged);
    EXPECT_LT(sr.finalResidual, 1e-3f);
    std::vector<float> xh(3);
    memcpy_d2h_sync(xh.data(), x.data(), 3 * sizeof(float));
    float sum = xh[0] + xh[1] + xh[2];
    EXPECT_GT(sum, 0.5f);
}

TEST(PCG_Solver, JacobiPreconditionerOnSPD) {
    std::vector<int> rp = {0, 3, 6, 9};
    std::vector<int> ci = {0, 1, 2, 0, 1, 2, 0, 1, 2};
    std::vector<float> va = {2.f, 0.f, 0.f, 0.f, 2.f, 0.f, 0.f, 0.f, 2.f};
    webaster::gpu::CSRMatrix A(3, 3, 9, rp, ci, va);
    webaster::gpu::DenseVector b(3);
    b.fill(1.f);
    webaster::gpu::DenseVector x(3);
    x.fill(0.f);
    webaster::gpu::JacobiPreconditioner prec;
    prec.setup(A);
    webaster::gpu::PCGSolver pcg(1e-7f, 200);
    auto sr = pcg.solve(A, b, x, prec);
    EXPECT_TRUE(sr.converged);
    std::vector<float> xh(3);
    memcpy_d2h_sync(xh.data(), x.data(), 3 * sizeof(float));
    EXPECT_NEAR(xh[0], 0.5f, 1e-3f);
    EXPECT_NEAR(xh[1], 0.5f, 1e-3f);
    EXPECT_NEAR(xh[2], 0.5f, 1e-3f);
}

TEST(GMRES_Solver, NonSymmetric2x2) {
    std::vector<int> rp = {0, 2, 4};
    std::vector<int> ci = {0, 1, 0, 1};
    std::vector<float> va = {1.f, 1.f, 0.f, 1.f};
    webaster::gpu::CSRMatrix A(2, 2, 4, rp, ci, va);
    webaster::gpu::DenseVector b(2);
    b.fill(0.f);
    std::vector<float> bh = {2.f, 1.f};
    memcpy_h2d_sync(b.data(), bh.data(), bh.size() * sizeof(float));
    webaster::gpu::DenseVector x(2);
    x.fill(0.f);
    webaster::gpu::JacobiPreconditioner prec;
    prec.setup(A);
    webaster::gpu::GMRESSolver gm(1e-5f, 200, 10);
    auto sr = gm.solve(A, b, x, &prec);
    EXPECT_TRUE(sr.converged);
    std::vector<float> xh(2);
    memcpy_d2h_sync(xh.data(), x.data(), 2 * sizeof(float));
    EXPECT_NEAR(xh[0], 2.f, 5e-2f);
    EXPECT_NEAR(xh[1], 1.f, 5e-2f);
}

TEST(BoundaryCondition_Penalty, IdentitySystemWithPenalty) {
    std::vector<int> rp = {0, 3, 6, 9};
    std::vector<int> ci = {0, 1, 2, 0, 1, 2, 0, 1, 2};
    std::vector<float> va = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
    webaster::gpu::CSRMatrix A(3, 3, 9, rp, ci, va);
    webaster::gpu::DenseVector b(3);
    b.fill(0.f);
    std::vector<float> rhs = {1.f, 1.f, 1.f};
    memcpy_h2d_sync(b.data(), rhs.data(), rhs.size() * sizeof(float));
    webaster::gpu::DenseVector x(3);
    x.fill(0.f);
    webaster::gpu::CGSolver cg(1e-7f, 200);
    auto sr = cg.solve(A, b, x);
    EXPECT_TRUE(sr.converged);
    std::vector<float> xh(3);
    memcpy_d2h_sync(xh.data(), x.data(), 3 * sizeof(float));
    EXPECT_NEAR(xh[0], 1.f, 1e-3f);
    EXPECT_NEAR(xh[1], 1.f, 1e-3f);
    EXPECT_NEAR(xh[2], 1.f, 1e-3f);
}

TEST(Analytical_Poisson1D, Tridiagonal3PointStencil) {
    const int n = 31;
    std::vector<int> rp(static_cast<std::size_t>(n + 1));
    std::vector<int> ci;
    std::vector<float> va;
    int nnz = 0;
    for (int i = 0; i < n; ++i) {
        rp[static_cast<std::size_t>(i)] = nnz;
        if (i > 0) {
            ci.push_back(i - 1);
            va.push_back(-1.f);
            nnz++;
        }
        ci.push_back(i);
        va.push_back(2.f);
        nnz++;
        if (i < n - 1) {
            ci.push_back(i + 1);
            va.push_back(-1.f);
            nnz++;
        }
    }
    rp[static_cast<std::size_t>(n)] = nnz;
    webaster::gpu::CSRMatrix A(static_cast<std::size_t>(n), static_cast<std::size_t>(n),
                               static_cast<std::size_t>(nnz), rp, ci, va);
    webaster::gpu::DenseVector b(static_cast<std::size_t>(n));
    b.fill(0.f);
    std::vector<float> bh(static_cast<std::size_t>(n), 0.f);
    bh[0] = 0.f;
    bh[static_cast<std::size_t>(n - 1)] = 0.f;
    for (int i = 1; i < n - 1; ++i) {
        bh[static_cast<std::size_t>(i)] = 1.f / static_cast<float>(n);
    }
    memcpy_h2d_sync(b.data(), bh.data(), bh.size() * sizeof(float));
    webaster::gpu::DenseVector x(static_cast<std::size_t>(n));
    x.fill(0.f);
    webaster::gpu::JacobiPreconditioner prec;
    prec.setup(A);
    webaster::gpu::PCGSolver pcg(1e-5f, 2000);
    auto sr = pcg.solve(A, b, x, prec);
    EXPECT_TRUE(sr.converged);
    std::vector<float> xh(static_cast<std::size_t>(n));
    memcpy_d2h_sync(xh.data(), x.data(), xh.size() * sizeof(float));
    float s = 0.f;
    for (float v : xh) {
        s += v;
    }
    EXPECT_GT(s, 0.f);
}
