#include "multigrid_precond.h"

#include "../core/gpu_memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace webaster::gpu {

namespace {

void host_extract_diag(const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<float>& va,
                       std::vector<float>& diag) {
    int n = static_cast<int>(rp.size()) - 1;
    diag.assign(static_cast<std::size_t>(n), 0.f);
    for (int r = 0; r < n; ++r) {
        for (int k = rp[static_cast<std::size_t>(r)]; k < rp[static_cast<std::size_t>(r + 1)]; ++k) {
            int c = ci[static_cast<std::size_t>(k)];
            if (c == r) {
                diag[static_cast<std::size_t>(r)] = va[static_cast<std::size_t>(k)];
                break;
            }
        }
    }
}

CSRMatrix host_csr_from_triplets(const std::vector<int>& rp, const std::vector<int>& ci,
                                 const std::vector<float>& va, int nrows, int ncols) {
    return CSRMatrix(static_cast<std::size_t>(nrows), static_cast<std::size_t>(ncols),
                     static_cast<std::size_t>(va.size()), rp, ci, va);
}

void host_build_injection(int nFine, int& nCoarse, std::vector<float>& P, std::vector<float>& R) {
    nCoarse = std::max(1, nFine / 2);
    P.assign(static_cast<std::size_t>(nFine) * static_cast<std::size_t>(nCoarse), 0.f);
    R.assign(static_cast<std::size_t>(nCoarse) * static_cast<std::size_t>(nFine), 0.f);
    for (int i = 0; i < nFine; ++i) {
        int c = (i * nCoarse) / nFine;
        c = std::min(c, nCoarse - 1);
        P[static_cast<std::size_t>(i) + static_cast<std::size_t>(c) * static_cast<std::size_t>(nFine)] = 1.f;
        R[static_cast<std::size_t>(c) + static_cast<std::size_t>(i) * static_cast<std::size_t>(nCoarse)] = 1.f;
    }
}

void host_dense_mult_AB(const std::vector<float>& A, int ra, int ca, const std::vector<float>& B, int rb, int cb,
                        std::vector<float>& C, int& rc, int& cc) {
    if (ca != rb) {
        throw std::invalid_argument("dense_mult dimension mismatch");
    }
    rc = ra;
    cc = cb;
    C.assign(static_cast<std::size_t>(rc * cc), 0.f);
    for (int i = 0; i < ra; ++i) {
        for (int j = 0; j < cb; ++j) {
            float s = 0.f;
            for (int k = 0; k < ca; ++k) {
                s += A[static_cast<std::size_t>(i * ca + k)] * B[static_cast<std::size_t>(k * cb + j)];
            }
            C[static_cast<std::size_t>(i * cc + j)] = s;
        }
    }
}

void host_csr_to_dense(const std::vector<int>& rp, const std::vector<int>& ci, const std::vector<float>& va, int n,
                       std::vector<float>& dense) {
    dense.assign(static_cast<std::size_t>(n * n), 0.f);
    for (int r = 0; r < n; ++r) {
        for (int k = rp[static_cast<std::size_t>(r)]; k < rp[static_cast<std::size_t>(r + 1)]; ++k) {
            int c = ci[static_cast<std::size_t>(k)];
            dense[static_cast<std::size_t>(r * n + c)] = va[static_cast<std::size_t>(k)];
        }
    }
}

} // namespace

AMGPreconditioner::AMGPreconditioner() = default;

AMGPreconditioner::~AMGPreconditioner() = default;

void AMGPreconditioner::setup(const CSRMatrix& A) {
    levels_.clear();
    buildHierarchy(A);
}

void AMGPreconditioner::buildHierarchy(const CSRMatrix& A) {
    levels_.resize(1);
    levels_[0].A = A;
    int n = static_cast<int>(A.rows());
    std::vector<int> rp(static_cast<std::size_t>(n + 1));
    std::vector<int> ci(A.nnz());
    std::vector<float> va(A.nnz());
    memcpy_d2h_sync(rp.data(), A.rowPtr(), rp.size() * sizeof(int));
    if (A.nnz() > 0) {
        memcpy_d2h_sync(ci.data(), A.colIdx(), ci.size() * sizeof(int));
        memcpy_d2h_sync(va.data(), A.values(), va.size() * sizeof(float));
    }
    std::vector<float> diag;
    host_extract_diag(rp, ci, va, diag);
    levels_[0].diagInv = DenseVector(static_cast<std::size_t>(n));
    std::vector<float> invd(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        float d = diag[static_cast<std::size_t>(i)];
        invd[static_cast<std::size_t>(i)] = (std::abs(d) > 1e-30f) ? (1.f / d) : 1.f;
    }
    memcpy_h2d_sync(levels_[0].diagInv.data(), invd.data(), invd.size() * sizeof(float));

    int lvl = 1;
    CSRMatrix Af = A;
    while (lvl < maxLevels_ && static_cast<int>(Af.rows()) > 8) {
        int nf = static_cast<int>(Af.rows());
        int nc = 0;
        std::vector<float> Pdense;
        std::vector<float> Rdense;
        host_build_injection(nf, nc, Pdense, Rdense);

        std::vector<int> rpf;
        std::vector<int> cif;
        std::vector<float> vaf;
        rpf.resize(static_cast<std::size_t>(nf + 1));
        memcpy_d2h_sync(rpf.data(), Af.rowPtr(), rpf.size() * sizeof(int));
        cif.resize(Af.nnz());
        vaf.resize(Af.nnz());
        if (Af.nnz() > 0) {
            memcpy_d2h_sync(cif.data(), Af.colIdx(), cif.size() * sizeof(int));
            memcpy_d2h_sync(vaf.data(), Af.values(), vaf.size() * sizeof(float));
        }
        std::vector<float> Adense;
        host_csr_to_dense(rpf, cif, vaf, nf, Adense);

        std::vector<float> tmp;
        int tr, tc;
        host_dense_mult_AB(Adense, nf, nf, Pdense, nf, nc, tmp, tr, tc);
        std::vector<float> Ac;
        int rr, cc;
        host_dense_mult_AB(Rdense, nc, nf, tmp, tr, tc, Ac, rr, cc);

        std::vector<int> rpc(static_cast<std::size_t>(nc + 1));
        std::vector<int> cic;
        std::vector<float> vac;
        for (int r = 0; r < nc; ++r) {
            rpc[static_cast<std::size_t>(r)] = static_cast<int>(cic.size());
            for (int c = 0; c < nc; ++c) {
                float v = Ac[static_cast<std::size_t>(r * nc + c)];
                if (std::abs(v) > 1e-20f) {
                    cic.push_back(c);
                    vac.push_back(v);
                }
            }
        }
        rpc[static_cast<std::size_t>(nc)] = static_cast<int>(cic.size());

        Level L;
        L.A = host_csr_from_triplets(rpc, cic, vac, nc, nc);
        L.diagInv = DenseVector(static_cast<std::size_t>(nc));
        std::vector<float> diagc(static_cast<std::size_t>(nc));
        for (int i = 0; i < nc; ++i) {
            float d = 0.f;
            for (int k = rpc[static_cast<std::size_t>(i)]; k < rpc[static_cast<std::size_t>(i + 1)]; ++k) {
                if (cic[static_cast<std::size_t>(k)] == i) {
                    d = vac[static_cast<std::size_t>(k)];
                    break;
                }
            }
            float inv = (std::abs(d) > 1e-30f) ? (1.f / d) : 1.f;
            diagc[static_cast<std::size_t>(i)] = inv;
        }
        memcpy_h2d_sync(L.diagInv.data(), diagc.data(), diagc.size() * sizeof(float));
        levels_.push_back(std::move(L));
        Af = levels_.back().A;
        ++lvl;
    }
}

void AMGPreconditioner::jacobiSmooth(const CSRMatrix& A, const DenseVector& b, DenseVector& x, int iters) const {
    DenseVector r(b.size());
    DenseVector diag(A.rows());
    A.extractDiagonal(diag);
    for (int it = 0; it < iters; ++it) {
        A.spmv(x, r, 1.f, 0.f);
        r.scale(-1.f);
        r += b;
        std::vector<float> rh(r.size());
        std::vector<float> dh(diag.size());
        memcpy_d2h_sync(rh.data(), r.data(), rh.size() * sizeof(float));
        memcpy_d2h_sync(dh.data(), diag.data(), dh.size() * sizeof(float));
        std::vector<float> xh(x.size());
        memcpy_d2h_sync(xh.data(), x.data(), xh.size() * sizeof(float));
        for (std::size_t i = 0; i < xh.size(); ++i) {
            float d = dh[i];
            float inv = (std::abs(d) > 1e-30f) ? (1.f / d) : 0.f;
            xh[i] += inv * rh[i];
        }
        memcpy_h2d_sync(x.data(), xh.data(), xh.size() * sizeof(float));
    }
}

void AMGPreconditioner::restrictResidual(const CSRMatrix& R, const DenseVector& r, DenseVector& rc) const {
    (void)R;
    (void)r;
    (void)rc;
}

void AMGPreconditioner::prolongateCorrection(const CSRMatrix& P, const DenseVector& ec, DenseVector& x) const {
    (void)P;
    (void)ec;
    (void)x;
}

void AMGPreconditioner::vcycle(const std::vector<DenseVector>& rhsStack, std::vector<DenseVector>& xStack,
                               int level) const {
    (void)rhsStack;
    (void)xStack;
    (void)level;
}

void AMGPreconditioner::apply(const DenseVector& r, DenseVector& z) const {
    if (levels_.empty()) {
        z.copy(r);
        return;
    }
    z.fill(0.f);
    DenseVector x(r.size());
    x.fill(0.f);
    jacobiSmooth(levels_[0].A, r, x, preSmooth_ + postSmooth_);
    z.copy(x);
    (void)coarseDirect_;
    (void)cycle_;
}

} // namespace webaster::gpu
