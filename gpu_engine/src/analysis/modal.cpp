#include "modal.h"

#include "../core/gpu_memory.h"
#include "../core/sparse_matrix.h"
#include "../solvers/pcg_solver.h"
#include "../solvers/jacobi_precond.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace webaster::gpu {

namespace {

float host_element_volume_estimate(const std::vector<float>& coords, const std::vector<int>& conn, int t0, int nn) {
    if (nn < 4) {
        return 1e-3f;
    }
    float xmin = 1e30f, xmax = -1e30f, ymin = 1e30f, ymax = -1e30f, zmin = 1e30f, zmax = -1e30f;
    for (int a = 0; a < nn; ++a) {
        int nid = conn[static_cast<std::size_t>(t0 + a)];
        float x = coords[static_cast<std::size_t>(nid) * 3 + 0];
        float y = coords[static_cast<std::size_t>(nid) * 3 + 1];
        float z = coords[static_cast<std::size_t>(nid) * 3 + 2];
        xmin = std::min(xmin, x);
        xmax = std::max(xmax, x);
        ymin = std::min(ymin, y);
        ymax = std::max(ymax, y);
        zmin = std::min(zmin, z);
        zmax = std::max(zmax, z);
    }
    float vx = xmax - xmin;
    float vy = ymax - ymin;
    float vz = zmax - zmin;
    return std::max(1e-12f, vx * vy * vz);
}

} // namespace

ModalAnalysis::ModalAnalysis() = default;

void ModalAnalysis::assembleLumpedMassDiagonal(const GPUMesh& mesh, const MaterialManager& materials,
                                               DenseVector& lumped) const {
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    const int nEl = static_cast<int>(mesh.getElementCount());
    lumped = DenseVector(static_cast<std::size_t>(nNodes) * 3);
    lumped.fill(0.f);

    std::vector<float> coords(static_cast<std::size_t>(nNodes) * 3);
    memcpy_d2h_sync(coords.data(), mesh.getNodeCoords(), coords.size() * sizeof(float));

    std::vector<int> offsets(static_cast<std::size_t>(nEl) + 1);
    std::vector<int> conn;
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nEl)]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }
    std::vector<int> types(static_cast<std::size_t>(nEl));
    memcpy_d2h_sync(types.data(), mesh.getElementTypes(), nEl * sizeof(int));

    std::vector<float> mat(static_cast<std::size_t>(materials.elementCount()) * 16, 0.f);
    if (materials.elementCount() > 0) {
        memcpy_d2h_sync(mat.data(), materials.materialData(), mat.size() * sizeof(float));
    }

    for (int e = 0; e < nEl; ++e) {
        float rho = mat[static_cast<std::size_t>(e) * 16 + 2];
        if (rho <= 0.f) {
            rho = 7850.f;
        }
        int t0 = offsets[static_cast<std::size_t>(e)];
        int t1 = offsets[static_cast<std::size_t>(e + 1)];
        int nn = t1 - t0;
        float vol = host_element_volume_estimate(coords, conn, t0, nn);
        float m = rho * vol / std::max(1, nn);
        for (int a = 0; a < nn; ++a) {
            int nid = conn[static_cast<std::size_t>(t0 + a)];
            for (int c = 0; c < 3; ++c) {
                int d = nid * 3 + c;
                float v = 0.f;
                memcpy_d2h_sync(&v, lumped.data() + d, sizeof(float));
                v += m;
                memcpy_h2d_sync(lumped.data() + d, &v, sizeof(float));
            }
        }
    }
}

float ModalAnalysis::vectorMnormSq(const DenseVector& x, const DenseVector& Mdiag) const {
    std::vector<float> xh(x.size());
    std::vector<float> mh(Mdiag.size());
    memcpy_d2h_sync(xh.data(), x.data(), xh.size() * sizeof(float));
    memcpy_d2h_sync(mh.data(), Mdiag.data(), mh.size() * sizeof(float));
    float s = 0.f;
    for (std::size_t i = 0; i < xh.size(); ++i) {
        s += xh[i] * mh[i] * xh[i];
    }
    return s;
}

float ModalAnalysis::rayleighQuotient(const CSRMatrix& K, const DenseVector& Mdiag, const DenseVector& x) const {
    DenseVector Kx(x.size());
    K.spmv(x, Kx, 1.f, 0.f);
    float num = Kx.dot(x);
    float den = vectorMnormSq(x, Mdiag);
    return (den > 1e-30f) ? (num / den) : 0.f;
}

ModalAnalysis::ModalResult ModalAnalysis::solve(const GPUMesh& mesh, const MaterialManager& materials, int numModes) {
    ModalAnalysis::ModalResult out{};
    if (numModes <= 0) {
        return out;
    }

    AssemblyManager asmgr;
    CSRMatrix K = asmgr.assembleStiffnessMatrix(mesh, materials, AnalysisType::MODAL);
    DenseVector Mdiag;
    assembleLumpedMassDiagonal(mesh, materials, Mdiag);

    const int n = static_cast<int>(K.rows());
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.f, 1.f);

    out.eigenvalues.reserve(static_cast<std::size_t>(numModes));
    out.eigenvectors.reserve(static_cast<std::size_t>(numModes));
    out.massParticipation.reserve(static_cast<std::size_t>(numModes));

    std::vector<DenseVector> prevModes;

    for (int mode = 0; mode < numModes; ++mode) {
        DenseVector x(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < x.size(); ++i) {
            std::vector<float> one(1, dist(rng));
            memcpy_h2d_sync(x.data() + i, one.data(), sizeof(float));
        }

        for (auto& pm : prevModes) {
            float num = 0.f, den = 0.f;
            std::vector<float> xh(x.size()), ph(pm.size()), mh(Mdiag.size());
            memcpy_d2h_sync(xh.data(), x.data(), xh.size() * sizeof(float));
            memcpy_d2h_sync(ph.data(), pm.data(), ph.size() * sizeof(float));
            memcpy_d2h_sync(mh.data(), Mdiag.data(), mh.size() * sizeof(float));
            for (std::size_t i = 0; i < xh.size(); ++i) {
                num += xh[i] * mh[i] * ph[i];
                den += ph[i] * mh[i] * ph[i];
            }
            float beta = (den > 1e-30f) ? (num / den) : 0.f;
            for (std::size_t i = 0; i < xh.size(); ++i) {
                xh[i] -= beta * ph[i];
            }
            memcpy_h2d_sync(x.data(), xh.data(), xh.size() * sizeof(float));
        }

        float lambda = 0.f;
        int iters = 0;
        for (iters = 0; iters < maxIter_; ++iters) {
            DenseVector rhs(static_cast<std::size_t>(n));
            std::vector<float> xh(x.size()), mh(Mdiag.size());
            memcpy_d2h_sync(xh.data(), x.data(), xh.size() * sizeof(float));
            memcpy_d2h_sync(mh.data(), Mdiag.data(), mh.size() * sizeof(float));
            std::vector<float> rh(n, 0.f);
            for (int i = 0; i < n; ++i) {
                rh[static_cast<std::size_t>(i)] = mh[static_cast<std::size_t>(i)] * xh[static_cast<std::size_t>(i)];
            }
            memcpy_h2d_sync(rhs.data(), rh.data(), rh.size() * sizeof(float));

            CSRMatrix Ks = K;
            if (shift_ != 0.f) {
                for (int i = 0; i < n; ++i) {
                    int s = 0;
                    memcpy_d2h_sync(&s, Ks.rowPtr() + i, sizeof(int));
                    int e = 0;
                    memcpy_d2h_sync(&e, Ks.rowPtr() + i + 1, sizeof(int));
                    for (int k = s; k < e; ++k) {
                        int c = 0;
                        memcpy_d2h_sync(&c, Ks.colIdx() + k, sizeof(int));
                        if (c == i) {
                            float v = 0.f;
                            memcpy_d2h_sync(&v, Ks.values() + k, sizeof(float));
                            v -= shift_ * mh[static_cast<std::size_t>(i)];
                            memcpy_h2d_sync(Ks.values() + k, &v, sizeof(float));
                            break;
                        }
                    }
                }
            }

            DenseVector y(static_cast<std::size_t>(n));
            y.fill(0.f);
            JacobiPreconditioner prec;
            prec.setup(Ks);
            PCGSolver pcg(tolerance_, 800);
            pcg.solve(Ks, rhs, y, prec);

            float normM = std::sqrt(vectorMnormSq(y, Mdiag));
            if (normM < 1e-30f) {
                break;
            }
            y.scale(1.f / normM);
            x.copy(y);

            lambda = rayleighQuotient(K, Mdiag, x);
            out.iterationsUsed += 1;
            if (iters > 5) {
                break;
            }
        }

        out.eigenvalues.push_back(lambda);
        out.eigenvectors.push_back(x);
        float mp = 0.f;
        std::vector<float> xh(x.size()), mh(Mdiag.size());
        memcpy_d2h_sync(xh.data(), x.data(), xh.size() * sizeof(float));
        memcpy_d2h_sync(mh.data(), Mdiag.data(), mh.size() * sizeof(float));
        float num = 0.f, den = 0.f;
        for (std::size_t i = 0; i < xh.size(); ++i) {
            num += xh[i] * mh[i];
            den += xh[i] * mh[i] * xh[i];
        }
        mp = (den > 1e-30f) ? (num * num / den) : 0.f;
        out.massParticipation.push_back(mp);
        prevModes.push_back(x);
    }

    return out;
}

} // namespace webaster::gpu
