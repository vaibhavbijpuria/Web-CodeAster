#include "harmonic_response.h"

#include "../core/gpu_memory.h"
#include "../core/timer.h"
#include "../solvers/gmres_solver.h"
#include "../solvers/jacobi_precond.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace webaster::gpu {

namespace {

void csr_host_add_triplet(std::vector<std::map<int, float>>& rows, int r, int c, float v) {
    if (std::abs(v) < 1e-30f) {
        return;
    }
    rows[static_cast<std::size_t>(r)][c] += v;
}

void csr_host_to_device(const std::vector<std::map<int, float>>& rows, int nrows, int ncols, CSRMatrix& out) {
    std::vector<int> rp(static_cast<std::size_t>(nrows + 1), 0);
    std::vector<int> ci;
    std::vector<float> va;
    int nnz = 0;
    for (int r = 0; r < nrows; ++r) {
        rp[static_cast<std::size_t>(r)] = nnz;
        std::vector<std::pair<int, float>> rowPairs;
        rowPairs.reserve(rows[static_cast<std::size_t>(r)].size());
        for (const auto& kv : rows[static_cast<std::size_t>(r)]) {
            rowPairs.emplace_back(kv.first, kv.second);
        }
        std::sort(rowPairs.begin(), rowPairs.end(),
                  [](const std::pair<int, float>& a, const std::pair<int, float>& b) { return a.first < b.first; });
        for (const auto& pr : rowPairs) {
            ci.push_back(pr.first);
            va.push_back(pr.second);
            nnz++;
        }
    }
    rp[static_cast<std::size_t>(nrows)] = nnz;
    out = CSRMatrix(static_cast<std::size_t>(nrows), static_cast<std::size_t>(ncols), static_cast<std::size_t>(nnz),
                    rp, ci, va);
}

} // namespace

HarmonicResponseAnalysis::HarmonicResponseAnalysis() = default;

void HarmonicResponseAnalysis::assembleLumpedMassDiagonal(const GPUMesh& mesh, const MaterialManager& materials,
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
        float vol = std::max(1e-18f, (xmax - xmin) * (ymax - ymin) * (zmax - zmin));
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

CSRMatrix HarmonicResponseAnalysis::buildAugmentedDampedSystem(const CSRMatrix& K, const DenseVector& Mdiag,
                                                             float omega, float alpha, float beta) const {
    const int n = static_cast<int>(K.rows());
    std::vector<float> mh(static_cast<std::size_t>(n));
    memcpy_d2h_sync(mh.data(), Mdiag.data(), mh.size() * sizeof(float));

    std::vector<int> rp(static_cast<std::size_t>(n + 1));
    std::vector<int> ci(K.nnz());
    std::vector<float> va(K.nnz());
    memcpy_d2h_sync(rp.data(), K.rowPtr(), rp.size() * sizeof(int));
    if (K.nnz() > 0) {
        memcpy_d2h_sync(ci.data(), K.colIdx(), ci.size() * sizeof(int));
        memcpy_d2h_sync(va.data(), K.values(), va.size() * sizeof(float));
    }

    const int N = 2 * n;
    std::vector<std::map<int, float>> rows(static_cast<std::size_t>(N));

    float w = omega;
    float w2 = w * w;

    for (int r = 0; r < n; ++r) {
        int s = rp[static_cast<std::size_t>(r)];
        int e = rp[static_cast<std::size_t>(r + 1)];
        float Mr = mh[static_cast<std::size_t>(r)];
        for (int k = s; k < e; ++k) {
            int c = ci[static_cast<std::size_t>(k)];
            float Kij = va[static_cast<std::size_t>(k)];
            float Aij = Kij - w2 * Mr * (r == c ? 1.f : 0.f);
            csr_host_add_triplet(rows, r, c, Aij);
            float Bij = w * beta * Kij + w * alpha * Mr * (r == c ? 1.f : 0.f);
            csr_host_add_triplet(rows, r, c + n, -Bij);
        }
    }

    for (int r = 0; r < n; ++r) {
        int s = rp[static_cast<std::size_t>(r)];
        int e = rp[static_cast<std::size_t>(r + 1)];
        float Mr = mh[static_cast<std::size_t>(r)];
        for (int k = s; k < e; ++k) {
            int c = ci[static_cast<std::size_t>(k)];
            float Kij = va[static_cast<std::size_t>(k)];
            float Aij = Kij - w2 * Mr * (r == c ? 1.f : 0.f);
            float Bij = w * beta * Kij + w * alpha * Mr * (r == c ? 1.f : 0.f);
            csr_host_add_triplet(rows, r + n, c, Bij);
            csr_host_add_triplet(rows, r + n, c + n, Aij);
        }
    }

    CSRMatrix Aaug;
    csr_host_to_device(rows, N, N, Aaug);
    return Aaug;
}

HarmonicResponseAnalysis::HarmonicResult
HarmonicResponseAnalysis::solve(const GPUMesh& mesh, const MaterialManager& materials,
                                const std::vector<BoundaryCondition>& bcs, const std::vector<LoadCondition>& loads) {
    HarmonicResult out{};
    if (nFreq_ <= 1) {
        out.frequenciesHz.push_back(fMinHz_);
    } else {
        for (int i = 0; i < nFreq_; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(nFreq_ - 1);
            out.frequenciesHz.push_back(fMinHz_ + t * (fMaxHz_ - fMinHz_));
        }
    }

    GPUTimer tAsm;
    tAsm.start();
    AssemblyManager asmgr;
    CSRMatrix K = asmgr.assembleStiffnessMatrix(mesh, materials, AnalysisType::STATIC_3D);
    DenseVector F = asmgr.assembleLoadVector(mesh, loads, materials, AnalysisType::STATIC_3D);
    asmgr.applyBoundaryConditions(K, F, bcs, BCMethod::PENALTY);
    DenseVector Mdiag;
    assembleLumpedMassDiagonal(mesh, materials, Mdiag);
    tAsm.stop();
    out.assemblyTime_ms = tAsm.elapsed_ms();

    GPUTimer tSol;
    tSol.start();

    if (method_ == HarmonicResponseMethod::DIRECT) {
        for (float fHz : out.frequenciesHz) {
            float omega = 2.f * 3.1415926535f * fHz;
            CSRMatrix A = buildAugmentedDampedSystem(K, Mdiag, omega, alphaRayleigh_, betaRayleigh_);
            const int n = static_cast<int>(K.rows());
            DenseVector rhs(static_cast<std::size_t>(2 * n));
            rhs.fill(0.f);
            std::vector<float> fh(F.size());
            memcpy_d2h_sync(fh.data(), F.data(), fh.size() * sizeof(float));
            memcpy_h2d_sync(rhs.data(), fh.data(), fh.size() * sizeof(float));

            DenseVector x(rhs.size());
            x.fill(0.f);
            JacobiPreconditioner prec;
            prec.setup(A);
            GMRESSolver gm(1e-6f, 2000, 60);
            gm.solve(A, rhs, x, &prec);

            HarmonicSample sample;
            sample.frequencyHz = fHz;
            sample.displacement = ComplexVector(static_cast<std::size_t>(n));
            std::vector<float> xr(static_cast<std::size_t>(n));
            std::vector<float> xi(static_cast<std::size_t>(n));
            memcpy_d2h_sync(xr.data(), x.data(), n * sizeof(float));
            memcpy_d2h_sync(xi.data(), x.data() + n, n * sizeof(float));
            memcpy_h2d_sync(sample.displacement.real(), xr.data(), xr.size() * sizeof(float));
            memcpy_h2d_sync(sample.displacement.imag(), xi.data(), xi.size() * sizeof(float));
            sample.displacement.magnitude(sample.magnitude);
            sample.displacement.phase(sample.phaseRad);
            out.samples.push_back(std::move(sample));
        }
    }

    tSol.stop();
    out.solveTime_ms = tSol.elapsed_ms();
    return out;
}

HarmonicResponseAnalysis::HarmonicResult HarmonicResponseAnalysis::solveModalSuperposition(
    const GPUMesh& mesh, const MaterialManager& materials, const std::vector<float>& frequenciesHz,
    const std::vector<DenseVector>& modeShapes, const std::vector<float>& modeFrequenciesHz,
    const DenseVector& modalLoadFactors) {
    (void)mesh;
    (void)materials;
    HarmonicResult out{};
    out.frequenciesHz = frequenciesHz;
    if (modeShapes.empty() || modeFrequenciesHz.empty() || frequenciesHz.empty()) {
        return out;
    }
    const int nm = static_cast<int>(modeShapes.size());
    for (float fHz : frequenciesHz) {
        float omega = 2.f * 3.1415926535f * fHz;
        HarmonicSample sample;
        sample.frequencyHz = fHz;
        const int n = static_cast<int>(modeShapes[0].size());
        sample.displacement = ComplexVector(static_cast<std::size_t>(n));
        std::vector<float> ur(static_cast<std::size_t>(n), 0.f);
        std::vector<float> ui(static_cast<std::size_t>(n), 0.f);
        for (int m = 0; m < nm; ++m) {
            float wn = 2.f * 3.1415926535f * modeFrequenciesHz[static_cast<std::size_t>(m)];
            float denom = (wn * wn - omega * omega);
            if (std::abs(denom) < 1e-12f) {
                denom = (denom >= 0.f) ? 1e-12f : -1e-12f;
            }
            float H = 1.f / denom;
            float q = 0.f;
            if (static_cast<std::size_t>(m) < modalLoadFactors.size()) {
                memcpy_d2h_sync(&q, modalLoadFactors.data() + m, sizeof(float));
            }
            std::vector<float> phi(static_cast<std::size_t>(n));
            memcpy_d2h_sync(phi.data(), modeShapes[static_cast<std::size_t>(m)].data(), phi.size() * sizeof(float));
            for (int i = 0; i < n; ++i) {
                ur[static_cast<std::size_t>(i)] += phi[static_cast<std::size_t>(i)] * q * H;
            }
        }
        memcpy_h2d_sync(sample.displacement.real(), ur.data(), ur.size() * sizeof(float));
        memcpy_h2d_sync(sample.displacement.imag(), ui.data(), ui.size() * sizeof(float));
        sample.displacement.magnitude(sample.magnitude);
        sample.displacement.phase(sample.phaseRad);
        out.samples.push_back(std::move(sample));
    }
    return out;
}

} // namespace webaster::gpu
