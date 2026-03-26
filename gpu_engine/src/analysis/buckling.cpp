#include "buckling.h"

#include "../core/gpu_memory.h"
#include "../core/timer.h"
#include "../solvers/jacobi_precond.h"
#include "../solvers/pcg_solver.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace webaster::gpu {

namespace {

float host_element_volume_estimate(const std::vector<float>& coords, const std::vector<int>& conn, int t0, int nn) {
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
    float vx = std::max(1e-12f, xmax - xmin);
    float vy = std::max(1e-12f, ymax - ymin);
    float vz = std::max(1e-12f, zmax - zmin);
    return vx * vy * vz;
}

float host_von_mises_from_voigt(const float s[6]) {
    float sxx = s[0];
    float syy = s[1];
    float szz = s[2];
    float txy = s[3];
    float tyz = s[4];
    float txz = s[5];
    float j2 = 0.5f * ((sxx - syy) * (sxx - syy) + (syy - szz) * (syy - szz) + (szz - sxx) * (szz - sxx)) +
             3.f * (txy * txy + tyz * tyz + txz * txz);
    return std::sqrt(std::max(0.f, j2));
}

} // namespace

BucklingAnalysis::BucklingAnalysis() = default;

CSRMatrix BucklingAnalysis::assembleGeometricStiffness(const GPUMesh& mesh, const MaterialManager& materials,
                                                       const std::vector<std::vector<float>>& stress) const {
    (void)materials;
    AssemblyManager asmgr;
    CSRMatrix Kg = asmgr.assembleStiffnessMatrix(mesh, materials, AnalysisType::STATIC_3D);
    const int nEl = static_cast<int>(mesh.getElementCount());
    std::vector<float> weights(static_cast<std::size_t>(nEl), 1.f);
    if (stress.empty()) {
        for (int e = 0; e < nEl; ++e) {
            weights[static_cast<std::size_t>(e)] = -1.f / std::max(1, nEl);
        }
    } else {
        for (int e = 0; e < nEl; ++e) {
            weights[static_cast<std::size_t>(e)] = 0.f;
            if (static_cast<std::size_t>(e) < stress.size() && stress[static_cast<std::size_t>(e)].size() >= 6) {
                const float* s = stress[static_cast<std::size_t>(e)].data();
                float vm = host_von_mises_from_voigt(s);
                float tr = (s[0] + s[1] + s[2]) / 3.f;
                weights[static_cast<std::size_t>(e)] = std::abs(tr) + 0.25f * vm;
            }
        }
    }

    std::vector<int> offsets(static_cast<std::size_t>(nEl) + 1);
    std::vector<int> conn;
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nEl)]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }
    std::vector<float> coords(static_cast<std::size_t>(mesh.getNodeCount()) * 3);
    memcpy_d2h_sync(coords.data(), mesh.getNodeCoords(), coords.size() * sizeof(float));

    std::vector<float> mat(static_cast<std::size_t>(materials.elementCount()) * 16);
    if (materials.elementCount() > 0) {
        memcpy_d2h_sync(mat.data(), materials.materialData(), mat.size() * sizeof(float));
    }

    float sumW = 0.f;
    for (int e = 0; e < nEl; ++e) {
        int t0 = offsets[static_cast<std::size_t>(e)];
        int t1 = offsets[static_cast<std::size_t>(e + 1)];
        int nn = t1 - t0;
        float vol = host_element_volume_estimate(coords, conn, t0, nn);
        float E = mat[static_cast<std::size_t>(e) * 16 + 0];
        float factor = weights[static_cast<std::size_t>(e)] / (E * std::max(1e-12f, vol));
        factor *= (1.f / static_cast<float>(std::max(1, nn)));
        sumW += factor;
    }
    float avgW = (nEl > 0) ? (sumW / static_cast<float>(nEl)) : 1.f;
    Kg.scale(avgW);
    return Kg;
}

BucklingAnalysis::BucklingResult BucklingAnalysis::solve(const GPUMesh& mesh, const MaterialManager& materials,
                                                         const std::vector<std::vector<float>>& elementStressVoigt) {
    BucklingResult out{};
    GPUTimer tAsm;
    tAsm.start();
    AssemblyManager asmgr;
    CSRMatrix K = asmgr.assembleStiffnessMatrix(mesh, materials, AnalysisType::STATIC_3D);
    CSRMatrix Kg = assembleGeometricStiffness(mesh, materials, elementStressVoigt);
    tAsm.stop();
    out.assemblyTime_ms = tAsm.elapsed_ms();

    GPUTimer tSol;
    tSol.start();

    const int n = static_cast<int>(K.rows());
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.f, 1.f);

    DenseVector phi(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < phi.size(); ++i) {
        float v = dist(rng);
        memcpy_h2d_sync(phi.data() + i, &v, sizeof(float));
    }

    float lambda = 1.f;
    float residual = 1.f;

    for (int it = 0; it < maxIter_; ++it) {
        DenseVector rhs(n);
        rhs.fill(0.f);
        Kg.spmv(phi, rhs, 1.f, 0.f);

        DenseVector y(n);
        y.fill(0.f);
        JacobiPreconditioner prec;
        prec.setup(K);
        PCGSolver pcg(tolerance_, 800);
        pcg.solve(K, rhs, y, prec);
        (void)shift_;

        float normY = y.norm();
        if (normY > 1e-30f) {
            y.scale(1.f / normY);
        }
        phi.copy(y);

        DenseVector Kphi(n);
        DenseVector Kgphi(n);
        Kphi.fill(0.f);
        Kgphi.fill(0.f);
        K.spmv(phi, Kphi, 1.f, 0.f);
        Kg.spmv(phi, Kgphi, 1.f, 0.f);
        float num = phi.dot(Kphi);
        float den = phi.dot(Kgphi);
        lambda = (std::abs(den) > 1e-30f) ? (-num / den) : 0.f;

        DenseVector r(n);
        r.copy(Kphi);
        DenseVector tmpKg(Kgphi);
        tmpKg.scale(lambda);
        r += tmpKg;
        residual = r.norm();
        out.iterationsUsed = it + 1;
        if (residual < tolerance_) {
            break;
        }
    }

    tSol.stop();
    out.solveTime_ms = tSol.elapsed_ms();
    out.residualNorm = residual;
    out.loadFactors.push_back(lambda);
    out.modeShapes.push_back(std::move(phi));
    return out;
}

} // namespace webaster::gpu
