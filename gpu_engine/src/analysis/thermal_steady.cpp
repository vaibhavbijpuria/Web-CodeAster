#include "thermal_steady.h"

#include "../core/gpu_memory.h"
#include "../core/timer.h"
#include "../solvers/pcg_solver.h"
#include "../solvers/jacobi_precond.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace webaster::gpu {

ThermalSteadyAnalysis::ThermalSteadyAnalysis() = default;

void ThermalSteadyAnalysis::computeHeatFlux(const GPUMesh& mesh, const MaterialManager& materials,
                                            const DenseVector& T, std::vector<float>& flux) {
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    flux.assign(static_cast<std::size_t>(nNodes) * 3, 0.f);
    std::vector<float> Th(static_cast<std::size_t>(nNodes));
    memcpy_d2h_sync(Th.data(), T.data(), Th.size() * sizeof(float));

    std::vector<float> coords(static_cast<std::size_t>(nNodes) * 3);
    memcpy_d2h_sync(coords.data(), mesh.getNodeCoords(), coords.size() * sizeof(float));

    std::vector<float> mat(static_cast<std::size_t>(materials.elementCount()) * 16);
    if (materials.elementCount() > 0) {
        memcpy_d2h_sync(mat.data(), materials.materialData(), mat.size() * sizeof(float));
    }

    std::vector<int> offsets(static_cast<std::size_t>(mesh.getElementCount()) + 1);
    std::vector<int> conn;
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(mesh.getElementCount())]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }

    for (int n = 0; n < nNodes; ++n) {
        float gx = 0.f, gy = 0.f, gz = 0.f;
        int cnt = 0;
        for (std::size_t e = 0; e < mesh.getElementCount(); ++e) {
            float k = mat[e * 16 + 0];
            int t0 = offsets[e];
            int t1 = offsets[e + 1];
            for (int kidx = t0; kidx < t1; ++kidx) {
                if (conn[static_cast<std::size_t>(kidx)] == n) {
                    int n2 = conn[static_cast<std::size_t>(t0 + ((kidx - t0 + 1) % (t1 - t0)))];
                    float dx = coords[static_cast<std::size_t>(n2) * 3 + 0] - coords[static_cast<std::size_t>(n) * 3 + 0];
                    float dy = coords[static_cast<std::size_t>(n2) * 3 + 1] - coords[static_cast<std::size_t>(n) * 3 + 1];
                    float dz = coords[static_cast<std::size_t>(n2) * 3 + 2] - coords[static_cast<std::size_t>(n) * 3 + 2];
                    float len = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-20f;
                    float dT = Th[static_cast<std::size_t>(n2)] - Th[static_cast<std::size_t>(n)];
                    gx += -k * dT * dx / (len * len);
                    gy += -k * dT * dy / (len * len);
                    gz += -k * dT * dz / (len * len);
                    cnt++;
                }
            }
        }
        if (cnt > 0) {
            flux[static_cast<std::size_t>(n) * 3 + 0] = gx / static_cast<float>(cnt);
            flux[static_cast<std::size_t>(n) * 3 + 1] = gy / static_cast<float>(cnt);
            flux[static_cast<std::size_t>(n) * 3 + 2] = gz / static_cast<float>(cnt);
        }
    }
}

ThermalSteadyAnalysis::ThermalResult ThermalSteadyAnalysis::solve(const GPUMesh& mesh,
                                                                 const MaterialManager& materials,
                                                                 const std::vector<BoundaryCondition>& bcs,
                                                                 const std::vector<LoadCondition>& heatLoads) {
    ThermalSteadyAnalysis::ThermalResult out{};
    (void)heatLoads;

    GPUTimer tAsm;
    tAsm.start();
    AssemblyManager asmgr;
    CSRMatrix K = asmgr.assembleStiffnessMatrix(mesh, materials, AnalysisType::THERMAL);
    DenseVector Q = asmgr.assembleLoadVector(mesh, heatLoads, materials, AnalysisType::THERMAL);
    asmgr.applyBoundaryConditions(K, Q, bcs, BCMethod::PENALTY);
    tAsm.stop();
    out.assemblyTime_ms = tAsm.elapsed_ms();

    DenseVector T(Q.size());
    T.fill(0.f);

    GPUTimer tSol;
    tSol.start();
    JacobiPreconditioner prec;
    prec.setup(K);
    PCGSolver pcg(tolerance_, maxIter_);
    auto sr = pcg.solve(K, Q, T, prec);
    out.solverIterations = sr.iterations;
    out.solverResidual = sr.finalResidual;
    tSol.stop();
    out.solveTime_ms = tSol.elapsed_ms();

    out.temperature = std::move(T);
    computeHeatFlux(mesh, materials, out.temperature, out.heatFlux);
    return out;
}

} // namespace webaster::gpu
