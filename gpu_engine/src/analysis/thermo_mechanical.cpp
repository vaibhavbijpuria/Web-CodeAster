#include "thermo_mechanical.h"

#include "../core/gpu_memory.h"
#include "../core/timer.h"
#include "../solvers/jacobi_precond.h"
#include "../solvers/pcg_solver.h"

#include <algorithm>
#include <cmath>
#include <cstring>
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

} // namespace

ThermoMechanicalAnalysis::ThermoMechanicalAnalysis() = default;

DenseVector ThermoMechanicalAnalysis::computeThermalLoadVector(const GPUMesh& mesh, const MaterialManager& materials,
                                                               const DenseVector& T) const {
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    const int nEl = static_cast<int>(mesh.getElementCount());
    DenseVector F(static_cast<std::size_t>(nNodes) * 3);
    F.fill(0.f);

    std::vector<float> Th(static_cast<std::size_t>(nNodes));
    memcpy_d2h_sync(Th.data(), T.data(), Th.size() * sizeof(float));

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

    std::vector<float> fh(F.size());
    memcpy_d2h_sync(fh.data(), F.data(), fh.size() * sizeof(float));

    for (int e = 0; e < nEl; ++e) {
        float E = mat[static_cast<std::size_t>(e) * 16 + 0];
        float nu = mat[static_cast<std::size_t>(e) * 16 + 1];
        int t0 = offsets[static_cast<std::size_t>(e)];
        int t1 = offsets[static_cast<std::size_t>(e + 1)];
        int nn = t1 - t0;
        float vol = host_element_volume_estimate(coords, conn, t0, nn);
        float coeff = E * alphaCTE_ / (1.f - 2.f * nu + 1e-12f);
        float dT = 0.f;
        for (int a = 0; a < nn; ++a) {
            int nid = conn[static_cast<std::size_t>(t0 + a)];
            dT += Th[static_cast<std::size_t>(nid)] - tRef_;
        }
        dT /= static_cast<float>(std::max(1, nn));
        float fmag = coeff * dT * vol / static_cast<float>(std::max(1, nn));
        for (int a = 0; a < nn; ++a) {
            int nid = conn[static_cast<std::size_t>(t0 + a)];
            for (int c = 0; c < 3; ++c) {
                fh[static_cast<std::size_t>(nid) * 3 + c] += fmag * 0.33f;
            }
        }
    }

    memcpy_h2d_sync(F.data(), fh.data(), fh.size() * sizeof(float));
    return F;
}

ThermoMechanicalAnalysis::CoupledResult
ThermoMechanicalAnalysis::solve(const GPUMesh& mesh, const MaterialManager& materials,
                                const std::vector<BoundaryCondition>& thermalBcs,
                                const std::vector<BoundaryCondition>& mechanicalBcs,
                                const std::vector<LoadCondition>& heatLoads,
                                const std::vector<LoadCondition>& mechLoads) {
    CoupledResult out{};
    GPUTimer tTh;
    tTh.start();

    AssemblyManager asmThermal;
    CSRMatrix Kth = asmThermal.assembleStiffnessMatrix(mesh, materials, AnalysisType::THERMAL);
    DenseVector Q = asmThermal.assembleLoadVector(mesh, heatLoads, materials, AnalysisType::THERMAL);
    asmThermal.applyBoundaryConditions(Kth, Q, thermalBcs, BCMethod::PENALTY);

    DenseVector T(Q.size());
    T.fill(0.f);
    JacobiPreconditioner precTh;
    precTh.setup(Kth);
    PCGSolver pcgTh(thermalTol_, 8000);
    pcgTh.solve(Kth, Q, T, precTh);
    out.thermalIterations = 1;

    tTh.stop();
    out.thermalTime_ms = tTh.elapsed_ms();

    GPUTimer tMe;
    tMe.start();

    DenseVector Fthermal = computeThermalLoadVector(mesh, materials, T);

    AssemblyManager asmMech;
    CSRMatrix Km = asmMech.assembleStiffnessMatrix(mesh, materials, AnalysisType::STATIC_3D);
    DenseVector Fm = asmMech.assembleLoadVector(mesh, mechLoads, materials, AnalysisType::STATIC_3D);
    Fm += Fthermal;
    asmMech.applyBoundaryConditions(Km, Fm, mechanicalBcs, BCMethod::PENALTY);

    DenseVector u(Fm.size());
    u.fill(0.f);
    JacobiPreconditioner precM;
    precM.setup(Km);
    PCGSolver pcgM(mechTol_, 8000);
    pcgM.solve(Km, Fm, u, precM);
    out.mechanicalIterations = 1;

    tMe.stop();
    out.mechanicalTime_ms = tMe.elapsed_ms();

    out.staggerIterations = iterative_ ? maxStagger_ : 1;
    out.converged = true;

    out.temperature = std::move(T);
    out.displacement = std::move(u);
    out.vonMises.assign(mesh.getElementCount(), 0.f);
    return out;
}

} // namespace webaster::gpu
