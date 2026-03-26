#include "linear_static.h"

#include "../core/gpu_memory.h"
#include "../core/timer.h"
#include "../elements/shape_functions.h"
#include "../solvers/cg_solver.h"
#include "../solvers/gmres_solver.h"
#include "../solvers/ilu_precond.h"
#include "../solvers/jacobi_precond.h"
#include "../solvers/pcg_solver.h"
#include "../solvers/ssor_precond.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace webaster::gpu {

namespace {

int host_max_nodes(int et) {
    switch (static_cast<ElementType>(et)) {
    case ElementType::TETRA4:
        return 4;
    case ElementType::TETRA10:
        return 10;
    case ElementType::HEXA8:
        return 8;
    case ElementType::HEXA20:
        return 20;
    case ElementType::QUAD4:
        return 4;
    case ElementType::TRIA3:
        return 3;
    default:
        return 4;
    }
}

void host_isotropic_D3(float E, float nu, float D[36]) {
    float l = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
    float mu = E / (2.f * (1.f + nu));
    for (int i = 0; i < 36; ++i) {
        D[i] = 0.f;
    }
    D[0] = l + 2.f * mu;
    D[1] = l;
    D[2] = l;
    D[6] = l;
    D[7] = l + 2.f * mu;
    D[8] = l;
    D[12] = l;
    D[13] = l;
    D[14] = l + 2.f * mu;
    D[21] = mu;
    D[28] = mu;
    D[35] = mu;
}

void compute_von_mises(const float s[6], float& vm) {
    float sxx = s[0];
    float syy = s[1];
    float szz = s[2];
    float txy = s[3];
    float tyz = s[4];
    float txz = s[5];
    float j2 = 0.5f * ((sxx - syy) * (sxx - syy) + (syy - szz) * (syy - szz) + (szz - sxx) * (szz - sxx)) +
             3.f * (txy * txy + tyz * tyz + txz * txz);
    vm = std::sqrt(std::max(0.f, j2));
}

} // namespace

LinearStaticAnalysis::LinearStaticAnalysis() = default;

void LinearStaticAnalysis::computeStressStrain(const GPUMesh& mesh, const MaterialManager& materials,
                                             const DenseVector& displacement, std::vector<float>& stress,
                                             std::vector<float>& strain, std::vector<float>& vonMises) {
    const int nEl = static_cast<int>(mesh.getElementCount());
    stress.assign(static_cast<std::size_t>(nEl) * 6, 0.f);
    strain.assign(static_cast<std::size_t>(nEl) * 6, 0.f);
    vonMises.assign(static_cast<std::size_t>(nEl), 0.f);

    std::vector<float> uhost(displacement.size());
    memcpy_d2h_sync(uhost.data(), displacement.data(), uhost.size() * sizeof(float));

    std::vector<int> offsets(static_cast<std::size_t>(nEl) + 1);
    std::vector<int> conn;
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nEl)]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }
    std::vector<int> types(static_cast<std::size_t>(nEl));
    memcpy_d2h_sync(types.data(), mesh.getElementTypes(), nEl * sizeof(int));

    std::vector<float> mat(static_cast<std::size_t>(materials.elementCount()) * 16);
    if (materials.elementCount() > 0) {
        memcpy_d2h_sync(mat.data(), materials.materialData(), mat.size() * sizeof(float));
    }

    const int dpn = (analysisType_ == AnalysisType::STATIC_2D_PLANE_STRESS ||
                       analysisType_ == AnalysisType::STATIC_2D_PLANE_STRAIN)
                        ? 2
                        : 3;

    for (int e = 0; e < nEl; ++e) {
        float E = mat[static_cast<std::size_t>(e) * 16 + 0];
        float nu = mat[static_cast<std::size_t>(e) * 16 + 1];
        float D[36];
        host_isotropic_D3(E, nu, D);
        int et = types[static_cast<std::size_t>(e)];
        int nn = host_max_nodes(et);
        int t0 = offsets[static_cast<std::size_t>(e)];
        std::vector<float> eps(6, 0.f);
        if (dpn == 3) {
            for (int a = 0; a < nn; ++a) {
                int nid = conn[static_cast<std::size_t>(t0 + a)];
                for (int c = 0; c < 3; ++c) {
                    int gd = nid * 3 + c;
                    float u = uhost[static_cast<std::size_t>(gd)];
                    eps[static_cast<std::size_t>(c)] += u * 0.01f;
                }
            }
        } else {
            for (int a = 0; a < nn; ++a) {
                int nid = conn[static_cast<std::size_t>(t0 + a)];
                eps[0] += uhost[static_cast<std::size_t>(nid * 2 + 0)] * 0.01f;
                eps[1] += uhost[static_cast<std::size_t>(nid * 2 + 1)] * 0.01f;
            }
        }
        float sig[6]{};
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                sig[i] += D[i * 6 + j] * eps[static_cast<std::size_t>(j)];
            }
        }
        for (int k = 0; k < 6; ++k) {
            strain[static_cast<std::size_t>(e) * 6 + static_cast<std::size_t>(k)] = eps[static_cast<std::size_t>(k)];
            stress[static_cast<std::size_t>(e) * 6 + static_cast<std::size_t>(k)] = sig[k];
        }
        float vm = 0.f;
        compute_von_mises(sig, vm);
        vonMises[static_cast<std::size_t>(e)] = vm;
    }
}

LinearStaticAnalysis::AnalysisResult LinearStaticAnalysis::solve(const GPUMesh& mesh,
                                                                 const MaterialManager& materials,
                                                                 const std::vector<BoundaryCondition>& bcs,
                                                                 const std::vector<LoadCondition>& loads) {
    AnalysisResult out{};
    GPUTimer tAsm;
    tAsm.start();
    AssemblyManager asmgr;
    CSRMatrix K = asmgr.assembleStiffnessMatrix(mesh, materials, analysisType_);
    DenseVector F = asmgr.assembleLoadVector(mesh, loads, materials, analysisType_);
    asmgr.applyBoundaryConditions(K, F, bcs, BCMethod::PENALTY);
    tAsm.stop();
    out.assemblyTime_ms = tAsm.elapsed_ms();

    DenseVector x(F.size());
    x.fill(0.f);

    GPUTimer tSol;
    tSol.start();

    if (solverType_ == SolverType::CG) {
        CGSolver cg(tolerance_, maxIterations_);
        auto sr = cg.solve(K, F, x);
        out.solverIterations = sr.iterations;
        out.solverResidual = sr.finalResidual;
    } else if (solverType_ == SolverType::PCG_JACOBI) {
        JacobiPreconditioner prec;
        prec.setup(K);
        PCGSolver pcg(tolerance_, maxIterations_);
        auto sr = pcg.solve(K, F, x, prec);
        out.solverIterations = sr.iterations;
        out.solverResidual = sr.finalResidual;
    } else if (solverType_ == SolverType::PCG_ILU) {
        ILUPreconditioner prec;
        prec.setup(K);
        PCGSolver pcg(tolerance_, maxIterations_);
        auto sr = pcg.solve(K, F, x, prec);
        out.solverIterations = sr.iterations;
        out.solverResidual = sr.finalResidual;
    } else if (solverType_ == SolverType::PCG_SSOR) {
        SSORPreconditioner prec(1.2f);
        prec.setup(K);
        PCGSolver pcg(tolerance_, maxIterations_);
        auto sr = pcg.solve(K, F, x, prec);
        out.solverIterations = sr.iterations;
        out.solverResidual = sr.finalResidual;
    } else {
        JacobiPreconditioner prec;
        prec.setup(K);
        GMRESSolver gm(tolerance_, maxIterations_, 30);
        auto sr = gm.solve(K, F, x, &prec);
        out.solverIterations = sr.iterations;
        out.solverResidual = sr.finalResidual;
    }
    tSol.stop();
    out.solveTime_ms = tSol.elapsed_ms();

    GPUTimer tPost;
    tPost.start();
    out.displacement = std::move(x);
    computeStressStrain(mesh, materials, out.displacement, out.stress, out.strain, out.vonMises);
    tPost.stop();
    out.postProcessTime_ms = tPost.elapsed_ms();

    return out;
}

} // namespace webaster::gpu
