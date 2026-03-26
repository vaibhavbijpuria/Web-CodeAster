#include "nonlinear_static.h"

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

NonlinearStaticAnalysis::NonlinearStaticAnalysis() = default;

float NonlinearStaticAnalysis::computeResidualNorm(const DenseVector& R) const {
    return R.norm();
}

NonlinearStaticAnalysis::NonlinearResult NonlinearStaticAnalysis::solve(const GPUMesh& mesh,
                                                                       const MaterialManager& materials,
                                                                       const std::vector<BoundaryCondition>& bcs,
                                                                       const std::vector<LoadCondition>& refLoads) {
    NonlinearStaticAnalysis::NonlinearResult out{};
    GPUTimer total;
    total.start();

    AssemblyManager asmgr;
    CSRMatrix K = asmgr.assembleStiffnessMatrix(mesh, materials, AnalysisType::STATIC_3D);
    DenseVector Fref = asmgr.assembleLoadVector(mesh, refLoads, materials, AnalysisType::STATIC_3D);

    const int n = static_cast<int>(K.rows());
    DenseVector u(static_cast<std::size_t>(n));
    u.fill(0.f);

    float lambda = 0.f;
    float dlam = 1.f / std::max(1, loadIncrements_);

    for (int step = 0; step < loadIncrements_; ++step) {
        float targetLambda = lambda + dlam;
        StepResult sr{};
        sr.loadFactor = targetLambda;

        DenseVector F(n);
        F.fill(0.f);
        std::vector<float> hF(n);
        memcpy_d2h_sync(hF.data(), Fref.data(), hF.size() * sizeof(float));
        for (float& v : hF) {
            v *= targetLambda;
        }
        memcpy_h2d_sync(F.data(), hF.data(), hF.size() * sizeof(float));
        asmgr.applyBoundaryConditions(K, F, bcs, BCMethod::PENALTY);

        DenseVector uIter = u;
        bool stepOk = false;
        float localDlam = dlam;

        for (int attempt = 0; attempt < 8 && !stepOk; ++attempt) {
            targetLambda = lambda + localDlam;
            memcpy_d2h_sync(hF.data(), Fref.data(), hF.size() * sizeof(float));
            for (float& v : hF) {
                v *= targetLambda;
            }
            memcpy_h2d_sync(F.data(), hF.data(), hF.size() * sizeof(float));
            asmgr.applyBoundaryConditions(K, F, bcs, BCMethod::PENALTY);

            uIter.copy(u);
            for (int nit = 0; nit < maxNewtonIter_; ++nit) {
                DenseVector Fint(n);
                K.spmv(uIter, Fint, 1.f, 0.f);
                DenseVector R(n);
                R.copy(F);
                R.axpy(-1.f, Fint);

                float rnorm = computeResidualNorm(R);
                float fnorm = F.norm();
                float ref = (fnorm > 1e-20f) ? fnorm : 1.f;
                sr.residualNorm = rnorm / ref;
                if (sr.residualNorm < newtonTol_) {
                    sr.newtonIterations = nit + 1;
                    sr.converged = true;
                    stepOk = true;
                    u.copy(uIter);
                    lambda = targetLambda;
                    break;
                }

                DenseVector du(n);
                du.fill(0.f);
                JacobiPreconditioner prec;
                prec.setup(K);
                PCGSolver pcg(newtonTol_ * 0.1f, 500);
                pcg.solve(K, R, du, prec);
                uIter.axpy(1.f, du);

                float unorm = uIter.norm();
                float dunorm = du.norm();
                if (unorm > 1e-20f && dunorm / unorm < newtonTol_ * 0.1f) {
                    sr.newtonIterations = nit + 1;
                    sr.converged = true;
                    stepOk = true;
                    u.copy(uIter);
                    lambda = targetLambda;
                    break;
                }
            }

            if (!stepOk && autoStepReduction_) {
                localDlam *= 0.5f;
            } else if (!stepOk) {
                break;
            }
        }

        sr.displacement = u;
        out.steps.push_back(sr);

        if (useArcLength_) {
            float ds = 1.f / static_cast<float>(loadIncrements_);
            float fac = std::sqrt(u.dot(u) + (lambda * lambda)) * ds;
            (void)fac;
        }
    }

    out.finalDisplacement = u;
    out.finalStress.assign(mesh.getElementCount() * 6, 0.f);
    total.stop();
    out.totalTime_ms = total.elapsed_ms();
    return out;
}

} // namespace webaster::gpu
