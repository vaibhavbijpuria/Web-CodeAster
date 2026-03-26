#pragma once

/**
 * Explicit transient dynamics using the central difference time integrator with a
 * diagonal (lumped) mass matrix for fast per-step updates:
 *
 *   u_{n+1} = 2*u_n - u_{n-1} + dt^2 * M_lumped^{-1} * ( F_ext - K*u_n - F_damp - F_contact )
 *
 * Rayleigh damping is applied at the force level as C*u ≈ alpha*M*u + beta*K*u with
 * beta*K*u realized via an SpMV each step. Artificial bulk viscosity is added as an
 * extra nodal damping term proportional to dilatational rate for shock stabilization.
 *
 * Stability requires dt <= dt_crit with dt_crit ≈ L_min / c, where c is an effective
 * wave speed sqrt(E/rho) and L_min is a mesh length scale derived from element extent.
 */

#include "../assembly/assembly_manager.h"
#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "../mesh/gpu_mesh.h"
#include "../materials/material_manager.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

struct DynamicExplicitConfig {
    float densityScale{1.f};
    float rayleighAlpha{0.f};
    float rayleighBeta{0.f};
    float artificialViscosity{0.02f};
    float safetyFactor{0.8f};
    bool useAutomaticTimeStep{true};
    float userTimeStep{1e-6f};
    int maxSteps{100000};
    float totalTime{1e-3f};
    bool enableContact{false};
    float contactPenalty{1e12f};
    float contactGap{0.f};
};

struct DynamicExplicitEnergy {
    float kinetic{0.f};
    float potential{0.f};
    float dissipated{0.f};
    float externalWork{0.f};
};

class DynamicExplicitAnalysis {
public:
    struct ExplicitResult {
        std::vector<DenseVector> displacementHistory;
        std::vector<float> timeStamps;
        std::vector<DynamicExplicitEnergy> energyHistory;
        float criticalTimeStep{0.f};
        float usedTimeStep{0.f};
        int stepsTaken{0};
        float totalWallTime_ms{0.f};
    };

    DynamicExplicitAnalysis();

    void setConfig(const DynamicExplicitConfig& c) { cfg_ = c; }
    const DynamicExplicitConfig& config() const { return cfg_; }

    ExplicitResult solve(const GPUMesh& mesh, const MaterialManager& materials,
                         const std::vector<BoundaryCondition>& bcs, const std::vector<LoadCondition>& loads);

private:
    void assembleLumpedMassDiagonal(const GPUMesh& mesh, const MaterialManager& materials,
                                    DenseVector& lumped) const;
    float estimateMinElementLength(const GPUMesh& mesh) const;
    float estimateWaveSpeed(const MaterialManager& materials) const;
    float computeCriticalTimeStep(float Lmin, float cWave) const;
    void applyPenaltyBCsToVectors(const std::vector<BoundaryCondition>& bcs, const DenseVector& u,
                                  DenseVector& maskPinned, std::vector<int>& hostDofs) const;
    void computeInternalForce(const CSRMatrix& K, const DenseVector& u, DenseVector& fInt) const;
    void addRayleighDamping(const CSRMatrix& K, const DenseVector& Mdiag, const DenseVector& u,
                            const DenseVector& v, DenseVector& fDamp) const;
    void addArtificialViscosity(const GPUMesh& mesh, const DenseVector& uPrev, const DenseVector& uCurr,
                               DenseVector& fAux) const;
    void contactPenalties(const GPUMesh& mesh, const DenseVector& u, DenseVector& fContact) const;
    DynamicExplicitEnergy computeEnergy(const CSRMatrix& K, const DenseVector& Mdiag, const DenseVector& u,
                                        const DenseVector& v, const DenseVector& fExt) const;

    DynamicExplicitConfig cfg_;
};

using DynamicExplicitResult = DynamicExplicitAnalysis::ExplicitResult;

} // namespace webaster::gpu
