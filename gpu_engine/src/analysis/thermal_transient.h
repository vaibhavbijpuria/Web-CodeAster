#pragma once

/**
 * Transient thermal finite-element analysis driver.
 *
 * Governing semi-discrete equation (nodal temperatures T):
 *   C * dT/dt + K * T = Q
 *
 * Backward Euler (implicit, unconditionally stable for linear diffusion):
 *   (C/dt + K) * T_{n+1} = Q_{n+1} + (C/dt) * T_n
 *
 * The capacity matrix C is assembled in consistent (sparse) or lumped (diagonal) form.
 * Lumped capacity integrates cleanly with the existing CSR stiffness assembly by
 * augmenting the diagonal of K with C_i/dt without changing the sparsity pattern.
 *
 * Nonlinear thermal conductivity k(T) is supported via Picard iterations with a
 * convergence criterion on the temperature increment in the L2 norm.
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

enum class ThermalTimeStepMode {
    FIXED,
    ADAPTIVE_BASIC,
};

class ThermalTransientAnalysis {
public:
    struct TimePointSample {
        float time{0.f};
        DenseVector temperature;
    };

    struct TransientThermalResult {
        std::vector<TimePointSample> samples;
        DenseVector finalTemperature;
        int totalLinearSolves{0};
        int totalNonlinearIterations{0};
        float assemblyTime_ms{0.f};
        float solveTime_ms{0.f};
        bool convergedNonlinear{true};
    };

    ThermalTransientAnalysis();

    void setTolerance(float tol) { tolerance_ = tol; }
    void setMaxIterations(int m) { maxIter_ = m; }
    void setTimeStepMode(ThermalTimeStepMode m) { stepMode_ = m; }
    void setFixedTimeStep(float dt) { fixedDt_ = dt; }
    void setAdaptiveBounds(float dtMin, float dtMax) {
        dtMin_ = dtMin;
        dtMax_ = dtMax;
    }
    void setAdaptiveGrowthFactor(float g) { adaptiveGrowth_ = g; }
    void setNonlinearEnabled(bool on) { nonlinearThermal_ = on; }
    void setNonlinearTemperatureTolerance(float tol) { nonlinearTol_ = tol; }
    void setMaxNonlinearIterations(int it) { maxNonlinearIter_ = it; }

    /**
     * Store snapshots when simulation time passes one of the entries (seconds).
     * Times must be non-decreasing; duplicates are ignored after the first hit.
     */
    void setOutputTimes(const std::vector<float>& times) { outputTimes_ = times; }

    /**
     * Full transient solve with AssemblyManager integration for K and Q assembly.
     * Heat loads may vary per step by passing time-dependent loads through the
     * transient driver (loads evaluated at t_{n+1} for the implicit RHS).
     */
    TransientThermalResult solve(const GPUMesh& mesh, const MaterialManager& materials,
                                 const std::vector<BoundaryCondition>& bcs,
                                 const std::vector<LoadCondition>& heatLoads, float tEnd);

private:
    void assembleLumpedThermalCapacity(const GPUMesh& mesh, const MaterialManager& materials,
                                       std::vector<float>& capacityPerNode) const;
    float thermalConductivityAt(int elemId, float avgT, const std::vector<float>& matHost) const;
    CSRMatrix buildEffectiveStiffness(const GPUMesh& mesh, const MaterialManager& materials,
                                      const std::vector<float>& capacityPerNode, float invDt,
                                      float referenceTemperature) const;
    void addDiagonalContribution(CSRMatrix& K, const std::vector<float>& diagAddHost) const;
    void computeRhsWithCapacity(const DenseVector& Q, const std::vector<float>& capacityPerNode,
                                float invDt, const DenseVector& Tn, DenseVector& rhs) const;
    float hostL2Delta(const DenseVector& a, const DenseVector& b) const;
    bool shouldRecordSample(float tPrev, float tCurr, std::size_t& outputIndex) const;

    float tolerance_{1e-6f};
    int maxIter_{8000};

    ThermalTimeStepMode stepMode_{ThermalTimeStepMode::FIXED};
    float fixedDt_{0.01f};
    float dtMin_{1e-6f};
    float dtMax_{1e-2f};
    float adaptiveGrowth_{1.25f};

    bool nonlinearThermal_{false};
    float nonlinearTol_{1e-4f};
    int maxNonlinearIter_{12};

    std::vector<float> outputTimes_;
};

using ThermalTransientResult = ThermalTransientAnalysis::TransientThermalResult;

} // namespace webaster::gpu
