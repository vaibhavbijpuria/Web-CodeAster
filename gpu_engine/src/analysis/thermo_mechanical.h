#pragma once

/**
 * Coupled thermo-mechanical analysis with sequential and optionally iterative
 * staggering between thermal diffusion and mechanical equilibrium:
 *
 *   (1) Thermal:  K_th * T = Q
 *   (2) Thermal strain load: F_th = sum_e integral B^T * D * alpha * (T - T_ref) dV
 *   (3) Mechanical: K * u = F_mech + F_th
 *
 * Iterative coupling repeats (1)-(3) until temperature and displacement increments fall
 * below tolerances (weak two-way coupling through temperature-dependent properties
 * can be enabled via flags).
 */

#include "../assembly/assembly_manager.h"
#include "../core/dense_vector.h"
#include "../mesh/gpu_mesh.h"
#include "../materials/material_manager.h"

#include <vector>

namespace webaster::gpu {

class ThermoMechanicalAnalysis {
public:
    struct CoupledResult {
        DenseVector temperature;
        DenseVector displacement;
        std::vector<float> vonMises;
        int thermalIterations{0};
        int mechanicalIterations{0};
        int staggerIterations{0};
        float thermalTime_ms{0.f};
        float mechanicalTime_ms{0.f};
        bool converged{true};
    };

    ThermoMechanicalAnalysis();

    void setThermalTolerance(float t) { thermalTol_ = t; }
    void setMechanicalTolerance(float t) { mechTol_ = t; }
    void setMaxStaggerIterations(int n) { maxStagger_ = n; }
    void setIterativeCoupling(bool on) { iterative_ = on; }
    void setReferenceTemperature(float t0) { tRef_ = t0; }
    void setThermalExpansion(float alpha) { alphaCTE_ = alpha; }

    CoupledResult solve(const GPUMesh& mesh, const MaterialManager& materials,
                        const std::vector<BoundaryCondition>& thermalBcs,
                        const std::vector<BoundaryCondition>& mechanicalBcs,
                        const std::vector<LoadCondition>& heatLoads,
                        const std::vector<LoadCondition>& mechLoads);

private:
    DenseVector computeThermalLoadVector(const GPUMesh& mesh, const MaterialManager& materials,
                                         const DenseVector& T) const;

    float thermalTol_{1e-4f};
    float mechTol_{1e-4f};
    int maxStagger_{8};
    bool iterative_{false};
    float tRef_{0.f};
    float alphaCTE_{1.2e-5f};
};

using ThermoMechanicalResult = ThermoMechanicalAnalysis::CoupledResult;

} // namespace webaster::gpu
