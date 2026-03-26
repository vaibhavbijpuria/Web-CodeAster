#pragma once

#include "../assembly/assembly_manager.h"
#include "../core/dense_vector.h"
#include "../mesh/gpu_mesh.h"
#include "../materials/material_manager.h"

#include <vector>

namespace webaster::gpu {

class ThermalSteadyAnalysis {
public:
    struct ThermalResult {
        DenseVector temperature;
        std::vector<float> heatFlux;
        int solverIterations{0};
        float solverResidual{0.f};
        float assemblyTime_ms{0.f};
        float solveTime_ms{0.f};
    };

    ThermalSteadyAnalysis();

    void setTolerance(float t) { tolerance_ = t; }
    void setMaxIterations(int m) { maxIter_ = m; }

    ThermalResult solve(const GPUMesh& mesh, const MaterialManager& materials,
                        const std::vector<BoundaryCondition>& bcs, const std::vector<LoadCondition>& heatLoads);

private:
    void computeHeatFlux(const GPUMesh& mesh, const MaterialManager& materials, const DenseVector& T,
                         std::vector<float>& flux);

    float tolerance_{1e-6f};
    int maxIter_{5000};
};

using ThermalSteadyResult = ThermalSteadyAnalysis::ThermalResult;

} // namespace webaster::gpu
