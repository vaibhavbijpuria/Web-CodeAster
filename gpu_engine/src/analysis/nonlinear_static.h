#pragma once

#include "../assembly/assembly_manager.h"
#include "../core/dense_vector.h"
#include "../mesh/gpu_mesh.h"
#include "../materials/material_manager.h"

#include <vector>

namespace webaster::gpu {

class NonlinearStaticAnalysis {
public:
    struct StepResult {
        DenseVector displacement;
        float loadFactor{0.f};
        int newtonIterations{0};
        float residualNorm{0.f};
        bool converged{false};
    };

    struct NonlinearResult {
        std::vector<StepResult> steps;
        DenseVector finalDisplacement;
        std::vector<float> finalStress;
        float totalTime_ms{0.f};
    };

    NonlinearStaticAnalysis();

    void setLoadIncrements(int n) { loadIncrements_ = n; }
    void setNewtonTolerance(float t) { newtonTol_ = t; }
    void setMaxNewtonIterations(int m) { maxNewtonIter_ = m; }
    void setUseArcLength(bool u) { useArcLength_ = u; }
    void setAutomaticStepReduction(bool v) { autoStepReduction_ = v; }

    NonlinearResult solve(const GPUMesh& mesh, const MaterialManager& materials,
                          const std::vector<BoundaryCondition>& bcs, const std::vector<LoadCondition>& refLoads);

private:
    float computeResidualNorm(const DenseVector& R) const;

    int loadIncrements_{10};
    float newtonTol_{1e-4f};
    int maxNewtonIter_{25};
    bool useArcLength_{false};
    bool autoStepReduction_{true};
};

using NonlinearStaticResult = NonlinearStaticAnalysis::NonlinearResult;

} // namespace webaster::gpu
