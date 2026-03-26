#pragma once

#include "../assembly/assembly_manager.h"
#include "../core/dense_vector.h"
#include "../mesh/gpu_mesh.h"
#include "../materials/material_manager.h"

#include <vector>

namespace webaster::gpu {

enum class SolverType { CG, PCG_JACOBI, PCG_ILU, PCG_SSOR, GMRES };

class LinearStaticAnalysis {
public:
    struct AnalysisResult {
        DenseVector displacement;
        std::vector<float> stress;
        std::vector<float> strain;
        std::vector<float> vonMises;
        int solverIterations{0};
        float solverResidual{0.f};
        float assemblyTime_ms{0.f};
        float solveTime_ms{0.f};
        float postProcessTime_ms{0.f};
    };

    LinearStaticAnalysis();

    void setSolverType(SolverType type) { solverType_ = type; }
    void setTolerance(float tol) { tolerance_ = tol; }
    void setMaxIterations(int maxIter) { maxIterations_ = maxIter; }
    void setAnalysisType(AnalysisType t) { analysisType_ = t; }

    AnalysisResult solve(const GPUMesh& mesh, const MaterialManager& materials,
                         const std::vector<BoundaryCondition>& bcs, const std::vector<LoadCondition>& loads);

private:
    void computeStressStrain(const GPUMesh& mesh, const MaterialManager& materials, const DenseVector& displacement,
                             std::vector<float>& stress, std::vector<float>& strain, std::vector<float>& vonMises);

    SolverType solverType_{SolverType::PCG_JACOBI};
    float tolerance_{1e-6f};
    int maxIterations_{5000};
    AnalysisType analysisType_{AnalysisType::STATIC_3D};
};

using LinearStaticResult = LinearStaticAnalysis::AnalysisResult;

} // namespace webaster::gpu
