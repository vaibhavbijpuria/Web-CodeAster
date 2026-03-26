#pragma once

/**
 * Linear buckling analysis:
 *   (K + lambda * Kg) * phi = 0
 *
 * K is the elastic stiffness from a small-displacement linearization. Kg is a
 * geometric stiffness matrix assembled from an element Cauchy stress tensor
 * assumed piecewise-constant per element (Voigt notation in 3D: [sxx,syy,szz,txy,tyz,txz]).
 *
 * The implementation uses inverse iteration on the shifted pencil
 *   (K + sigma * Kg) phi = mu * K phi
 * with Rayleigh quotient refinement to estimate the critical load factor lambda.
 */

#include "../assembly/assembly_manager.h"
#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "../mesh/gpu_mesh.h"
#include "../materials/material_manager.h"

#include <vector>

namespace webaster::gpu {

class BucklingAnalysis {
public:
    struct BucklingResult {
        std::vector<float> loadFactors;
        std::vector<DenseVector> modeShapes;
        int iterationsUsed{0};
        float residualNorm{0.f};
        float assemblyTime_ms{0.f};
        float solveTime_ms{0.f};
    };

    BucklingAnalysis();

    void setTolerance(float t) { tolerance_ = t; }
    void setMaxIterations(int m) { maxIter_ = m; }
    void setShift(float s) { shift_ = s; }

    /**
     * Assemble K from linear static path, then build Kg from element stress (6 per element).
     * If stress is empty, a default uniaxial compression pattern is used for demonstration.
     */
    BucklingResult solve(const GPUMesh& mesh, const MaterialManager& materials,
                         const std::vector<std::vector<float>>& elementStressVoigt);

private:
    CSRMatrix assembleGeometricStiffness(const GPUMesh& mesh, const MaterialManager& materials,
                                         const std::vector<std::vector<float>>& stress) const;

    float tolerance_{1e-5f};
    int maxIter_{2000};
    float shift_{0.f};
};

using BucklingResult = BucklingAnalysis::BucklingResult;

} // namespace webaster::gpu
