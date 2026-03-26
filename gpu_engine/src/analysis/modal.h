#pragma once

#include "../assembly/assembly_manager.h"
#include "../core/dense_vector.h"
#include "../mesh/gpu_mesh.h"
#include "../materials/material_manager.h"

#include <vector>

namespace webaster::gpu {

class ModalAnalysis {
public:
    struct ModalResult {
        std::vector<float> eigenvalues;
        std::vector<DenseVector> eigenvectors;
        std::vector<float> massParticipation;
        int iterationsUsed{0};
    };

    ModalAnalysis();

    void setTolerance(float t) { tolerance_ = t; }
    void setMaxIterations(int m) { maxIter_ = m; }
    void setShift(float sigma) { shift_ = sigma; }

    ModalResult solve(const GPUMesh& mesh, const MaterialManager& materials, int numModes);

private:
    void assembleLumpedMassDiagonal(const GPUMesh& mesh, const MaterialManager& materials, DenseVector& lumped) const;
    float rayleighQuotient(const CSRMatrix& K, const DenseVector& Mdiag, const DenseVector& x) const;
    float vectorMnormSq(const DenseVector& x, const DenseVector& Mdiag) const;

    float tolerance_{1e-6f};
    int maxIter_{5000};
    float shift_{0.f};
};

using ModalResult = ModalAnalysis::ModalResult;

} // namespace webaster::gpu
