#pragma once

/**
 * Harmonic (frequency-domain) response analysis for viscously damped systems:
 *   (-omega^2 * M + i*omega*C + K) * U(omega) = F(omega)
 *
 * Implemented using a 2x2 real block expansion of complex arithmetic or direct
 * complex-vector operations on GPU (see core/complex_vector.h).
 *
 * Modes:
 *   DIRECT: assemble K, M, C and solve the complex system per frequency.
 *   MODAL:  use modal superposition with precomputed undamped modes (eigenvectors of K*phi = w^2*M*phi).
 */

#include "../assembly/assembly_manager.h"
#include "../core/complex_vector.h"
#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "../mesh/gpu_mesh.h"
#include "../materials/material_manager.h"

#include <vector>

namespace webaster::gpu {

enum class HarmonicResponseMethod { DIRECT, MODAL_SUPERPOSITION };

class HarmonicResponseAnalysis {
public:
    struct HarmonicSample {
        float frequencyHz{0.f};
        ComplexVector displacement;
        std::vector<float> magnitude;
        std::vector<float> phaseRad;
    };

    struct HarmonicResult {
        std::vector<HarmonicSample> samples;
        std::vector<float> frequenciesHz;
        float assemblyTime_ms{0.f};
        float solveTime_ms{0.f};
    };

    HarmonicResponseAnalysis();

    void setMethod(HarmonicResponseMethod m) { method_ = m; }
    void setRayleighDamping(float alpha, float beta) {
        alphaRayleigh_ = alpha;
        betaRayleigh_ = beta;
    }
    void setFrequencySweep(float fMinHz, float fMaxHz, int nPoints) {
        fMinHz_ = fMinHz;
        fMaxHz_ = fMaxHz;
        nFreq_ = nPoints;
    }

    HarmonicResult solve(const GPUMesh& mesh, const MaterialManager& materials,
                         const std::vector<BoundaryCondition>& bcs, const std::vector<LoadCondition>& loads);

    HarmonicResult solveModalSuperposition(const GPUMesh& mesh, const MaterialManager& materials,
                                           const std::vector<float>& frequenciesHz,
                                           const std::vector<DenseVector>& modeShapes,
                                           const std::vector<float>& modeFrequenciesHz,
                                           const DenseVector& modalLoadFactors);

private:
    void assembleLumpedMassDiagonal(const GPUMesh& mesh, const MaterialManager& materials,
                                    DenseVector& lumped) const;
    CSRMatrix buildAugmentedDampedSystem(const CSRMatrix& K, const DenseVector& Mdiag, float omega, float alpha,
                                         float beta) const;

    HarmonicResponseMethod method_{HarmonicResponseMethod::DIRECT};
    float alphaRayleigh_{0.f};
    float betaRayleigh_{0.0001f};
    float fMinHz_{1.f};
    float fMaxHz_{1000.f};
    int nFreq_{64};
};

using HarmonicResult = HarmonicResponseAnalysis::HarmonicResult;

} // namespace webaster::gpu
