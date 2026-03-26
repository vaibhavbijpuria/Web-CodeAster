#pragma once

#include "gpu_mesh.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace webaster::gpu {

struct QualityStats {
    float minValue{0.f};
    float maxValue{0.f};
    float meanValue{0.f};
};

class MeshQuality {
public:
    MeshQuality();
    ~MeshQuality();

    MeshQuality(const MeshQuality&) = delete;
    MeshQuality& operator=(const MeshQuality&) = delete;

    MeshQuality(MeshQuality&& other) noexcept;
    MeshQuality& operator=(MeshQuality&& other) noexcept;

    void evaluate(const GPUMesh& mesh);

    const float* getAspectRatio() const { return aspect_; }
    const float* getJacobianDet() const { return jdet_; }
    const float* getSkewness() const { return skew_; }

    QualityStats getAspectStatistics() const { return aspectStats_; }
    QualityStats getJacobianStatistics() const { return jacobianStats_; }
    QualityStats getSkewnessStatistics() const { return skewStats_; }

    std::size_t getElementCount() const { return nElements_; }

private:
    void free_device();
    void compute_stats(const float* data, std::size_t n, QualityStats& out);

    float* aspect_{nullptr};
    float* jdet_{nullptr};
    float* skew_{nullptr};
    std::size_t nElements_{0};

    QualityStats aspectStats_{};
    QualityStats jacobianStats_{};
    QualityStats skewStats_{};
};

} // namespace webaster::gpu
