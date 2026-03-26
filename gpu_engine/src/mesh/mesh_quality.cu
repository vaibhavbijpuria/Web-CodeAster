#include "mesh_quality.h"

#include "../core/error_handler.h"
#include "../core/gpu_memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace webaster::gpu {

namespace {

__global__ void quality_tet_kernel(const float* coords, const int* off, const int* conn, const int* types,
                                 float* aspect, float* jdet, float* skew, int nElem) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    (void)types;
    if (e >= nElem) {
        return;
    }
    int t0 = off[e];
    int t1 = off[e + 1];
    if (t1 - t0 < 4) {
        aspect[e] = jdet[e] = skew[e] = 0.f;
        return;
    }
    int i0 = conn[t0 + 0];
    int i1 = conn[t0 + 1];
    int i2 = conn[t0 + 2];
    int i3 = conn[t0 + 3];
    float x0 = coords[3 * i0 + 0], y0 = coords[3 * i0 + 1], z0 = coords[3 * i0 + 2];
    float x1 = coords[3 * i1 + 0], y1 = coords[3 * i1 + 1], z1 = coords[3 * i1 + 2];
    float x2 = coords[3 * i2 + 0], y2 = coords[3 * i2 + 1], z2 = coords[3 * i2 + 2];
    float x3 = coords[3 * i3 + 0], y3 = coords[3 * i3 + 1], z3 = coords[3 * i3 + 2];
    float J[3][3] = {{x1 - x0, x2 - x0, x3 - x0}, {y1 - y0, y2 - y0, y3 - y0}, {z1 - z0, z2 - z0, z3 - z0}};
    float det = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
                J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
    jdet[e] = det;
    float e0 = sqrtf((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) + (z1 - z0) * (z1 - z0));
    float e1 = sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
    float e2 = sqrtf((x0 - x2) * (x0 - x2) + (y0 - y2) * (y0 - y2) + (z0 - z2) * (z0 - z2));
    float emax = fmaxf(fmaxf(e0, e1), e2);
    float emin = fminf(fminf(e0, e1), e2);
    aspect[e] = (emin > 1e-20f) ? (emax / emin) : 0.f;
    float s = fabsf(det) / (emax * emax * emax + 1e-20f);
    skew[e] = 1.f - fmaxf(0.f, fminf(1.f, s));
}

} // namespace

MeshQuality::MeshQuality() = default;

MeshQuality::~MeshQuality() {
    free_device();
}

void MeshQuality::free_device() {
    device_free(aspect_);
    device_free(jdet_);
    device_free(skew_);
    aspect_ = jdet_ = skew_ = nullptr;
}

MeshQuality::MeshQuality(MeshQuality&& other) noexcept
    : aspect_(other.aspect_), jdet_(other.jdet_), skew_(other.skew_), nElements_(other.nElements_),
      aspectStats_(other.aspectStats_), jacobianStats_(other.jacobianStats_),
      skewStats_(other.skewStats_) {
    other.aspect_ = nullptr;
    other.jdet_ = nullptr;
    other.skew_ = nullptr;
    other.nElements_ = 0;
}

MeshQuality& MeshQuality::operator=(MeshQuality&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_device();
    aspect_ = other.aspect_;
    jdet_ = other.jdet_;
    skew_ = other.skew_;
    nElements_ = other.nElements_;
    aspectStats_ = other.aspectStats_;
    jacobianStats_ = other.jacobianStats_;
    skewStats_ = other.skewStats_;
    other.aspect_ = nullptr;
    other.jdet_ = nullptr;
    other.skew_ = nullptr;
    other.nElements_ = 0;
    return *this;
}

void MeshQuality::compute_stats(const float* hostData, std::size_t n, QualityStats& out) {
    if (n == 0) {
        out = {};
        return;
    }
    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        float v = hostData[i];
        mn = std::min(mn, v);
        mx = std::max(mx, v);
        sum += static_cast<double>(v);
    }
    out.minValue = mn;
    out.maxValue = mx;
    out.meanValue = static_cast<float>(sum / static_cast<double>(n));
}

void MeshQuality::evaluate(const GPUMesh& mesh) {
    free_device();
    nElements_ = mesh.getElementCount();
    if (nElements_ == 0) {
        return;
    }
    aspect_ = static_cast<float*>(device_alloc(nElements_ * sizeof(float)));
    jdet_ = static_cast<float*>(device_alloc(nElements_ * sizeof(float)));
    skew_ = static_cast<float*>(device_alloc(nElements_ * sizeof(float)));
    int threads = 256;
    int blocks = static_cast<int>((nElements_ + threads - 1) / threads);
    quality_tet_kernel<<<blocks, threads>>>(mesh.getNodeCoords(), mesh.getElementOffsets(),
                                            mesh.getElementConnectivity(), mesh.getElementTypes(), aspect_, jdet_,
                                            skew_, static_cast<int>(nElements_));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hA(nElements_), hJ(nElements_), hS(nElements_);
    memcpy_d2h_sync(hA.data(), aspect_, nElements_ * sizeof(float));
    memcpy_d2h_sync(hJ.data(), jdet_, nElements_ * sizeof(float));
    memcpy_d2h_sync(hS.data(), skew_, nElements_ * sizeof(float));
    compute_stats(hA.data(), nElements_, aspectStats_);
    compute_stats(hJ.data(), nElements_, jacobianStats_);
    compute_stats(hS.data(), nElements_, skewStats_);
}

} // namespace webaster::gpu
