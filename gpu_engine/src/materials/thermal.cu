#include "thermal.h"

namespace webaster::gpu {

__device__ void computeIsotropicConductivity(float k, float K[9]) {
    for (int i = 0; i < 9; ++i) {
        K[i] = 0.f;
    }
    K[0] = k;
    K[4] = k;
    K[8] = k;
}

__device__ void computeOrthotropicConductivity(float kx, float ky, float kz, float K[9]) {
    for (int i = 0; i < 9; ++i) {
        K[i] = 0.f;
    }
    K[0] = kx;
    K[4] = ky;
    K[8] = kz;
}

__device__ float computeTemperatureDependentProperty(float T, const float* table, int n_pairs) {
    if (n_pairs < 1 || table == nullptr) {
        return 0.f;
    }
    int stride = 2;
    if (T <= table[0]) {
        return table[1];
    }
    if (T >= table[(n_pairs - 1) * stride]) {
        return table[(n_pairs - 1) * stride + 1];
    }
    for (int i = 0; i < n_pairs - 1; ++i) {
        float t0 = table[i * stride + 0];
        float t1 = table[(i + 1) * stride + 0];
        if (T >= t0 && T <= t1) {
            float v0 = table[i * stride + 1];
            float v1 = table[(i + 1) * stride + 1];
            float a = (T - t0) / (t1 - t0);
            return v0 + a * (v1 - v0);
        }
    }
    return table[(n_pairs - 1) * stride + 1];
}

__device__ float computeSpecificHeat(float Cp) {
    return Cp;
}

} // namespace webaster::gpu
