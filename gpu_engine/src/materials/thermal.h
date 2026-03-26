#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

__device__ void computeIsotropicConductivity(float k, float K[9]);

__device__ void computeOrthotropicConductivity(float kx, float ky, float kz, float K[9]);

__device__ float computeTemperatureDependentProperty(float T, const float* table, int n_pairs);

__device__ float computeSpecificHeat(float Cp);

} // namespace webaster::gpu
