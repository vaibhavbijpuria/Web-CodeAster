#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

__device__ float vonMisesStress(const float sigma[6]);

__device__ void deviatoricStress(const float sigma[6], float dev[6]);

__device__ void vonMisesReturnMapping(const float trial[6], float sigma_y, float H, float G, float* eps_p,
                                      float sigma[6], float* deps_p);

__device__ void computeConsistentTangent(const float sigma[6], float sigma_y, float H, float eps_p, float G, float K,
                                         float Dep[36]);

__device__ void druckerPragerReturnMapping(const float trial[6], float cohesion, float friction, float Kbulk, float G,
                                           float sigma[6]);

__device__ float isotropicHardeningCurve(float eps_p, const float* table, int n_points);

} // namespace webaster::gpu
