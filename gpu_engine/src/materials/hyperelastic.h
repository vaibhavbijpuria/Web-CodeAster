#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

__device__ void computeNeoHookeanStress(const float F[9], float mu, float lambda, float S[9]);

__device__ void computeMooneyRivlinStress(const float F[9], float C10, float C01, float D1, float S[9]);

__device__ void computeDeformationGradient(const float dNdx[][3], const float u[][3], int nNodes, float F[9]);

__device__ void rightCauchyGreen(const float F[9], float C[9]);

__device__ void greenLagrangeStrain(const float C[9], float E[9]);

__device__ void computeNeoHookeanTangent(const float F[9], float mu, float lambda, float CC[81]);

} // namespace webaster::gpu
