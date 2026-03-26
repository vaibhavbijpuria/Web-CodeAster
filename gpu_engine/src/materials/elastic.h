#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

/** Voigt order: 11, 22, 33, 12, 23, 13 — D row-major 36 entries (6x6). */
__device__ void computeIsotropicElasticity3D(float E, float nu, float D[36]);

/** Orthotropic: props = {E1,E2,E3, nu12,nu13,nu23, G12,G13,G23} */
__device__ void computeOrthotropicElasticity3D(const float props[9], float D[36]);

__device__ void computePlaneStressD(float E, float nu, float D[9]);
__device__ void computePlaneStrainD(float E, float nu, float D[9]);
__device__ void computeAxisymmetricD(float E, float nu, float D[16]);

__device__ void computeThermalStrainVector(float alpha, float dT, int dim, float eps_th[6]);

/** Legacy 6x6 matrix layout (used by older assembly snippets). */
__device__ void computeIsotropicD(float E, float nu, float D[6][6]);

__device__ void D6x6_from_flat(const float Df[36], float D[6][6]);

} // namespace webaster::gpu
