#pragma once

#include "shape_functions.h"

#include <cuda_runtime.h>

namespace webaster::gpu {

__device__ int getElementMassSize(ElementType et);

__global__ void computeConsistentMass(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                      const int* elem_types, const float* density, float* elem_M, int nElements,
                                      int massSize, int gaussOrder);

__global__ void computeLumpedMass(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                  const int* elem_types, const float* density, float* elem_M, int nElements,
                                  int massSize, int gaussOrder);

} // namespace webaster::gpu
