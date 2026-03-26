#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

__global__ void computeThermalConductivity(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                         const int* elem_types, const float* mat_thermal, float* elem_K, int nElements,
                                         int dofPerElem, int gaussOrder);

__global__ void computeHeatCapacity(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                    const int* elem_types, const float* mat_thermal, float* elem_C, int nElements,
                                    int dofPerElem, int gaussOrder);

} // namespace webaster::gpu
