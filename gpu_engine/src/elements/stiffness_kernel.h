#pragma once

#include "shape_functions.h"

#include <cuda_runtime.h>

namespace webaster::gpu {

__device__ int getElementDOFs(ElementType et);

__global__ void computeElementStiffness3D(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                          const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                          int dofPerElem, int gaussOrder);

__global__ void computeElementStiffness2D(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                        const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                        int dofPerElem, int gaussOrder);

__global__ void computeElementStiffness(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                      const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                      int dofPerElem);

__global__ void assembleElementMatrices(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                      const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                      int dofPerElem);

} // namespace webaster::gpu
