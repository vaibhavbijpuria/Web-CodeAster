#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

__global__ void computeBodyForce(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                 const int* elem_types, const float* body_vec, float* elem_F, int nElements,
                                 int dofPerElem, int gaussOrder);

__global__ void computeSurfacePressure(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                       const int* elem_types, const float* pressure, float* elem_F, int nElements,
                                       int dofPerElem, int gaussOrder);

__global__ void computeThermalLoad(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                   const int* elem_types, const float* mat_props, float* elem_F, int nElements,
                                   int dofPerElem, int gaussOrder);

__global__ void computeNodalForce(const float* point_coords, const float* point_forces, const int* dof_indices,
                                  float* global_F, int nPoints);

} // namespace webaster::gpu
