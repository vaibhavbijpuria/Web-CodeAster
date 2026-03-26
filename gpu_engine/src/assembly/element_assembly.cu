#include "../elements/stiffness_kernel.h"

#include <cuda_runtime.h>

namespace webaster::gpu {

void launch_assemble_element_matrices(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                      const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                      int dofPerElem, cudaStream_t stream) {
    assembleElementMatrices<<<nElements, 1, 0, stream>>>(node_coords, elem_offsets, elem_conn, elem_types, mat_props,
                                                         elem_K, nElements, dofPerElem);
}

} // namespace webaster::gpu
