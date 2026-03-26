#include <cuda_runtime.h>

namespace webaster::gpu {

__global__ void assembleLoadVector(const int* elem_offsets, const int* elem_conn, const float* elem_F,
                                   float* global_F, int nElements, int dofPerElem) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int nnode = elem_offsets[e + 1] - t0;
    const float* Fe = elem_F + static_cast<unsigned long long>(e) * dofPerElem;
    for (int a = 0; a < nnode; ++a) {
        int n = elem_conn[t0 + a];
        for (int k = 0; k < 3; ++k) {
            atomicAdd(&global_F[3 * n + k], Fe[3 * a + k]);
        }
    }
}

} // namespace webaster::gpu
