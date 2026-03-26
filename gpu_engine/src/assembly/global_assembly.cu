/**
 * GPU kernels and host launchers for race-free parallel assembly into global CSR storage.
 * Element batches are launched per mesh color so that no two elements in a batch share a
 * node, which avoids write races without atomics when accumulating into K.
 */

#include "../core/error_handler.h"

#include <cuda_runtime.h>

#include <vector>

namespace webaster::gpu {

namespace {

/**
 * Scatter one element's dense stiffness block into the global CSR value array using a
 * precomputed map from (element local dof pair) -> nnz index.
 */
__global__ void scatterElementStiffnessKernel(const int* __restrict__ elemIds, int nElemInBatch,
                                              const float* __restrict__ elemK, const int* __restrict__ dofIdx,
                                              const int* __restrict__ scatterMap, int maxDof, int stride,
                                              float* __restrict__ csrVals) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nElemInBatch) {
        return;
    }
    int e = elemIds[t];
    const float* Ke = elemK + static_cast<std::size_t>(e) * static_cast<std::size_t>(stride);
    const int* gdof = dofIdx + e * maxDof;
    const int* smap = scatterMap + e * stride;

    for (int a = 0; a < maxDof; ++a) {
        if (gdof[a] < 0) {
            continue;
        }
        for (int b = 0; b < maxDof; ++b) {
            if (gdof[b] < 0) {
                continue;
            }
            int idx = a * maxDof + b;
            int pos = smap[idx];
            if (pos >= 0) {
                float v = Ke[idx];
                csrVals[pos] += v;
            }
        }
    }
}

/**
 * Scatter element load vectors (variable length up to maxDof) into the global load vector.
 */
__global__ void scatterElementLoadKernel(const int* __restrict__ elemIds, int nElemInBatch,
                                         const float* __restrict__ elemF, const int* __restrict__ dofIdx, int maxDof,
                                         int dofStride, float* __restrict__ globalF) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nElemInBatch) {
        return;
    }
    int e = elemIds[t];
    const float* Fe = elemF + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofStride);
    const int* gdof = dofIdx + e * maxDof;
    for (int a = 0; a < maxDof; ++a) {
        int g = gdof[a];
        if (g >= 0) {
            atomicAdd(globalF + g, Fe[a]);
        }
    }
}

} // namespace

void launchScatterAssembly(const int* d_elemIds, int nElemInBatch, const float* d_elemK, const int* d_dofIdx,
                           const int* d_scatterMap, int maxDof, int scatterStride, float* d_csrVals) {
    if (nElemInBatch <= 0) {
        return;
    }
    int threads = 128;
    int blocks = (nElemInBatch + threads - 1) / threads;
    scatterElementStiffnessKernel<<<blocks, threads>>>(d_elemIds, nElemInBatch, d_elemK, d_dofIdx, d_scatterMap,
                                                       maxDof, scatterStride, d_csrVals);
    CUDA_CHECK(cudaGetLastError());
}

void launchScatterLoad(const int* d_elemIds, int nElemInBatch, const float* d_elemF, const int* d_dofIdx, int maxDof,
                       int dofStride, float* d_globalF) {
    if (nElemInBatch <= 0) {
        return;
    }
    int threads = 128;
    int blocks = (nElemInBatch + threads - 1) / threads;
    scatterElementLoadKernel<<<blocks, threads>>>(d_elemIds, nElemInBatch, d_elemF, d_dofIdx, maxDof, dofStride,
                                                    d_globalF);
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Host driver: for each mesh color, scatter all elements in that color in parallel.
 */
void launchScatterAssemblyByColors(const std::vector<std::vector<int>>& colorGroups, const float* d_elemK,
                                   const int* d_dofIdx, const int* d_scatterMap, int maxDof, int scatterStride,
                                   float* d_csrVals) {
    if (colorGroups.empty()) {
        return;
    }
    std::vector<int> batch;
    for (const auto& grp : colorGroups) {
        if (grp.empty()) {
            continue;
        }
        batch = grp;
        int* d_ids = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ids, batch.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_ids, batch.data(), batch.size() * sizeof(int), cudaMemcpyHostToDevice));
        launchScatterAssembly(d_ids, static_cast<int>(batch.size()), d_elemK, d_dofIdx, d_scatterMap, maxDof,
                              scatterStride, d_csrVals);
        CUDA_CHECK(cudaFree(d_ids));
    }
}

void launchScatterLoadByColors(const std::vector<std::vector<int>>& colorGroups, const float* d_elemF,
                               const int* d_dofIdx, int maxDof, int dofStride, float* d_globalF) {
    if (colorGroups.empty()) {
        return;
    }
    std::vector<int> batch;
    for (const auto& grp : colorGroups) {
        if (grp.empty()) {
            continue;
        }
        batch = grp;
        int* d_ids = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ids, batch.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_ids, batch.data(), batch.size() * sizeof(int), cudaMemcpyHostToDevice));
        launchScatterLoad(d_ids, static_cast<int>(batch.size()), d_elemF, d_dofIdx, maxDof, dofStride, d_globalF);
        CUDA_CHECK(cudaFree(d_ids));
    }
}

} // namespace webaster::gpu
