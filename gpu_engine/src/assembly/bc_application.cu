/**
 * Boundary condition application on GPU-resident CSR matrices and dense load vectors.
 * Penalty: diagonal scaling with consistent load replacement.
 * Elimination: host-side row/column surgery for correctness on general CSR patterns.
 */

#include "../core/error_handler.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace webaster::gpu {

namespace {

__global__ void applyPenaltyDiagonalKernel(int* __restrict__ rowPtr, int* __restrict__ colIdx,
                                           float* __restrict__ values, float* __restrict__ rhs, int nrows,
                                           const int* __restrict__ dofList, int nBc, float penalty,
                                           const float* __restrict__ prescribed) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nBc) {
        return;
    }
    int dof = dofList[t];
    if (dof < 0 || dof >= nrows) {
        return;
    }
    int start = rowPtr[dof];
    int end = rowPtr[dof + 1];
    float kii = 0.f;
    for (int k = start; k < end; ++k) {
        if (colIdx[k] == dof) {
            kii = values[k];
            break;
        }
    }
    for (int k = start; k < end; ++k) {
        if (colIdx[k] == dof) {
            values[k] *= penalty;
            break;
        }
    }
    float pv = prescribed[t];
    rhs[dof] = pv * penalty * kii;
}

} // namespace

void launchApplyPenaltyBCs(int* d_rowPtr, int* d_colIdx, float* d_values, float* d_rhs, int nrows,
                           const std::vector<int>& dofHost, float penalty,
                           const std::vector<float>& prescribedHost) {
    if (dofHost.empty()) {
        return;
    }
    int nbc = static_cast<int>(dofHost.size());
    if (static_cast<int>(prescribedHost.size()) != nbc) {
        throw std::invalid_argument("launchApplyPenaltyBCs: prescribed size mismatch");
    }
    int* d_dof = nullptr;
    float* d_pres = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dof, nbc * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pres, nbc * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_dof, dofHost.data(), nbc * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pres, prescribedHost.data(), nbc * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 128;
    int blocks = (nbc + threads - 1) / threads;
    applyPenaltyDiagonalKernel<<<blocks, threads>>>(d_rowPtr, d_colIdx, d_values, d_rhs, nrows, d_dof, nbc, penalty,
                                                      d_pres);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFree(d_dof));
    CUDA_CHECK(cudaFree(d_pres));
}

void launchApplyEliminationBCs(int* d_rowPtr, int* d_colIdx, float* d_values, float* d_rhs, int nrows,
                               const std::vector<int>& dofHost, const std::vector<float>& prescribedHost) {
    if (dofHost.empty()) {
        return;
    }
    if (dofHost.size() != prescribedHost.size()) {
        throw std::invalid_argument("launchApplyEliminationBCs: size mismatch");
    }
    std::vector<int> order(dofHost.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<int>(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return dofHost[static_cast<std::size_t>(a)] < dofHost[static_cast<std::size_t>(b)];
    });

    std::vector<int> h_rp(static_cast<std::size_t>(nrows) + 1);
    CUDA_CHECK(cudaMemcpy(h_rp.data(), d_rowPtr, (nrows + 1) * sizeof(int), cudaMemcpyDeviceToHost));
    int nnz = h_rp[nrows];
    std::vector<int> h_ci(static_cast<std::size_t>(nnz));
    std::vector<float> h_va(static_cast<std::size_t>(nnz));
    if (nnz > 0) {
        CUDA_CHECK(cudaMemcpy(h_ci.data(), d_colIdx, nnz * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_va.data(), d_values, nnz * sizeof(float), cudaMemcpyDeviceToHost));
    }
    std::vector<float> h_rhs(static_cast<std::size_t>(nrows));
    CUDA_CHECK(cudaMemcpy(h_rhs.data(), d_rhs, nrows * sizeof(float), cudaMemcpyDeviceToHost));

    auto find_pos = [&](int row, int col) -> int {
        int s = h_rp[static_cast<std::size_t>(row)];
        int e = h_rp[static_cast<std::size_t>(row + 1)];
        for (int k = s; k < e; ++k) {
            if (h_ci[static_cast<std::size_t>(k)] == col) {
                return k;
            }
        }
        return -1;
    };

    int nbc = static_cast<int>(dofHost.size());
    for (int ii = 0; ii < nbc; ++ii) {
        int idx = order[static_cast<std::size_t>(ii)];
        int d = dofHost[static_cast<std::size_t>(idx)];
        float g = prescribedHost[static_cast<std::size_t>(idx)];
        if (d < 0 || d >= nrows) {
            continue;
        }
        int rs = h_rp[static_cast<std::size_t>(d)];
        int re = h_rp[static_cast<std::size_t>(d + 1)];
        for (int k = rs; k < re; ++k) {
            int c = h_ci[static_cast<std::size_t>(k)];
            if (c != d) {
                h_rhs[static_cast<std::size_t>(c)] -= h_va[static_cast<std::size_t>(k)] * g;
            }
        }
        for (int k = rs; k < re; ++k) {
            int c = h_ci[static_cast<std::size_t>(k)];
            h_va[static_cast<std::size_t>(k)] = (c == d) ? 1.f : 0.f;
        }
        h_rhs[static_cast<std::size_t>(d)] = g;
        for (int r = 0; r < nrows; ++r) {
            if (r == d) {
                continue;
            }
            int p = find_pos(r, d);
            if (p >= 0) {
                h_va[static_cast<std::size_t>(p)] = 0.f;
            }
        }
    }

    if (nnz > 0) {
        CUDA_CHECK(cudaMemcpy(d_values, h_va.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_rhs, h_rhs.data(), nrows * sizeof(float), cudaMemcpyHostToDevice));
}

} // namespace webaster::gpu
