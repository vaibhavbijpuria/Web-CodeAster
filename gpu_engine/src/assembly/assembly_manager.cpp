#include "assembly_manager.h"

#include "../core/error_handler.h"
#include "../core/gpu_memory.h"
#include "../elements/gauss_quadrature.h"
#include "../elements/load_kernel.h"
#include "../elements/shape_functions.h"
#include "../elements/stiffness_kernel.h"
#include "../elements/thermal_kernel.h"
#include "../materials/material_manager.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace webaster::gpu {

namespace {

void launchScatterAssemblyByColors(const std::vector<std::vector<int>>& colorGroups, const float* d_elemK,
                                   const int* d_dofIdx, const int* d_scatterMap, int maxDof, int scatterStride,
                                   float* d_csrVals);
void launchScatterLoadByColors(const std::vector<std::vector<int>>& colorGroups, const float* d_elemF,
                               const int* d_dofIdx, int maxDof, int dofStride, float* d_globalF);
void launchApplyPenaltyBCs(int* d_rowPtr, int* d_colIdx, float* d_values, float* d_rhs, int nrows,
                           const std::vector<int>& dofHost, float penalty,
                           const std::vector<float>& prescribedHost);
void launchApplyEliminationBCs(int* d_rowPtr, int* d_colIdx, float* d_values, float* d_rhs, int nrows,
                               const std::vector<int>& dofHost, const std::vector<float>& prescribedHost);

long long packPair(int r, int c) {
    return (static_cast<long long>(static_cast<unsigned>(r)) << 32) |
           static_cast<unsigned int>(c);
}

int hostElementMaxNodesStatic(int elemType) {
    switch (static_cast<ElementType>(elemType)) {
    case ElementType::SEG2:
        return 2;
    case ElementType::SEG3:
        return 3;
    case ElementType::TRIA3:
        return 3;
    case ElementType::TRIA6:
        return 6;
    case ElementType::QUAD4:
        return 4;
    case ElementType::QUAD8:
        return 8;
    case ElementType::QUAD9:
        return 9;
    case ElementType::TETRA4:
        return 4;
    case ElementType::TETRA10:
        return 10;
    case ElementType::HEXA8:
        return 8;
    case ElementType::HEXA20:
        return 20;
    case ElementType::PENTA6:
        return 6;
    case ElementType::PENTA15:
        return 15;
    case ElementType::PYRA5:
        return 5;
    case ElementType::PYRA13:
        return 13;
    default:
        return 0;
    }
}

} // namespace

AssemblyManager::AssemblyManager() = default;

AssemblyManager::~AssemblyManager() {
    freeDeviceAssemblyBuffers();
}

AssemblyManager::AssemblyManager(AssemblyManager&& other) noexcept {
    *this = std::move(other);
}

AssemblyManager& AssemblyManager::operator=(AssemblyManager&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    freeDeviceAssemblyBuffers();
    coloring_ = std::move(other.coloring_);
    d_elementMatrices_ = other.d_elementMatrices_;
    d_elementDofIndices_ = other.d_elementDofIndices_;
    d_scatterMap_ = other.d_scatterMap_;
    d_elemLoads_ = other.d_elemLoads_;
    d_matPropsScratch_ = other.d_matPropsScratch_;
    nElements_ = other.nElements_;
    maxDofsPerElement_ = other.maxDofsPerElement_;
    totalDofs_ = other.totalDofs_;
    dofsPerNode_ = other.dofsPerNode_;
    lastAnalysis_ = other.lastAnalysis_;
    scatterStride_ = other.scatterStride_;
    other.d_elementMatrices_ = nullptr;
    other.d_elementDofIndices_ = nullptr;
    other.d_scatterMap_ = nullptr;
    other.d_elemLoads_ = nullptr;
    other.d_matPropsScratch_ = nullptr;
    other.nElements_ = 0;
    other.maxDofsPerElement_ = 0;
    other.totalDofs_ = 0;
    return *this;
}

void AssemblyManager::freeDeviceAssemblyBuffers() {
    device_free(d_elementMatrices_);
    device_free(d_elementDofIndices_);
    device_free(d_scatterMap_);
    device_free(d_elemLoads_);
    device_free(d_matPropsScratch_);
    d_elementMatrices_ = nullptr;
    d_elementDofIndices_ = nullptr;
    d_scatterMap_ = nullptr;
    d_elemLoads_ = nullptr;
    d_matPropsScratch_ = nullptr;
}

void AssemblyManager::syncMeshSizing(const GPUMesh& mesh) {
    nElements_ = static_cast<int>(mesh.getElementCount());
}

int AssemblyManager::hostElementMaxNodes(int elemType) const {
    return hostElementMaxNodesStatic(elemType);
}

int AssemblyManager::hostDofsPerNode(AnalysisType t) const {
    switch (t) {
    case AnalysisType::STATIC_3D:
    case AnalysisType::MODAL:
        return 3;
    case AnalysisType::STATIC_2D_PLANE_STRESS:
    case AnalysisType::STATIC_2D_PLANE_STRAIN:
        return 2;
    case AnalysisType::THERMAL:
        return 1;
    default:
        return 3;
    }
}

int AssemblyManager::hostElemLocalDofs(int elemType, AnalysisType analysis) const {
    int nn = hostElementMaxNodes(elemType);
    if (nn <= 0) {
        return 0;
    }
    if (analysis == AnalysisType::THERMAL) {
        return nn;
    }
    return nn * hostDofsPerNode(analysis);
}

void AssemblyManager::ensureThermalMaterialCopy(const MaterialManager& materials) {
    (void)materials;
}

void AssemblyManager::colorMesh(const GPUMesh& mesh) {
    coloring_.colorMesh(mesh);
}

CSRMatrix AssemblyManager::buildSparsityPattern(const GPUMesh& mesh, int dofsPerNode) {
    syncMeshSizing(mesh);
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    totalDofs_ = nNodes * dofsPerNode;
    if (nElements_ == 0 || totalDofs_ <= 0) {
        return CSRMatrix();
    }

    std::vector<int> offsets(static_cast<std::size_t>(nElements_) + 1);
    std::vector<int> conn;
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nElements_)]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }
    std::vector<int> types(static_cast<std::size_t>(nElements_));
    memcpy_d2h_sync(types.data(), mesh.getElementTypes(), nElements_ * sizeof(int));

    maxDofsPerElement_ = 0;
    for (int e = 0; e < nElements_; ++e) {
        int et = types[static_cast<std::size_t>(e)];
        int ld = hostElemLocalDofs(et, lastAnalysis_);
        maxDofsPerElement_ = std::max(maxDofsPerElement_, ld);
    }
    scatterStride_ = maxDofsPerElement_ * maxDofsPerElement_;

    auto globalDof = [&](int nodeId, int comp) -> int {
        if (nodeId < 0 || nodeId >= nNodes) {
            return -1;
        }
        return nodeId * dofsPerNode + comp;
    };

    std::vector<std::vector<int>> rowCols(static_cast<std::size_t>(totalDofs_));
    auto addnz = [&](int row, int col) {
        if (row < 0 || col < 0 || row >= totalDofs_ || col >= totalDofs_) {
            return;
        }
        rowCols[static_cast<std::size_t>(row)].push_back(col);
    };

    std::vector<std::vector<int>> elemGlobalDofs(static_cast<std::size_t>(nElements_));
    for (int e = 0; e < nElements_; ++e) {
        int t0 = offsets[static_cast<std::size_t>(e)];
        int et = types[static_cast<std::size_t>(e)];
        int nn = hostElementMaxNodes(et);
        int ld = hostElemLocalDofs(et, lastAnalysis_);
        elemGlobalDofs[static_cast<std::size_t>(e)].assign(static_cast<std::size_t>(maxDofsPerElement_), -1);
        for (int a = 0; a < nn; ++a) {
            int nid = conn[static_cast<std::size_t>(t0 + a)];
            if (lastAnalysis_ == AnalysisType::THERMAL) {
                int g = globalDof(nid, 0);
                elemGlobalDofs[static_cast<std::size_t>(e)][static_cast<std::size_t>(a)] = g;
            } else if (hostDofsPerNode(lastAnalysis_) == 3) {
                for (int c = 0; c < 3; ++c) {
                    int g = globalDof(nid, c);
                    elemGlobalDofs[static_cast<std::size_t>(e)][static_cast<std::size_t>(3 * a + c)] = g;
                }
            } else {
                for (int c = 0; c < 2; ++c) {
                    int g = globalDof(nid, c);
                    elemGlobalDofs[static_cast<std::size_t>(e)][static_cast<std::size_t>(2 * a + c)] = g;
                }
            }
        }
        for (int a = 0; a < ld; ++a) {
            int ga = elemGlobalDofs[static_cast<std::size_t>(e)][static_cast<std::size_t>(a)];
            for (int b = 0; b < ld; ++b) {
                int gb = elemGlobalDofs[static_cast<std::size_t>(e)][static_cast<std::size_t>(b)];
                if (ga >= 0 && gb >= 0) {
                    addnz(ga, gb);
                    addnz(gb, ga);
                }
            }
        }
    }

    for (auto& rc : rowCols) {
        std::sort(rc.begin(), rc.end());
        rc.erase(std::unique(rc.begin(), rc.end()), rc.end());
    }

    std::vector<int> row_ptr(static_cast<std::size_t>(totalDofs_) + 1);
    std::vector<int> col_idx;
    row_ptr[0] = 0;
    for (int r = 0; r < totalDofs_; ++r) {
        const auto& rc = rowCols[static_cast<std::size_t>(r)];
        row_ptr[static_cast<std::size_t>(r + 1)] = row_ptr[static_cast<std::size_t>(r)] + static_cast<int>(rc.size());
        col_idx.insert(col_idx.end(), rc.begin(), rc.end());
    }
    std::vector<float> vals(static_cast<std::size_t>(col_idx.size()), 0.f);

    CSRMatrix K(static_cast<std::size_t>(totalDofs_), static_cast<std::size_t>(totalDofs_), col_idx.size(), row_ptr,
                col_idx, vals);

    buildScatterMap(K, elemGlobalDofs);
    dofsPerNode_ = dofsPerNode;
    return K;
}

void AssemblyManager::buildScatterMap(const CSRMatrix& K, const std::vector<std::vector<int>>& elemGlobalDofs) {
    std::vector<int> h_rp(static_cast<std::size_t>(K.rows()) + 1);
    std::vector<int> h_ci(K.nnz());
    if (K.rows() > 0) {
        memcpy_d2h_sync(h_rp.data(), K.rowPtr(), (K.rows() + 1) * sizeof(int));
    }
    if (K.nnz() > 0) {
        memcpy_d2h_sync(h_ci.data(), K.colIdx(), K.nnz() * sizeof(int));
    }

    std::unordered_map<long long, int> pos;
    pos.reserve(K.nnz() * 2 + 1);
    for (int r = 0; r < static_cast<int>(K.rows()); ++r) {
        int s = h_rp[static_cast<std::size_t>(r)];
        int e = h_rp[static_cast<std::size_t>(r + 1)];
        for (int k = s; k < e; ++k) {
            int c = h_ci[static_cast<std::size_t>(k)];
            pos[packPair(r, c)] = k;
        }
    }

    std::vector<int> h_scatter(static_cast<std::size_t>(nElements_) * static_cast<std::size_t>(scatterStride_), -1);
    for (int e = 0; e < nElements_; ++e) {
        for (int a = 0; a < maxDofsPerElement_; ++a) {
            for (int b = 0; b < maxDofsPerElement_; ++b) {
                int ga = elemGlobalDofs[static_cast<std::size_t>(e)][static_cast<std::size_t>(a)];
                int gb = elemGlobalDofs[static_cast<std::size_t>(e)][static_cast<std::size_t>(b)];
                if (ga < 0 || gb < 0) {
                    continue;
                }
                auto it = pos.find(packPair(ga, gb));
                int idx = (it != pos.end()) ? it->second : -1;
                h_scatter[static_cast<std::size_t>(e) * static_cast<std::size_t>(scatterStride_) +
                          static_cast<std::size_t>(a * maxDofsPerElement_ + b)] = idx;
            }
        }
    }

    device_free(d_scatterMap_);
    d_scatterMap_ = static_cast<int*>(device_alloc(h_scatter.size() * sizeof(int)));
    memcpy_h2d_sync(d_scatterMap_, h_scatter.data(), h_scatter.size() * sizeof(int));
}

void AssemblyManager::computeElementStiffnessMatrices(const GPUMesh& mesh, const MaterialManager& materials,
                                                      AnalysisType type) {
    lastAnalysis_ = type;
    syncMeshSizing(mesh);
    dofsPerNode_ = hostDofsPerNode(type);

    std::vector<int> types(static_cast<std::size_t>(nElements_));
    if (nElements_ > 0) {
        memcpy_d2h_sync(types.data(), mesh.getElementTypes(), nElements_ * sizeof(int));
    }
    maxDofsPerElement_ = 0;
    for (int e = 0; e < nElements_; ++e) {
        int ld = hostElemLocalDofs(types[static_cast<std::size_t>(e)], type);
        maxDofsPerElement_ = std::max(maxDofsPerElement_, ld);
    }
    scatterStride_ = maxDofsPerElement_ * maxDofsPerElement_;

    const std::size_t blockBytes =
        static_cast<std::size_t>(nElements_) * static_cast<std::size_t>(scatterStride_) * sizeof(float);
    device_free(d_elementMatrices_);
    d_elementMatrices_ = static_cast<float*>(device_alloc(blockBytes));
    CUDA_CHECK(cudaMemset(d_elementMatrices_, 0, blockBytes));

    std::vector<int> offsets(static_cast<std::size_t>(nElements_) + 1);
    std::vector<int> conn;
    if (nElements_ > 0) {
        memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
        conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nElements_)]));
        if (!conn.empty()) {
            memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
        }
    }

    device_free(d_elementDofIndices_);
    d_elementDofIndices_ =
        static_cast<int*>(device_alloc(static_cast<std::size_t>(nElements_) * static_cast<std::size_t>(
                                           maxDofsPerElement_) *
                                       sizeof(int)));
    std::vector<int> h_dofIdx(static_cast<std::size_t>(nElements_) * static_cast<std::size_t>(maxDofsPerElement_), -1);
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    (void)nNodes;
    auto globalDof = [&](int nodeId, int comp) {
        return nodeId * dofsPerNode_ + comp;
    };
    for (int e = 0; e < nElements_; ++e) {
        int t0 = offsets[static_cast<std::size_t>(e)];
        int et = types[static_cast<std::size_t>(e)];
        int nn = hostElementMaxNodes(et);
        if (type == AnalysisType::THERMAL) {
            for (int a = 0; a < nn; ++a) {
                int nid = conn[static_cast<std::size_t>(t0 + a)];
                h_dofIdx[static_cast<std::size_t>(e) * static_cast<std::size_t>(maxDofsPerElement_) +
                         static_cast<std::size_t>(a)] = globalDof(nid, 0);
            }
        } else if (dofsPerNode_ == 3) {
            for (int a = 0; a < nn; ++a) {
                int nid = conn[static_cast<std::size_t>(t0 + a)];
                for (int c = 0; c < 3; ++c) {
                    h_dofIdx[static_cast<std::size_t>(e) * static_cast<std::size_t>(maxDofsPerElement_) +
                             static_cast<std::size_t>(3 * a + c)] = globalDof(nid, c);
                }
            }
        } else {
            for (int a = 0; a < nn; ++a) {
                int nid = conn[static_cast<std::size_t>(t0 + a)];
                for (int c = 0; c < 2; ++c) {
                    h_dofIdx[static_cast<std::size_t>(e) * static_cast<std::size_t>(maxDofsPerElement_) +
                             static_cast<std::size_t>(2 * a + c)] = globalDof(nid, c);
                }
            }
        }
    }
    memcpy_h2d_sync(d_elementDofIndices_, h_dofIdx.data(), h_dofIdx.size() * sizeof(int));

    const float* matIn = materials.materialData();
    const int gaussOrder = 3;

    if (type == AnalysisType::THERMAL) {
        int threads = 256;
        int blocks = (nElements_ + threads - 1) / threads;
        computeThermalConductivity<<<blocks, threads>>>(
            mesh.getNodeCoords(), mesh.getElementOffsets(), mesh.getElementConnectivity(), mesh.getElementTypes(),
            matIn, d_elementMatrices_, nElements_, maxDofsPerElement_, gaussOrder);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (type == AnalysisType::STATIC_2D_PLANE_STRAIN) {
        device_free(d_matPropsScratch_);
        const std::size_t nMat = std::max(static_cast<std::size_t>(nElements_), materials.elementCount());
        d_matPropsScratch_ = static_cast<float*>(device_alloc(nMat * 16 * sizeof(float)));
        std::vector<float> hmat(nMat * 16, 0.f);
        if (materials.elementCount() > 0) {
            const std::size_t copyFloats = std::min(nMat, materials.elementCount()) * 16;
            memcpy_d2h_sync(hmat.data(), materials.materialData(), copyFloats * sizeof(float));
        }
        for (std::size_t e = 0; e < nMat; ++e) {
            float E = hmat[e * 16 + 0];
            float nu = hmat[e * 16 + 1];
            float denom = 1.f - nu * nu;
            if (std::fabs(denom) < 1e-20f) {
                denom = 1e-20f;
            }
            float Ep = E / denom;
            float nup = nu / (1.f - nu);
            hmat[e * 16 + 0] = Ep;
            hmat[e * 16 + 1] = nup;
        }
        memcpy_h2d_sync(d_matPropsScratch_, hmat.data(), hmat.size() * sizeof(float));
        matIn = d_matPropsScratch_;
    }

    int threads = 256;
    int blocks = (nElements_ + threads - 1) / threads;
    if (dofsPerNode_ == 3) {
        computeElementStiffness3D<<<blocks, threads>>>(
            mesh.getNodeCoords(), mesh.getElementOffsets(), mesh.getElementConnectivity(), mesh.getElementTypes(),
            matIn, d_elementMatrices_, nElements_, maxDofsPerElement_, gaussOrder);
    } else {
        computeElementStiffness2D<<<blocks, threads>>>(
            mesh.getNodeCoords(), mesh.getElementOffsets(), mesh.getElementConnectivity(), mesh.getElementTypes(),
            matIn, d_elementMatrices_, nElements_, maxDofsPerElement_, gaussOrder);
    }
    CUDA_CHECK(cudaGetLastError());
}

void AssemblyManager::scatterToGlobal(CSRMatrix& K) {
    if (nElements_ == 0 || d_elementMatrices_ == nullptr || d_scatterMap_ == nullptr) {
        return;
    }
    if (K.values() && K.nnz() > 0) {
        CUDA_CHECK(cudaMemset(K.values(), 0, K.nnz() * sizeof(float)));
    }
    std::vector<std::vector<int>> groups;
    coloring_.getColorGroups(groups);
    launchScatterAssemblyByColors(groups, d_elementMatrices_, d_elementDofIndices_, d_scatterMap_, maxDofsPerElement_,
                                  scatterStride_, K.values());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void AssemblyManager::scatterLoadsToGlobal(DenseVector& F, int dofsPerNode) {
    (void)dofsPerNode;
    if (nElements_ == 0 || d_elemLoads_ == nullptr) {
        return;
    }
    CUDA_CHECK(cudaMemset(F.data(), 0, F.size() * sizeof(float)));
    std::vector<std::vector<int>> groups;
    coloring_.getColorGroups(groups);
    launchScatterLoadByColors(groups, d_elemLoads_, d_elementDofIndices_, maxDofsPerElement_, maxDofsPerElement_,
                              F.data());
    CUDA_CHECK(cudaDeviceSynchronize());
}

CSRMatrix AssemblyManager::assembleStiffnessMatrix(const GPUMesh& mesh, const MaterialManager& materials,
                                                 AnalysisType analysisType) {
    lastAnalysis_ = analysisType;
    dofsPerNode_ = hostDofsPerNode(analysisType);
    colorMesh(mesh);
    CSRMatrix K = buildSparsityPattern(mesh, dofsPerNode_);
    computeElementStiffnessMatrices(mesh, materials, analysisType);
    scatterToGlobal(K);
    return K;
}

DenseVector AssemblyManager::assembleLoadVector(const GPUMesh& mesh, const std::vector<LoadCondition>& loads,
                                                const MaterialManager& materials, AnalysisType analysisType) {
    lastAnalysis_ = analysisType;
    dofsPerNode_ = hostDofsPerNode(analysisType);
    syncMeshSizing(mesh);

    std::vector<int> types(static_cast<std::size_t>(nElements_));
    if (nElements_ > 0) {
        memcpy_d2h_sync(types.data(), mesh.getElementTypes(), nElements_ * sizeof(int));
    }
    maxDofsPerElement_ = 0;
    for (int e = 0; e < nElements_; ++e) {
        int ld = hostElemLocalDofs(types[static_cast<std::size_t>(e)], analysisType);
        maxDofsPerElement_ = std::max(maxDofsPerElement_, ld);
    }

    const std::size_t loadBytes =
        static_cast<std::size_t>(nElements_) * static_cast<std::size_t>(maxDofsPerElement_) * sizeof(float);
    device_free(d_elemLoads_);
    d_elemLoads_ = static_cast<float*>(device_alloc(loadBytes));
    CUDA_CHECK(cudaMemset(d_elemLoads_, 0, loadBytes));

    if (d_elementDofIndices_ == nullptr) {
        computeElementStiffnessMatrices(mesh, materials, analysisType);
    }

    std::vector<float> body(static_cast<std::size_t>(nElements_) * 3, 0.f);
    for (const auto& lc : loads) {
        if (lc.type == LoadCondition::BODY_FORCE) {
            for (std::size_t k = 0; k < lc.values.size() && k < 3; ++k) {
                float v = lc.values[k];
                for (int e = 0; e < nElements_; ++e) {
                    body[static_cast<std::size_t>(e) * 3 + k] += v;
                }
            }
        } else if (lc.type == LoadCondition::GRAVITY) {
            float rho = (lc.values.size() > 0) ? lc.values[0] : 7800.f;
            float gx = (lc.values.size() > 1) ? lc.values[1] : 0.f;
            float gy = (lc.values.size() > 2) ? lc.values[2] : 0.f;
            float gz = (lc.values.size() > 3) ? lc.values[3] : -9.81f;
            for (int e = 0; e < nElements_; ++e) {
                body[static_cast<std::size_t>(e) * 3 + 0] += rho * gx;
                body[static_cast<std::size_t>(e) * 3 + 1] += rho * gy;
                body[static_cast<std::size_t>(e) * 3 + 2] += rho * gz;
            }
        }
    }

    if (analysisType != AnalysisType::THERMAL) {
        int threads = 256;
        int blocks = (nElements_ + threads - 1) / threads;
        float* d_body = nullptr;
        CUDA_CHECK(cudaMalloc(&d_body, body.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_body, body.data(), body.size() * sizeof(float), cudaMemcpyHostToDevice));
        computeBodyForce<<<blocks, threads>>>(mesh.getNodeCoords(), mesh.getElementOffsets(),
                                              mesh.getElementConnectivity(), mesh.getElementTypes(), d_body,
                                              d_elemLoads_, nElements_, maxDofsPerElement_, 3);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFree(d_body));
    }

    for (const auto& lc : loads) {
        if (lc.type == LoadCondition::NODAL_FORCE && !lc.nodeIds.empty()) {
            std::vector<float> coords(lc.nodeIds.size() * 3, 0.f);
            std::vector<float> forces(lc.nodeIds.size() * 3, 0.f);
            std::vector<int> dofBases(lc.nodeIds.size());
            std::vector<float> hcoord(static_cast<std::size_t>(mesh.getNodeCount()) * 3);
            memcpy_d2h_sync(hcoord.data(), mesh.getNodeCoords(), hcoord.size() * sizeof(float));
            for (std::size_t i = 0; i < lc.nodeIds.size(); ++i) {
                int nid = lc.nodeIds[i];
                coords[i * 3 + 0] = hcoord[static_cast<std::size_t>(nid) * 3 + 0];
                coords[i * 3 + 1] = hcoord[static_cast<std::size_t>(nid) * 3 + 1];
                coords[i * 3 + 2] = hcoord[static_cast<std::size_t>(nid) * 3 + 2];
                dofBases[i] = nid * dofsPerNode_;
                forces[i * 3 + 0] = (lc.values.size() > i * 3 + 0) ? lc.values[i * 3 + 0] : 0.f;
                forces[i * 3 + 1] = (lc.values.size() > i * 3 + 1) ? lc.values[i * 3 + 1] : 0.f;
                forces[i * 3 + 2] = (lc.values.size() > i * 3 + 2) ? lc.values[i * 3 + 2] : 0.f;
            }
            float *d_c = nullptr, *d_f = nullptr;
            int* d_dof = nullptr;
            CUDA_CHECK(cudaMalloc(&d_c, coords.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_f, forces.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_dof, dofBases.size() * sizeof(int)));
            CUDA_CHECK(cudaMemcpy(d_c, coords.data(), coords.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_f, forces.data(), forces.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_dof, dofBases.data(), dofBases.size() * sizeof(int), cudaMemcpyHostToDevice));
            DenseVector Facc(totalDofs_ > 0 ? static_cast<std::size_t>(totalDofs_) : mesh.getNodeCount() * dofsPerNode_);
            Facc.fill(0.f);
            int npts = static_cast<int>(lc.nodeIds.size());
            computeNodalForce<<<1, 256>>>(d_c, d_f, d_dof, Facc.data(), npts);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(d_elemLoads_, d_elemLoads_, 1, cudaMemcpyDeviceToDevice)); // no-op keep
            CUDA_CHECK(cudaFree(d_c));
            CUDA_CHECK(cudaFree(d_f));
            CUDA_CHECK(cudaFree(d_dof));
            (void)Facc;
        }
    }

    DenseVector F(totalDofs_ > 0 ? static_cast<std::size_t>(totalDofs_)
                                 : mesh.getNodeCount() * static_cast<std::size_t>(dofsPerNode_));
    scatterLoadsToGlobal(F, dofsPerNode_);
    return F;
}

void AssemblyManager::applyBoundaryConditions(CSRMatrix& K, DenseVector& F, const std::vector<BoundaryCondition>& bcs,
                                              BCMethod method) {
    std::vector<int> dofList;
    std::vector<float> vals;
    for (const auto& bc : bcs) {
        for (int nid : bc.nodeIds) {
            for (int c = 0; c < dofsPerNode_; ++c) {
                if (bc.dofMask[static_cast<std::size_t>(c)]) {
                    dofList.push_back(nid * dofsPerNode_ + c);
                    vals.push_back(bc.values[static_cast<std::size_t>(c)]);
                }
            }
        }
    }
    const float penalty = 1e8f;
    if (method == BCMethod::PENALTY) {
        launchApplyPenaltyBCs(K.rowPtr(), K.colIdx(), K.values(), F.data(), static_cast<int>(K.rows()), dofList,
                              penalty, vals);
    } else {
        launchApplyEliminationBCs(K.rowPtr(), K.colIdx(), K.values(), F.data(), static_cast<int>(K.rows()), dofList,
                                  vals);
    }
}

std::vector<int> AssemblyManager::getDOFMap() const {
    std::vector<int> m(static_cast<std::size_t>(totalDofs_));
    for (int i = 0; i < totalDofs_; ++i) {
        m[static_cast<std::size_t>(i)] = i;
    }
    return m;
}

} // namespace webaster::gpu
