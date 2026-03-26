#pragma once

#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "../mesh/gpu_mesh.h"
#include "../mesh/mesh_coloring.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

class MaterialManager;

enum class AnalysisType {
    STATIC_3D,
    STATIC_2D_PLANE_STRESS,
    STATIC_2D_PLANE_STRAIN,
    THERMAL,
    MODAL
};

enum class BCMethod { PENALTY, ELIMINATION };

struct LoadCondition {
    enum Type { NODAL_FORCE, BODY_FORCE, SURFACE_PRESSURE, GRAVITY, THERMAL_LOAD };
    Type type;
    std::vector<int> nodeIds;
    std::vector<int> elementIds;
    std::vector<float> values;
    float direction[3];
};

struct BoundaryCondition {
    enum Type { FIXED, DISPLACEMENT, SYMMETRY_X, SYMMETRY_Y, SYMMETRY_Z, TEMPERATURE };
    Type type;
    std::vector<int> nodeIds;
    float values[6];
    bool dofMask[6];
};

class AssemblyManager {
public:
    AssemblyManager();
    ~AssemblyManager();

    AssemblyManager(const AssemblyManager&) = delete;
    AssemblyManager& operator=(const AssemblyManager&) = delete;
    AssemblyManager(AssemblyManager&&) noexcept;
    AssemblyManager& operator=(AssemblyManager&&) noexcept;

    CSRMatrix assembleStiffnessMatrix(const GPUMesh& mesh, const MaterialManager& materials,
                                      AnalysisType analysisType);

    DenseVector assembleLoadVector(const GPUMesh& mesh, const std::vector<LoadCondition>& loads,
                                   const MaterialManager& materials, AnalysisType analysisType);

    void applyBoundaryConditions(CSRMatrix& K, DenseVector& F, const std::vector<BoundaryCondition>& bcs,
                                 BCMethod method = BCMethod::PENALTY);

    void colorMesh(const GPUMesh& mesh);

    void computeElementStiffnessMatrices(const GPUMesh& mesh, const MaterialManager& materials, AnalysisType type);

    CSRMatrix buildSparsityPattern(const GPUMesh& mesh, int dofsPerNode);

    void scatterToGlobal(CSRMatrix& K);

    void scatterLoadsToGlobal(DenseVector& F, int dofsPerNode);

    int getTotalDOFs() const { return totalDofs_; }
    std::vector<int> getDOFMap() const;

    int getDofsPerNode() const { return dofsPerNode_; }
    int getMaxDofsPerElement() const { return maxDofsPerElement_; }
    int getElementCount() const { return nElements_; }

    const MeshColoring& coloring() const { return coloring_; }

private:
    void freeDeviceAssemblyBuffers();
    void syncMeshSizing(const GPUMesh& mesh);
    int hostElementMaxNodes(int elemType) const;
    int hostDofsPerNode(AnalysisType t) const;
    int hostElemLocalDofs(int elemType, AnalysisType analysis) const;
    void buildScatterMap(const CSRMatrix& K, const std::vector<std::vector<int>>& elemGlobalDofs);
    void ensureThermalMaterialCopy(const MaterialManager& materials);
    void ensureDofConnectivity(const GPUMesh& mesh, AnalysisType t);

    MeshColoring coloring_;

    float* d_elementMatrices_{nullptr};
    int* d_elementDofIndices_{nullptr};
    int* d_scatterMap_{nullptr};
    float* d_elemLoads_{nullptr};
    float* d_matPropsScratch_{nullptr};

    int nElements_{0};
    int maxDofsPerElement_{0};
    int totalDofs_{0};
    int dofsPerNode_{3};
    AnalysisType lastAnalysis_{AnalysisType::STATIC_3D};

    int scatterStride_{0};
};

} // namespace webaster::gpu
