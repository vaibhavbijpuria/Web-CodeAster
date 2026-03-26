#pragma once

#include "gpu_mesh.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

class MeshTopology {
public:
    MeshTopology();
    ~MeshTopology();

    MeshTopology(const MeshTopology&) = delete;
    MeshTopology& operator=(const MeshTopology&) = delete;

    MeshTopology(MeshTopology&& other) noexcept;
    MeshTopology& operator=(MeshTopology&& other) noexcept;

    void buildFromMesh(const GPUMesh& mesh);

    const int* getNodeToElemPtr() const { return n2e_row_; }
    const int* getNodeToElemCols() const { return n2e_col_; }
    std::size_t getNodeToElemNnz() const { return n2e_nnz_; }

    const int* getElemToElemPtr() const { return e2e_row_; }
    const int* getElemToElemCols() const { return e2e_col_; }
    std::size_t getElemToElemNnz() const { return e2e_nnz_; }

    const int* getBoundaryFaceNodes() const { return bnd_faces_; }
    std::size_t getBoundaryFaceCount() const { return nBndFaces_; }

private:
    void free_device();

    int* n2e_row_{nullptr};
    int* n2e_col_{nullptr};
    std::size_t n2e_nnz_{0};

    int* e2e_row_{nullptr};
    int* e2e_col_{nullptr};
    std::size_t e2e_nnz_{0};

    int* bnd_faces_{nullptr};
    std::size_t nBndFaces_{0};

    std::size_t nNodes_{0};
    std::size_t nElements_{0};
};

} // namespace webaster::gpu
