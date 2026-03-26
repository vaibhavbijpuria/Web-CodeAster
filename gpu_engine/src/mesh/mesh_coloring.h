#pragma once

#include "gpu_mesh.h"

#include <cstddef>
#include <vector>

namespace webaster::gpu {

class MeshColoring {
public:
    MeshColoring();
    ~MeshColoring();

    MeshColoring(const MeshColoring&) = delete;
    MeshColoring& operator=(const MeshColoring&) = delete;

    MeshColoring(MeshColoring&& other) noexcept;
    MeshColoring& operator=(MeshColoring&& other) noexcept;

    void colorMesh(const GPUMesh& mesh);

    const int* getElementColors() const { return elem_colors_; }
    std::size_t getColorCount() const { return nColors_; }
    std::size_t getElementCount() const { return nElements_; }

    void getColorGroups(std::vector<std::vector<int>>& groupsHost) const;

private:
    void free_device();

    int* elem_colors_{nullptr};
    std::size_t nElements_{0};
    std::size_t nColors_{0};
};

} // namespace webaster::gpu
