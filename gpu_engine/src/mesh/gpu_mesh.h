#pragma once

#include "../core/gpu_memory.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

class GPUMesh {
public:
    GPUMesh();
    ~GPUMesh();

    GPUMesh(const GPUMesh&) = delete;
    GPUMesh& operator=(const GPUMesh&) = delete;

    GPUMesh(GPUMesh&& other) noexcept;
    GPUMesh& operator=(GPUMesh&& other) noexcept;

    void fromHostArrays(std::size_t nNodes, std::size_t nElements, const float* host_coords,
                        const int* host_conn, const int* host_offsets, const int* host_types);

    static GPUMesh fromNumpy(const pybind11::array_t<float>& coords,
                             const pybind11::array_t<int>& connectivity,
                             const pybind11::array_t<int>& offsets,
                             const pybind11::array_t<int>& types);

    const float* getNodeCoords() const { return node_coords_; }
    const int* getElementConnectivity() const { return elem_connectivity_; }
    const int* getElementOffsets() const { return elem_offsets_; }
    const int* getElementTypes() const { return elem_types_; }

    std::size_t getNodeCount() const { return nNodes_; }
    std::size_t getElementCount() const { return nElements_; }

    void getBoundingBox(float& xmin, float& ymin, float& zmin, float& xmax, float& ymax,
                        float& zmax) const;

private:
    void free_device();

    std::size_t nNodes_{0};
    std::size_t nElements_{0};
    std::size_t connSize_{0};

    float* node_coords_{nullptr};
    int* elem_connectivity_{nullptr};
    int* elem_offsets_{nullptr};
    int* elem_types_{nullptr};
};

} // namespace webaster::gpu
