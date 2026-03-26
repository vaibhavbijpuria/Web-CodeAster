#include "gpu_mesh.h"

#include "../core/error_handler.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace webaster::gpu {

GPUMesh::GPUMesh() = default;

GPUMesh::~GPUMesh() {
    free_device();
}

void GPUMesh::free_device() {
    device_free(node_coords_);
    device_free(elem_connectivity_);
    device_free(elem_offsets_);
    device_free(elem_types_);
    node_coords_ = nullptr;
    elem_connectivity_ = nullptr;
    elem_offsets_ = nullptr;
    elem_types_ = nullptr;
}

GPUMesh::GPUMesh(GPUMesh&& other) noexcept
    : nNodes_(other.nNodes_), nElements_(other.nElements_), connSize_(other.connSize_),
      node_coords_(other.node_coords_), elem_connectivity_(other.elem_connectivity_),
      elem_offsets_(other.elem_offsets_), elem_types_(other.elem_types_) {
    other.nNodes_ = 0;
    other.nElements_ = 0;
    other.connSize_ = 0;
    other.node_coords_ = nullptr;
    other.elem_connectivity_ = nullptr;
    other.elem_offsets_ = nullptr;
    other.elem_types_ = nullptr;
}

GPUMesh& GPUMesh::operator=(GPUMesh&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_device();
    nNodes_ = other.nNodes_;
    nElements_ = other.nElements_;
    connSize_ = other.connSize_;
    node_coords_ = other.node_coords_;
    elem_connectivity_ = other.elem_connectivity_;
    elem_offsets_ = other.elem_offsets_;
    elem_types_ = other.elem_types_;
    other.nNodes_ = 0;
    other.nElements_ = 0;
    other.connSize_ = 0;
    other.node_coords_ = nullptr;
    other.elem_connectivity_ = nullptr;
    other.elem_offsets_ = nullptr;
    other.elem_types_ = nullptr;
    return *this;
}

void GPUMesh::fromHostArrays(std::size_t nNodes, std::size_t nElements, const float* host_coords,
                             const int* host_conn, const int* host_offsets, const int* host_types) {
    free_device();
    nNodes_ = nNodes;
    nElements_ = nElements;
    if (nElements > 0) {
        connSize_ = static_cast<std::size_t>(host_offsets[nElements]);
    } else {
        connSize_ = 0;
    }
    if (nNodes > 0) {
        node_coords_ = static_cast<float*>(device_alloc(3 * nNodes * sizeof(float)));
        memcpy_h2d_sync(node_coords_, host_coords, 3 * nNodes * sizeof(float));
    }
    if (nElements > 0) {
        elem_offsets_ = static_cast<int*>(device_alloc((nElements + 1) * sizeof(int)));
        memcpy_h2d_sync(elem_offsets_, host_offsets, (nElements + 1) * sizeof(int));
        elem_types_ = static_cast<int*>(device_alloc(nElements * sizeof(int)));
        memcpy_h2d_sync(elem_types_, host_types, nElements * sizeof(int));
        if (connSize_ > 0) {
            elem_connectivity_ = static_cast<int*>(device_alloc(connSize_ * sizeof(int)));
            memcpy_h2d_sync(elem_connectivity_, host_conn, connSize_ * sizeof(int));
        }
    }
}

GPUMesh GPUMesh::fromNumpy(const pybind11::array_t<float>& coords,
                           const pybind11::array_t<int>& connectivity,
                           const pybind11::array_t<int>& offsets,
                           const pybind11::array_t<int>& types) {
    pybind11::buffer_info bc = coords.request();
    pybind11::buffer_info bconn = connectivity.request();
    pybind11::buffer_info bo = offsets.request();
    pybind11::buffer_info bt = types.request();
    if (bc.ndim != 1 && bc.ndim != 2) {
        throw std::invalid_argument("coords must be 1D or 2D");
    }
    std::size_t nNodes = 0;
    if (bc.ndim == 2) {
        if (bc.shape[1] != 3) {
            throw std::invalid_argument("coords shape must be (N,3)");
        }
        nNodes = static_cast<std::size_t>(bc.shape[0]);
    } else {
        if (static_cast<std::size_t>(bc.shape[0]) % 3 != 0) {
            throw std::invalid_argument("coords length must be multiple of 3");
        }
        nNodes = static_cast<std::size_t>(bc.shape[0]) / 3;
    }
    std::vector<float> host_coords(3 * nNodes);
    if (bc.ndim == 2) {
        const float* p = static_cast<const float*>(bc.ptr);
        for (std::size_t i = 0; i < nNodes; ++i) {
            host_coords[3 * i + 0] = p[i * 3 + 0];
            host_coords[3 * i + 1] = p[i * 3 + 1];
            host_coords[3 * i + 2] = p[i * 3 + 2];
        }
    } else {
        std::memcpy(host_coords.data(), bc.ptr, host_coords.size() * sizeof(float));
    }
    if (bo.ndim != 1 || bt.ndim != 1) {
        throw std::invalid_argument("offsets/types must be 1-D");
    }
    std::size_t offCount = static_cast<std::size_t>(bo.shape[0]);
    if (offCount == 0) {
        throw std::invalid_argument("offsets empty");
    }
    std::size_t nEl = offCount - 1;
    std::vector<int> off(offCount);
    std::memcpy(off.data(), bo.ptr, off.size() * sizeof(int));
    std::vector<int> conn(static_cast<std::size_t>(bconn.shape[0]));
    std::memcpy(conn.data(), bconn.ptr, conn.size() * sizeof(int));
    std::vector<int> et(static_cast<std::size_t>(bt.shape[0]));
    std::memcpy(et.data(), bt.ptr, et.size() * sizeof(int));
    GPUMesh mesh;
    mesh.fromHostArrays(nNodes, nEl, host_coords.data(), conn.data(), off.data(), et.data());
    return mesh;
}

void GPUMesh::getBoundingBox(float& xmin, float& ymin, float& zmin, float& xmax, float& ymax,
                             float& zmax) const {
    if (nNodes_ == 0) {
        xmin = ymin = zmin = xmax = ymax = zmax = 0.f;
        return;
    }
    std::vector<float> host(3 * nNodes_);
    memcpy_d2h_sync(host.data(), node_coords_, host.size() * sizeof(float));
    xmin = ymin = zmin = std::numeric_limits<float>::infinity();
    xmax = ymax = zmax = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < nNodes_; ++i) {
        float x = host[3 * i + 0];
        float y = host[3 * i + 1];
        float z = host[3 * i + 2];
        xmin = std::min(xmin, x);
        ymin = std::min(ymin, y);
        zmin = std::min(zmin, z);
        xmax = std::max(xmax, x);
        ymax = std::max(ymax, y);
        zmax = std::max(zmax, z);
    }
}

} // namespace webaster::gpu
