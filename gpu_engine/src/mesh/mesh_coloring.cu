#include "mesh_coloring.h"

#include "../core/gpu_memory.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace webaster::gpu {

MeshColoring::MeshColoring() = default;

MeshColoring::~MeshColoring() {
    free_device();
}

void MeshColoring::free_device() {
    device_free(elem_colors_);
    elem_colors_ = nullptr;
}

MeshColoring::MeshColoring(MeshColoring&& other) noexcept
    : elem_colors_(other.elem_colors_), nElements_(other.nElements_), nColors_(other.nColors_) {
    other.elem_colors_ = nullptr;
    other.nElements_ = 0;
    other.nColors_ = 0;
}

MeshColoring& MeshColoring::operator=(MeshColoring&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_device();
    elem_colors_ = other.elem_colors_;
    nElements_ = other.nElements_;
    nColors_ = other.nColors_;
    other.elem_colors_ = nullptr;
    other.nElements_ = 0;
    other.nColors_ = 0;
    return *this;
}

void MeshColoring::colorMesh(const GPUMesh& mesh) {
    free_device();
    nElements_ = mesh.getElementCount();
    if (nElements_ == 0) {
        nColors_ = 0;
        return;
    }
    std::vector<int> offsets(nElements_ + 1);
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    std::vector<int> conn(static_cast<std::size_t>(offsets[nElements_]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }

    std::vector<std::vector<int>> adj(nElements_);
    std::map<std::pair<int, int>, std::vector<int>> edge_map;
    auto add_edge = [&](int a, int b, int eid) {
        int u = std::min(a, b);
        int v = std::max(a, b);
        edge_map[{u, v}].push_back(eid);
    };

    for (std::size_t e = 0; e < nElements_; ++e) {
        int t0 = offsets[e];
        int t1 = offsets[e + 1];
        std::vector<int> nodes;
        for (int k = t0; k < t1; ++k) {
            nodes.push_back(conn[static_cast<std::size_t>(k)]);
        }
        std::size_t nn = nodes.size();
        for (std::size_t i = 0; i < nn; ++i) {
            for (std::size_t j = i + 1; j < nn; ++j) {
                add_edge(nodes[i], nodes[j], static_cast<int>(e));
            }
        }
    }

    for (const auto& kv : edge_map) {
        const auto& es = kv.second;
        for (std::size_t i = 0; i < es.size(); ++i) {
            for (std::size_t j = i + 1; j < es.size(); ++j) {
                int e1 = es[i];
                int e2 = es[j];
                adj[static_cast<std::size_t>(e1)].push_back(e2);
                adj[static_cast<std::size_t>(e2)].push_back(e1);
            }
        }
    }

    std::vector<int> color(static_cast<std::size_t>(nElements_), -1);
    nColors_ = 0;
    for (std::size_t e = 0; e < nElements_; ++e) {
        std::set<int> used;
        for (int nb : adj[e]) {
            if (nb >= 0 && static_cast<std::size_t>(nb) < nElements_ &&
                color[static_cast<std::size_t>(nb)] >= 0) {
                used.insert(color[static_cast<std::size_t>(nb)]);
            }
        }
        int c = 0;
        while (used.count(c)) {
            ++c;
        }
        color[e] = c;
        if (static_cast<std::size_t>(c + 1) > nColors_) {
            nColors_ = static_cast<std::size_t>(c + 1);
        }
    }

    elem_colors_ = static_cast<int*>(device_alloc(nElements_ * sizeof(int)));
    memcpy_h2d_sync(elem_colors_, color.data(), nElements_ * sizeof(int));
}

void MeshColoring::getColorGroups(std::vector<std::vector<int>>& groupsHost) const {
    groupsHost.assign(nColors_, {});
    if (nElements_ == 0) {
        return;
    }
    std::vector<int> host(nElements_);
    memcpy_d2h_sync(host.data(), elem_colors_, nElements_ * sizeof(int));
    for (std::size_t e = 0; e < nElements_; ++e) {
        int c = host[e];
        if (c >= 0 && static_cast<std::size_t>(c) < nColors_) {
            groupsHost[static_cast<std::size_t>(c)].push_back(static_cast<int>(e));
        }
    }
}

} // namespace webaster::gpu
