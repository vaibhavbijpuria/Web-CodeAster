#include "mesh_topology.h"

#include "../core/gpu_memory.h"
#include "../elements/shape_functions.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace webaster::gpu {

namespace {

struct FaceKey {
    int v0;
    int v1;
    int v2;
    bool operator<(const FaceKey& o) const {
        return std::tie(v0, v1, v2) < std::tie(o.v0, o.v1, o.v2);
    }
};

FaceKey sort3(int a, int b, int c) {
    int x0 = std::min({a, b, c});
    int x2 = std::max({a, b, c});
    int x1 = a + b + c - x0 - x2;
    return {x0, x1, x2};
}

} // namespace

MeshTopology::MeshTopology() = default;

MeshTopology::~MeshTopology() {
    free_device();
}

void MeshTopology::free_device() {
    device_free(n2e_row_);
    device_free(n2e_col_);
    device_free(e2e_row_);
    device_free(e2e_col_);
    device_free(bnd_faces_);
    n2e_row_ = n2e_col_ = nullptr;
    e2e_row_ = e2e_col_ = nullptr;
    bnd_faces_ = nullptr;
    n2e_nnz_ = e2e_nnz_ = 0;
    nBndFaces_ = 0;
}

MeshTopology::MeshTopology(MeshTopology&& other) noexcept
    : n2e_row_(other.n2e_row_), n2e_col_(other.n2e_col_), n2e_nnz_(other.n2e_nnz_),
      e2e_row_(other.e2e_row_), e2e_col_(other.e2e_col_), e2e_nnz_(other.e2e_nnz_),
      bnd_faces_(other.bnd_faces_), nBndFaces_(other.nBndFaces_), nNodes_(other.nNodes_),
      nElements_(other.nElements_) {
    other.n2e_row_ = nullptr;
    other.n2e_col_ = nullptr;
    other.e2e_row_ = nullptr;
    other.e2e_col_ = nullptr;
    other.bnd_faces_ = nullptr;
}

MeshTopology& MeshTopology::operator=(MeshTopology&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_device();
    n2e_row_ = other.n2e_row_;
    n2e_col_ = other.n2e_col_;
    n2e_nnz_ = other.n2e_nnz_;
    e2e_row_ = other.e2e_row_;
    e2e_col_ = other.e2e_col_;
    e2e_nnz_ = other.e2e_nnz_;
    bnd_faces_ = other.bnd_faces_;
    nBndFaces_ = other.nBndFaces_;
    nNodes_ = other.nNodes_;
    nElements_ = other.nElements_;
    other.n2e_row_ = nullptr;
    other.n2e_col_ = nullptr;
    other.e2e_row_ = nullptr;
    other.e2e_col_ = nullptr;
    other.bnd_faces_ = nullptr;
    return *this;
}

void MeshTopology::buildFromMesh(const GPUMesh& mesh) {
    free_device();
    nNodes_ = mesh.getNodeCount();
    nElements_ = mesh.getElementCount();
    if (nElements_ == 0) {
        return;
    }

    std::vector<int> offsets(nElements_ + 1);
    std::vector<int> types(nElements_);
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    memcpy_d2h_sync(types.data(), mesh.getElementTypes(), nElements_ * sizeof(int));
    std::vector<int> conn(static_cast<std::size_t>(offsets[nElements_]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }

    std::vector<std::vector<int>> node_to_elem(nNodes_);
    for (std::size_t e = 0; e < nElements_; ++e) {
        int t0 = offsets[e];
        int t1 = offsets[e + 1];
        for (int k = t0; k < t1; ++k) {
            int nid = conn[static_cast<std::size_t>(k)];
            if (nid >= 0 && static_cast<std::size_t>(nid) < nNodes_) {
                node_to_elem[static_cast<std::size_t>(nid)].push_back(static_cast<int>(e));
            }
        }
    }

    std::vector<int> n2e_rp(nNodes_ + 1, 0);
    for (std::size_t i = 0; i < nNodes_; ++i) {
        n2e_rp[i + 1] = n2e_rp[i] + static_cast<int>(node_to_elem[i].size());
    }
    n2e_nnz_ = static_cast<std::size_t>(n2e_rp[nNodes_]);
    std::vector<int> n2e_ci(n2e_nnz_);
    for (std::size_t i = 0; i < nNodes_; ++i) {
        int base = n2e_rp[i];
        int k = 0;
        for (int e : node_to_elem[i]) {
            n2e_ci[static_cast<std::size_t>(base + k)] = e;
            ++k;
        }
    }

    std::map<FaceKey, std::vector<int>> face_map;
    auto add_face = [&](int a, int b, int c, int eid) {
        FaceKey fk = sort3(a, b, c);
        face_map[fk].push_back(eid);
    };

    for (std::size_t e = 0; e < nElements_; ++e) {
        ElementType et = static_cast<ElementType>(types[e]);
        int t0 = offsets[e];
        int nnode = offsets[e + 1] - t0;
        const int* ec = &conn[static_cast<std::size_t>(t0)];
        if (et == ElementType::TETRA4 || et == ElementType::TETRA10) {
            if (nnode >= 4) {
                add_face(ec[0], ec[1], ec[2], static_cast<int>(e));
                add_face(ec[0], ec[1], ec[3], static_cast<int>(e));
                add_face(ec[1], ec[2], ec[3], static_cast<int>(e));
                add_face(ec[1], ec[2], ec[3], static_cast<int>(e));
            }
        } else if (et == ElementType::HEXA8 || et == ElementType::HEXA20) {
            if (nnode >= 8) {
                add_face(ec[0], ec[1], ec[2], static_cast<int>(e));
                add_face(ec[4], ec[5], ec[6], static_cast<int>(e));
                add_face(ec[0], ec[1], ec[4], static_cast<int>(e));
                add_face(ec[1], ec[2], ec[5], static_cast<int>(e));
                add_face(ec[2], ec[3], ec[6], static_cast<int>(e));
                add_face(ec[3], ec[0], ec[7], static_cast<int>(e));
            }
        }
    }

    std::vector<std::vector<int>> e2e(nElements_);
    for (const auto& kv : face_map) {
        const auto& elems = kv.second;
        for (std::size_t i = 0; i < elems.size(); ++i) {
            for (std::size_t j = i + 1; j < elems.size(); ++j) {
                int e1 = elems[i];
                int e2 = elems[j];
                e2e[static_cast<std::size_t>(e1)].push_back(e2);
                e2e[static_cast<std::size_t>(e2)].push_back(e1);
            }
        }
    }

    std::vector<int> e2e_rp(nElements_ + 1, 0);
    for (std::size_t i = 0; i < nElements_; ++i) {
        std::sort(e2e[i].begin(), e2e[i].end());
        e2e[i].erase(std::unique(e2e[i].begin(), e2e[i].end()), e2e[i].end());
        e2e_rp[i + 1] = e2e_rp[i] + static_cast<int>(e2e[i].size());
    }
    e2e_nnz_ = static_cast<std::size_t>(e2e_rp[nElements_]);
    std::vector<int> e2e_ci(e2e_nnz_);
    for (std::size_t i = 0; i < nElements_; ++i) {
        int base = e2e_rp[i];
        int k = 0;
        for (int e : e2e[i]) {
            e2e_ci[static_cast<std::size_t>(base + k)] = e;
            ++k;
        }
    }

    std::vector<int> bnd;
    for (const auto& kv : face_map) {
        if (kv.second.size() == 1) {
            const FaceKey& fk = kv.first;
            bnd.push_back(fk.v0);
            bnd.push_back(fk.v1);
            bnd.push_back(fk.v2);
        }
    }
    nBndFaces_ = bnd.size() / 3;

    n2e_row_ = static_cast<int*>(device_alloc((nNodes_ + 1) * sizeof(int)));
    n2e_col_ = static_cast<int*>(device_alloc(n2e_nnz_ * sizeof(int)));
    memcpy_h2d_sync(n2e_row_, n2e_rp.data(), (nNodes_ + 1) * sizeof(int));
    memcpy_h2d_sync(n2e_col_, n2e_ci.data(), n2e_nnz_ * sizeof(int));

    e2e_row_ = static_cast<int*>(device_alloc((nElements_ + 1) * sizeof(int)));
    e2e_col_ = static_cast<int*>(device_alloc(e2e_nnz_ * sizeof(int)));
    memcpy_h2d_sync(e2e_row_, e2e_rp.data(), (nElements_ + 1) * sizeof(int));
    memcpy_h2d_sync(e2e_col_, e2e_ci.data(), e2e_nnz_ * sizeof(int));

    if (!bnd.empty()) {
        bnd_faces_ = static_cast<int*>(device_alloc(bnd.size() * sizeof(int)));
        memcpy_h2d_sync(bnd_faces_, bnd.data(), bnd.size() * sizeof(int));
    }
}

} // namespace webaster::gpu
