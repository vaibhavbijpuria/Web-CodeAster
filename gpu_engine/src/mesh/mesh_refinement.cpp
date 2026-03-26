#include "mesh_refinement.h"

#include "../core/gpu_memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace webaster::gpu {

namespace {

long long edge_key(int a, int b) {
    int lo = std::min(a, b);
    int hi = std::max(a, b);
    return (static_cast<long long>(lo) << 32) | static_cast<unsigned int>(hi);
}

} // namespace

int MeshRefinement::findOrCreateMidNode(std::unordered_map<long long, int>& edgeMap, std::vector<float>& coords,
                                        int a, int b, float wx, float wy, float wz) const {
    long long k = edge_key(a, b);
    auto it = edgeMap.find(k);
    if (it != edgeMap.end()) {
        return it->second;
    }
    float ax = coords[static_cast<std::size_t>(a) * 3 + 0];
    float ay = coords[static_cast<std::size_t>(a) * 3 + 1];
    float az = coords[static_cast<std::size_t>(a) * 3 + 2];
    float bx = coords[static_cast<std::size_t>(b) * 3 + 0];
    float by = coords[static_cast<std::size_t>(b) * 3 + 1];
    float bz = coords[static_cast<std::size_t>(b) * 3 + 2];
    int nid = static_cast<int>(coords.size() / 3);
    coords.push_back(wx * ax + (1.f - wx) * bx);
    coords.push_back(wy * ay + (1.f - wy) * by);
    coords.push_back(wz * az + (1.f - wz) * bz);
    edgeMap[k] = nid;
    return nid;
}

void MeshRefinement::splitTet4(const std::vector<float>& coords, const std::vector<int>& conn, int t0,
                               std::vector<float>& outCoords, std::vector<std::vector<int>>& outElems,
                               std::vector<int>& outTypes) const {
    std::unordered_map<long long, int> edgeMap;
    outCoords = coords;
    const int* e = &conn[static_cast<std::size_t>(t0)];
    int n0 = e[0], n1 = e[1], n2 = e[2], n3 = e[3];
    int m01 = findOrCreateMidNode(edgeMap, outCoords, n0, n1, 0.5f, 0.5f, 0.5f);
    int m02 = findOrCreateMidNode(edgeMap, outCoords, n0, n2, 0.5f, 0.5f, 0.5f);
    int m03 = findOrCreateMidNode(edgeMap, outCoords, n0, n3, 0.5f, 0.5f, 0.5f);
    int m12 = findOrCreateMidNode(edgeMap, outCoords, n1, n2, 0.5f, 0.5f, 0.5f);
    int m13 = findOrCreateMidNode(edgeMap, outCoords, n1, n3, 0.5f, 0.5f, 0.5f);
    int m23 = findOrCreateMidNode(edgeMap, outCoords, n2, n3, 0.5f, 0.5f, 0.5f);

    auto push_tet = [&](int a, int b, int c, int d) {
        outElems.push_back(std::vector<int>{a, b, c, d});
        outTypes.push_back(static_cast<int>(ElementType::TETRA4));
    };

    push_tet(n0, m01, m02, m03);
    push_tet(n1, m01, m12, m13);
    push_tet(n2, m02, m12, m23);
    push_tet(n3, m03, m13, m23);
    push_tet(m01, m02, m03, m12);
    push_tet(m12, m13, m23, m03);
    push_tet(m01, m12, m13, m02);
    push_tet(m02, m12, m23, m03);
}

void MeshRefinement::splitQuad4(const std::vector<float>& coords, const std::vector<int>& conn, int t0,
                                std::vector<float>& outCoords, std::vector<std::vector<int>>& outElems,
                                std::vector<int>& outTypes) const {
    std::unordered_map<long long, int> edgeMap;
    outCoords = coords;
    const int* e = &conn[static_cast<std::size_t>(t0)];
    int n0 = e[0], n1 = e[1], n2 = e[2], n3 = e[3];
    int m01 = findOrCreateMidNode(edgeMap, outCoords, n0, n1, 0.5f, 0.5f, 0.5f);
    int m12 = findOrCreateMidNode(edgeMap, outCoords, n1, n2, 0.5f, 0.5f, 0.5f);
    int m23 = findOrCreateMidNode(edgeMap, outCoords, n2, n3, 0.5f, 0.5f, 0.5f);
    int m30 = findOrCreateMidNode(edgeMap, outCoords, n3, n0, 0.5f, 0.5f, 0.5f);
    int cx = static_cast<int>(outCoords.size() / 3);
    float x = 0.f, y = 0.f, z = 0.f;
    for (int k = 0; k < 4; ++k) {
        int id = e[k];
        x += outCoords[static_cast<std::size_t>(id) * 3 + 0];
        y += outCoords[static_cast<std::size_t>(id) * 3 + 1];
        z += outCoords[static_cast<std::size_t>(id) * 3 + 2];
    }
    outCoords.push_back(x / 4.f);
    outCoords.push_back(y / 4.f);
    outCoords.push_back(z / 4.f);

    auto push_q = [&](int a, int b, int c, int d) {
        outElems.push_back(std::vector<int>{a, b, c, d});
        outTypes.push_back(static_cast<int>(ElementType::QUAD4));
    };

    push_q(n0, m01, cx, m30);
    push_q(m01, n1, m12, cx);
    push_q(cx, m12, n2, m23);
    push_q(m30, cx, m23, n3);
}

void MeshRefinement::splitTria3(const std::vector<float>& coords, const std::vector<int>& conn, int t0,
                                std::vector<float>& outCoords, std::vector<std::vector<int>>& outElems,
                                std::vector<int>& outTypes) const {
    std::unordered_map<long long, int> edgeMap;
    outCoords = coords;
    const int* e = &conn[static_cast<std::size_t>(t0)];
    int n0 = e[0], n1 = e[1], n2 = e[2];
    int m01 = findOrCreateMidNode(edgeMap, outCoords, n0, n1, 0.5f, 0.5f, 0.5f);
    int m12 = findOrCreateMidNode(edgeMap, outCoords, n1, n2, 0.5f, 0.5f, 0.5f);
    int m20 = findOrCreateMidNode(edgeMap, outCoords, n2, n0, 0.5f, 0.5f, 0.5f);
    auto push_t = [&](int a, int b, int c) {
        outElems.push_back(std::vector<int>{a, b, c});
        outTypes.push_back(static_cast<int>(ElementType::TRIA3));
    };
    push_t(n0, m01, m20);
    push_t(m01, n1, m12);
    push_t(m20, m12, n2);
    push_t(m01, m12, m20);
}

GPUMesh MeshRefinement::uniformRefine(const GPUMesh& mesh) const {
    const int nEl = static_cast<int>(mesh.getElementCount());
    if (nEl != 1) {
        throw std::runtime_error(
            "MeshRefinement::uniformRefine: multi-element global merging is not implemented; use a single element.");
    }
    const int nNodes = static_cast<int>(mesh.getNodeCount());

    std::vector<float> coords(static_cast<std::size_t>(nNodes) * 3);
    std::vector<int> offsets(static_cast<std::size_t>(nEl) + 1);
    std::vector<int> conn;
    std::vector<int> types(static_cast<std::size_t>(nEl));

    memcpy_d2h_sync(coords.data(), mesh.getNodeCoords(), coords.size() * sizeof(float));
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nEl)]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }
    memcpy_d2h_sync(types.data(), mesh.getElementTypes(), types.size() * sizeof(int));

    std::vector<float> outCoords;
    std::vector<std::vector<int>> outElems;
    std::vector<int> outTypes;

    int e = 0;
    int t0 = offsets[static_cast<std::size_t>(e)];
    int et = types[static_cast<std::size_t>(e)];
    if (et == static_cast<int>(ElementType::HEXA8)) {
        std::vector<int> el;
        for (int k = t0; k < offsets[static_cast<std::size_t>(e + 1)]; ++k) {
            el.push_back(conn[static_cast<std::size_t>(k)]);
        }
        outElems.push_back(el);
        outTypes.push_back(et);
        outCoords = coords;
    } else if (et == static_cast<int>(ElementType::TETRA4)) {
        splitTet4(coords, conn, t0, outCoords, outElems, outTypes);
    } else if (et == static_cast<int>(ElementType::QUAD4)) {
        splitQuad4(coords, conn, t0, outCoords, outElems, outTypes);
    } else if (et == static_cast<int>(ElementType::TRIA3)) {
        splitTria3(coords, conn, t0, outCoords, outElems, outTypes);
    }

    std::vector<int> flat;
    for (const auto& el : outElems) {
        for (int v : el) {
            flat.push_back(v);
        }
    }
    std::vector<int> off;
    off.push_back(0);
    std::size_t acc = 0;
    for (const auto& el : outElems) {
        acc += el.size();
        off.push_back(static_cast<int>(acc));
    }

    GPUMesh out;
    out.fromHostArrays(outCoords.size() / 3, outElems.size(), outCoords.data(), flat.data(), off.data(),
                       outTypes.data());
    return out;
}

GPUMesh MeshRefinement::adaptiveRefine(const GPUMesh& mesh, const std::vector<float>& elementError,
                                       float threshold) const {
    const int nEl = static_cast<int>(mesh.getElementCount());
    if (static_cast<int>(elementError.size()) != nEl) {
        throw std::invalid_argument("MeshRefinement::adaptiveRefine: error field size mismatch");
    }
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    std::vector<float> coords(static_cast<std::size_t>(nNodes) * 3);
    std::vector<int> offsets(static_cast<std::size_t>(nEl) + 1);
    std::vector<int> conn;
    std::vector<int> types(static_cast<std::size_t>(nEl));
    memcpy_d2h_sync(coords.data(), mesh.getNodeCoords(), coords.size() * sizeof(float));
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nEl)]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }
    memcpy_d2h_sync(types.data(), mesh.getElementTypes(), types.size() * sizeof(int));

    std::vector<float> outCoords = coords;
    std::vector<std::vector<int>> outElems;
    std::vector<int> outTypes;

    for (int e = 0; e < nEl; ++e) {
        int t0 = offsets[static_cast<std::size_t>(e)];
        int t1 = offsets[static_cast<std::size_t>(e + 1)];
        int et = types[static_cast<std::size_t>(e)];
        if (elementError[static_cast<std::size_t>(e)] < threshold) {
            std::vector<int> el;
            for (int k = t0; k < t1; ++k) {
                el.push_back(conn[static_cast<std::size_t>(k)]);
            }
            outElems.push_back(el);
            outTypes.push_back(et);
        } else {
            if (et == static_cast<int>(ElementType::HEXA8)) {
                std::vector<int> el;
                for (int k = t0; k < t1; ++k) {
                    el.push_back(conn[static_cast<std::size_t>(k)]);
                }
                outElems.push_back(el);
                outTypes.push_back(et);
            } else if (et == static_cast<int>(ElementType::TETRA4)) {
                splitTet4(coords, conn, t0, outCoords, outElems, outTypes);
            } else if (et == static_cast<int>(ElementType::QUAD4)) {
                splitQuad4(coords, conn, t0, outCoords, outElems, outTypes);
            } else if (et == static_cast<int>(ElementType::TRIA3)) {
                splitTria3(coords, conn, t0, outCoords, outElems, outTypes);
            }
        }
    }

    std::vector<int> flat;
    for (const auto& el : outElems) {
        for (int v : el) {
            flat.push_back(v);
        }
    }
    std::vector<int> off;
    off.push_back(0);
    std::size_t acc = 0;
    for (const auto& el : outElems) {
        acc += el.size();
        off.push_back(static_cast<int>(acc));
    }

    GPUMesh out;
    out.fromHostArrays(outCoords.size() / 3, outElems.size(), outCoords.data(), flat.data(), off.data(),
                       outTypes.data());
    return out;
}

} // namespace webaster::gpu
