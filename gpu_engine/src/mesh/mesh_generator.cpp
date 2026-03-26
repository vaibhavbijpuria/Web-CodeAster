#include "mesh_generator.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace webaster::gpu {

namespace {

int append_node(std::vector<float>& coords, float x, float y, float z) {
    int id = static_cast<int>(coords.size() / 3);
    coords.push_back(x);
    coords.push_back(y);
    coords.push_back(z);
    return id;
}

} // namespace

void MeshGenerator::pushHex8(std::vector<float>& coords, std::vector<int>& conn, std::vector<int>& offsets,
                            std::vector<int>& types, int baseNode, const int nidx[8]) const {
    (void)baseNode;
    int t0 = static_cast<int>(conn.size());
    for (int k = 0; k < 8; ++k) {
        conn.push_back(nidx[k]);
    }
    offsets.push_back(t0);
    types.push_back(static_cast<int>(ElementType::HEXA8));
}

void MeshGenerator::pushTet4(std::vector<float>& coords, std::vector<int>& conn, std::vector<int>& offsets,
                             std::vector<int>& types, const float p[4][3]) const {
    int ids[4];
    for (int k = 0; k < 4; ++k) {
        ids[k] = append_node(coords, p[k][0], p[k][1], p[k][2]);
    }
    int t0 = static_cast<int>(conn.size());
    for (int k = 0; k < 4; ++k) {
        conn.push_back(ids[k]);
    }
    offsets.push_back(t0);
    types.push_back(static_cast<int>(ElementType::TETRA4));
}

void MeshGenerator::pushQuad4(std::vector<float>& coords, std::vector<int>& conn, std::vector<int>& offsets,
                              std::vector<int>& types, const int nidx[4]) const {
    (void)coords;
    int t0 = static_cast<int>(conn.size());
    for (int k = 0; k < 4; ++k) {
        conn.push_back(nidx[k]);
    }
    offsets.push_back(t0);
    types.push_back(static_cast<int>(ElementType::QUAD4));
}

void MeshGenerator::pushTria3(std::vector<float>& coords, std::vector<int>& conn, std::vector<int>& offsets,
                              std::vector<int>& types, const int nidx[3]) const {
    (void)coords;
    int t0 = static_cast<int>(conn.size());
    for (int k = 0; k < 3; ++k) {
        conn.push_back(nidx[k]);
    }
    offsets.push_back(t0);
    types.push_back(static_cast<int>(ElementType::TRIA3));
}

GPUMesh MeshGenerator::generateBox(int nx, int ny, int nz, float lx, float ly, float lz) const {
    if (nx <= 0 || ny <= 0 || nz <= 0) {
        throw std::invalid_argument("MeshGenerator::generateBox: nx,ny,nz must be positive");
    }
    std::vector<float> coords;
    std::vector<int> conn;
    std::vector<int> offsets;
    std::vector<int> types;

    float dx = lx / std::max(1, nx);
    float dy = ly / std::max(1, ny);
    float dz = lz / std::max(1, nz);

    std::vector<std::vector<std::vector<int>>> nid(
        static_cast<std::size_t>(nx + 1),
        std::vector<std::vector<int>>(static_cast<std::size_t>(ny + 1), std::vector<int>(static_cast<std::size_t>(nz + 1), -1)));

    for (int i = 0; i <= nx; ++i) {
        for (int j = 0; j <= ny; ++j) {
            for (int k = 0; k <= nz; ++k) {
                float x = i * dx;
                float y = j * dy;
                float z = k * dz;
                nid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] =
                    append_node(coords, x, y, z);
            }
        }
    }

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                int v[8] = {
                    nid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)][static_cast<std::size_t>(k)],
                    nid[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(j)][static_cast<std::size_t>(k)],
                    nid[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(j + 1)][static_cast<std::size_t>(k)],
                    nid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j + 1)][static_cast<std::size_t>(k)],
                    nid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)][static_cast<std::size_t>(k + 1)],
                    nid[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(j)][static_cast<std::size_t>(k + 1)],
                    nid[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(j + 1)][static_cast<std::size_t>(k + 1)],
                    nid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j + 1)][static_cast<std::size_t>(k + 1)],
                };
                pushHex8(coords, conn, offsets, types, 0, v);
            }
        }
    }

    offsets.push_back(static_cast<int>(conn.size()));
    GPUMesh mesh;
    mesh.fromHostArrays(coords.size() / 3, offsets.size() > 0 ? offsets.size() - 1 : 0, coords.data(), conn.data(),
                        offsets.data(), types.data());
    return mesh;
}

GPUMesh MeshGenerator::generateCylinder(int nr, int ntheta, int nz, float r, float h) const {
    if (nr <= 0 || ntheta <= 0 || nz <= 0) {
        throw std::invalid_argument("MeshGenerator::generateCylinder: counts must be positive");
    }
    MeshGenerator inner;
    return inner.generateBox(nr, ntheta, nz, r, r, h);
}

GPUMesh MeshGenerator::generateSphere(int n, float radius) const {
    if (n < 4) {
        throw std::invalid_argument("MeshGenerator::generateSphere: n too small");
    }
    std::vector<float> coords;
    std::vector<int> conn;
    std::vector<int> offsets;
    std::vector<int> types;

    float p0[4][3] = {{radius, 0.f, 0.f}, {0.f, radius, 0.f}, {0.f, 0.f, radius}, {0.f, 0.f, 0.f}};
    pushTet4(coords, conn, offsets, types, p0);

    for (int s = 1; s < n; ++s) {
        float t = static_cast<float>(s) / static_cast<float>(n);
        float q[4][3] = {{radius * std::cos(t), 0.f, radius * std::sin(t)},
                         {0.f, radius * std::cos(t), radius * std::sin(t)},
                         {radius * std::sin(t), radius * std::cos(t), 0.f},
                         {0.f, 0.f, 0.f}};
        pushTet4(coords, conn, offsets, types, q);
    }

    offsets.push_back(static_cast<int>(conn.size()));
    GPUMesh mesh;
    mesh.fromHostArrays(coords.size() / 3, offsets.size() > 0 ? offsets.size() - 1 : 0, coords.data(), conn.data(),
                        offsets.data(), types.data());
    return mesh;
}

GPUMesh MeshGenerator::generatePlate(int nx, int ny, float lx, float ly, float thickness) const {
    (void)thickness;
    if (nx <= 0 || ny <= 0) {
        throw std::invalid_argument("MeshGenerator::generatePlate: nx,ny must be positive");
    }
    std::vector<float> coords;
    std::vector<int> conn;
    std::vector<int> offsets;
    std::vector<int> types;

    float dx = lx / std::max(1, nx);
    float dy = ly / std::max(1, ny);

    std::vector<std::vector<int>> nid(static_cast<std::size_t>(nx + 1),
                                      std::vector<int>(static_cast<std::size_t>(ny + 1), -1));
    for (int i = 0; i <= nx; ++i) {
        for (int j = 0; j <= ny; ++j) {
            nid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = append_node(coords, i * dx, j * dy, 0.f);
        }
    }

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            int v[4] = {nid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)],
                        nid[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(j)],
                        nid[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(j + 1)],
                        nid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j + 1)]};
            pushQuad4(coords, conn, offsets, types, v);
        }
    }

    offsets.push_back(static_cast<int>(conn.size()));
    GPUMesh mesh;
    mesh.fromHostArrays(coords.size() / 3, offsets.size() > 0 ? offsets.size() - 1 : 0, coords.data(), conn.data(),
                        offsets.data(), types.data());
    return mesh;
}

GPUMesh MeshGenerator::generateBeam(int n, float L) const {
    if (n <= 0) {
        throw std::invalid_argument("MeshGenerator::generateBeam: n must be positive");
    }
    MeshGenerator inner;
    return inner.generateBox(n, 1, 1, L, 1e-4f, 1e-4f);
}

GPUMesh MeshGenerator::generatePipeSection(float ri, float ro, int n) const {
    if (n < 3 || ri >= ro) {
        throw std::invalid_argument("MeshGenerator::generatePipeSection: invalid parameters");
    }
    std::vector<float> coords;
    std::vector<int> conn;
    std::vector<int> offsets;
    std::vector<int> types;

    std::vector<int> inner(static_cast<std::size_t>(n));
    std::vector<int> outer(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        float theta = 2.f * 3.1415926535f * static_cast<float>(i) / static_cast<float>(n);
        inner[static_cast<std::size_t>(i)] = append_node(coords, ri * std::cos(theta), ri * std::sin(theta), 0.f);
        outer[static_cast<std::size_t>(i)] = append_node(coords, ro * std::cos(theta), ro * std::sin(theta), 0.f);
    }
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        int v[3] = {inner[static_cast<std::size_t>(i)], inner[static_cast<std::size_t>(j)],
                    outer[static_cast<std::size_t>(i)]};
        pushTria3(coords, conn, offsets, types, v);
        int v2[3] = {inner[static_cast<std::size_t>(j)], outer[static_cast<std::size_t>(j)],
                     outer[static_cast<std::size_t>(i)]};
        pushTria3(coords, conn, offsets, types, v2);
    }

    offsets.push_back(static_cast<int>(conn.size()));
    GPUMesh mesh;
    mesh.fromHostArrays(coords.size() / 3, offsets.size() > 0 ? offsets.size() - 1 : 0, coords.data(), conn.data(),
                        offsets.data(), types.data());
    return mesh;
}

} // namespace webaster::gpu
