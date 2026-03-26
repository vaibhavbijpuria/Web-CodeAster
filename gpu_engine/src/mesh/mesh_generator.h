#pragma once

/**
 * Host-side structured mesh builders that populate `GPUMesh` with VTK-style connectivity
 * offsets and element type codes for the WebAster GPU element library.
 */

#include "gpu_mesh.h"

#include "../elements/shape_functions.h"

#include <array>
#include <cstddef>
#include <vector>

namespace webaster::gpu {

class MeshGenerator {
public:
    MeshGenerator() = default;

    GPUMesh generateBox(int nx, int ny, int nz, float lx, float ly, float lz) const;
    GPUMesh generateCylinder(int nr, int ntheta, int nz, float r, float h) const;
    GPUMesh generateSphere(int n, float radius) const;
    GPUMesh generatePlate(int nx, int ny, float lx, float ly, float thickness) const;
    GPUMesh generateBeam(int n, float L) const;
    GPUMesh generatePipeSection(float ri, float ro, int n) const;

private:
    void pushHex8(std::vector<float>& coords, std::vector<int>& conn, std::vector<int>& offsets,
                  std::vector<int>& types, int baseNode, const int nidx[8]) const;
    void pushTet4(std::vector<float>& coords, std::vector<int>& conn, std::vector<int>& offsets,
                  std::vector<int>& types, const float p[4][3]) const;
    void pushQuad4(std::vector<float>& coords, std::vector<int>& conn, std::vector<int>& offsets,
                   std::vector<int>& types, const int nidx[4]) const;
    void pushTria3(std::vector<float>& coords, std::vector<int>& conn, std::vector<int>& offsets,
                   std::vector<int>& types, const int nidx[3]) const;
};

} // namespace webaster::gpu
