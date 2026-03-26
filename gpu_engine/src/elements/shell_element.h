#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

enum class ShellElementType { TRIA3 = 0, QUAD4 = 1, QUAD8 = 2 };

constexpr int kShellDofPerNode = 5;

struct ShellMaterialProps {
    float E{210e9f};
    float nu{0.3f};
    float rho{7850.f};
    float thickness{0.01f};
    float k_shear{5.f / 6.f};
};

__host__ __device__ int shellNodesPerElement(ShellElementType t);

__host__ __device__ int shellDofCount(ShellElementType t);

__host__ void shellQuad4LocalCoords(float xi, float eta, float* N, float* dNdxi, float* dNdeta);

__host__ void shellTria3LocalCoords(float xi, float eta, float* N, float* dNdxi, float* dNdeta);

__host__ void shellQuad8LocalCoords(float xi, float eta, float* N, float* dNdxi, float* dNdeta);

__host__ void shellJacobianQuad4(const float* node_xyz, const float* dNdxi, const float* dNdeta, int num_nodes,
                                 float& detJ, float J[3][3], float invJ[3][3]);

__host__ void shellBMatrixMindlin(const float* dNdx, const float* dNdy, const float* N, int num_nodes, float zeta,
                                  float t, float B[6][32]);

__host__ void multiplyBtDB_Shell(const float B[6][32], const float D[6][6], int ncols, float Kpart[32][32]);

__host__ void shellElasticDMatrix(const ShellMaterialProps& mat, float D[6][6]);

__host__ void assembleShellStiffnessQuad4Host(const float* node_xyz4, const ShellMaterialProps& mat, float* K_out,
                                              int bending_gp, int thickness_gp, bool selective_shear);

__host__ void assembleShellMassQuad4Host(const float* node_xyz4, const ShellMaterialProps& mat, float* M_out,
                                         int thickness_gp);

__host__ void shellPressureLoadQuad4Host(const float* node_xyz4, float pressure, float* F_out);

__host__ void shellGravityLoadQuad4Host(const float* node_xyz4, const ShellMaterialProps& mat, const float g[3],
                                        float* F_out);

__host__ void shellRecoverStressQuad4Host(const float* node_xyz4, const ShellMaterialProps& mat,
                                          const float* elem_disp20, float sigma_top[6], float sigma_bot[6]);

__global__ void computeShellStiffness(const float* node_coords, const int* elem_conn, const int* elem_types,
                                      const ShellMaterialProps* mat_props, float* elem_K, int nElements,
                                      int bending_gp, int thickness_gp, int selective_shear);

} // namespace webaster::gpu
