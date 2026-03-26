#include "../materials/elastic.h"
#include "gauss_quadrature.h"
#include "jacobian.h"
#include "shape_functions.h"
#include "stiffness_kernel.h"
#include "strain_displacement.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace webaster::gpu {

__device__ int getElementDOFs(ElementType et) {
    return element_max_nodes(et) * 3;
}

namespace {

__device__ void add_Bt_D_B_6(const float B[6][kStrainBMaxDof], int dof, const float D[6][6], float* Ke, float factor) {
    float DB[6][kStrainBMaxDof];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < dof; ++j) {
            float s = 0.f;
            for (int k = 0; k < 6; ++k) {
                s += D[i][k] * B[k][j];
            }
            DB[i][j] = s;
        }
    }
    for (int i = 0; i < dof; ++i) {
        for (int j = 0; j < dof; ++j) {
            float s = 0.f;
            for (int k = 0; k < 6; ++k) {
                s += B[k][i] * DB[k][j];
            }
            Ke[i * dof + j] += s * factor;
        }
    }
}

__device__ void add_Bt_D_B_3(const float B[3][64], int dof, const float D[3][3], float* Ke, float factor) {
    float DB[3][64];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < dof; ++j) {
            float s = 0.f;
            for (int k = 0; k < 3; ++k) {
                s += D[i][k] * B[k][j];
            }
            DB[i][j] = s;
        }
    }
    for (int i = 0; i < dof; ++i) {
        for (int j = 0; j < dof; ++j) {
            float s = 0.f;
            for (int k = 0; k < 3; ++k) {
                s += B[k][i] * DB[k][j];
            }
            Ke[i * dof + j] += s * factor;
        }
    }
}

__device__ bool is_solid_3d(ElementType et) {
    switch (et) {
    case ElementType::TETRA4:
    case ElementType::TETRA10:
    case ElementType::HEXA8:
    case ElementType::HEXA20:
    case ElementType::PENTA6:
    case ElementType::PENTA15:
    case ElementType::PYRA5:
    case ElementType::PYRA13:
        return true;
    default:
        return false;
    }
}

__device__ bool is_plane_2d(ElementType et) {
    switch (et) {
    case ElementType::TRIA3:
    case ElementType::TRIA6:
    case ElementType::QUAD4:
    case ElementType::QUAD8:
    case ElementType::QUAD9:
        return true;
    default:
        return false;
    }
}

__device__ void integrate_stiffness_3d(ElementType et, float coords[3][kJacobianMaxNodes], float E, float nu,
                                        float* Ke, int gaussOrder) {
    float Df[36];
    computeIsotropicElasticity3D(E, nu, Df);
    float D6[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            D6[i][j] = Df[i * 6 + j];
        }
    }
    GaussRule rule{};
    fillGaussRuleOnDevice(et, gaussOrder, rule);
    float N[kMaxShapeNodes];
    float dNdxi[kMaxShapeNodes][3];
    int nn = 0;
    for (int gp = 0; gp < rule.nPoints; ++gp) {
        eval_shape_and_grad(et, rule.xi[gp], rule.eta[gp], rule.zeta[gp], N, dNdxi, nn);
        float J[3][3];
        computeJacobian3D(coords, dNdxi, nn, J);
        float Jinv[3][3];
        float detJ = invertJacobian3D(J, Jinv);
        float dNdx[kMaxShapeNodes][3];
        mapGradients(Jinv, dNdxi, dNdx, nn, 3);
        float B[6][kStrainBMaxDof];
        computeBMatrix3D(dNdx, nn, B);
        int dof = 3 * nn;
        float dV = fabsf(detJ) * rule.w[gp];
        add_Bt_D_B_6(B, dof, D6, Ke, dV);
    }
}

__device__ void integrate_stiffness_2d_plane(ElementType et, float coords[3][kJacobianMaxNodes], float E, float nu,
                                             float* Ke, int gaussOrder) {
    float Dp[9];
    computePlaneStressD(E, nu, Dp);
    float D3[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            D3[i][j] = Dp[i * 3 + j];
        }
    }
    GaussRule rule{};
    fillGaussRuleOnDevice(et, gaussOrder, rule);
    float N[kMaxShapeNodes];
    float dNdxi[kMaxShapeNodes][3];
    int nn = 0;
    for (int gp = 0; gp < rule.nPoints; ++gp) {
        eval_shape_and_grad(et, rule.xi[gp], rule.eta[gp], rule.zeta[gp], N, dNdxi, nn);
        float J[3][3];
        computeJacobian3D(coords, dNdxi, nn, J);
        float J2[2][2] = {{J[0][0], J[0][1]}, {J[1][0], J[1][1]}};
        float Jinv2[2][2];
        float det2 = invertJacobian2D_plane(J2, Jinv2);
        float dNdx[kMaxShapeNodes][3];
        for (int a = 0; a < nn; ++a) {
            dNdx[a][0] = Jinv2[0][0] * dNdxi[a][0] + Jinv2[1][0] * dNdxi[a][1];
            dNdx[a][1] = Jinv2[0][1] * dNdxi[a][0] + Jinv2[1][1] * dNdxi[a][1];
            dNdx[a][2] = 0.f;
        }
        float B[3][64];
        computeBMatrixPlaneStress(dNdx, nn, B);
        int dof = 2 * nn;
        float dA = fabsf(det2) * rule.w[gp];
        add_Bt_D_B_3(B, dof, D3, Ke, dA);
    }
}

} // namespace

__global__ void computeElementStiffness3D(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                          const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                          int dofPerElem, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    int nnode = t1 - t0;
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float E = mat_props[e * 16 + 0];
    float nu = mat_props[e * 16 + 1];
    float* Ke = elem_K + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem) *
                            static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem * dofPerElem; ++i) {
        Ke[i] = 0.f;
    }
    if (!is_solid_3d(et)) {
        return;
    }
    int nn = element_max_nodes(et);
    if (nnode < nn) {
        return;
    }
    float coords[3][kJacobianMaxNodes] = {};
    for (int a = 0; a < nn; ++a) {
        int nid = elem_conn[t0 + a];
        coords[0][a] = node_coords[3 * nid + 0];
        coords[1][a] = node_coords[3 * nid + 1];
        coords[2][a] = node_coords[3 * nid + 2];
    }
    integrate_stiffness_3d(et, coords, E, nu, Ke, gaussOrder);
}

__global__ void computeElementStiffness2D(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                          const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                          int dofPerElem, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    int nnode = t1 - t0;
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float E = mat_props[e * 16 + 0];
    float nu = mat_props[e * 16 + 1];
    float* Ke = elem_K + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem) *
                            static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem * dofPerElem; ++i) {
        Ke[i] = 0.f;
    }
    if (!is_plane_2d(et)) {
        return;
    }
    int nn = element_max_nodes(et);
    if (nnode < nn) {
        return;
    }
    float coords[3][kJacobianMaxNodes] = {};
    for (int a = 0; a < nn; ++a) {
        int nid = elem_conn[t0 + a];
        coords[0][a] = node_coords[3 * nid + 0];
        coords[1][a] = node_coords[3 * nid + 1];
        coords[2][a] = node_coords[3 * nid + 2];
    }
    integrate_stiffness_2d_plane(et, coords, E, nu, Ke, gaussOrder);
}

__global__ void computeElementStiffness(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                        const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                        int dofPerElem) {
    int e = blockIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    int nnode = t1 - t0;
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float E = mat_props[e * 16 + 0];
    float nu = mat_props[e * 16 + 1];
    float* Ke = elem_K + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem) *
                            static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem * dofPerElem; ++i) {
        Ke[i] = 0.f;
    }
    int nn = element_max_nodes(et);
    if (nnode < nn) {
        return;
    }
    float coords[3][kJacobianMaxNodes] = {};
    for (int a = 0; a < nn; ++a) {
        int nid = elem_conn[t0 + a];
        coords[0][a] = node_coords[3 * nid + 0];
        coords[1][a] = node_coords[3 * nid + 1];
        coords[2][a] = node_coords[3 * nid + 2];
    }
    int go = getDefaultOrder(et);
    if (is_solid_3d(et)) {
        integrate_stiffness_3d(et, coords, E, nu, Ke, go);
    } else if (is_plane_2d(et)) {
        integrate_stiffness_2d_plane(et, coords, E, nu, Ke, go);
    }
}

__global__ void assembleElementMatrices(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                        const int* elem_types, const float* mat_props, float* elem_K, int nElements,
                                        int dofPerElem) {
    int e = blockIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    int nnode = t1 - t0;
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float E = mat_props[e * 16 + 0];
    float nu = mat_props[e * 16 + 1];
    float* Ke = elem_K + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem) *
                            static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem * dofPerElem; ++i) {
        Ke[i] = 0.f;
    }
    int nn = element_max_nodes(et);
    if (nnode < nn) {
        return;
    }
    float coords[3][kJacobianMaxNodes] = {};
    for (int a = 0; a < nn; ++a) {
        int nid = elem_conn[t0 + a];
        coords[0][a] = node_coords[3 * nid + 0];
        coords[1][a] = node_coords[3 * nid + 1];
        coords[2][a] = node_coords[3 * nid + 2];
    }
    int go = getDefaultOrder(et);
    if (is_solid_3d(et)) {
        integrate_stiffness_3d(et, coords, E, nu, Ke, go);
    } else if (is_plane_2d(et)) {
        integrate_stiffness_2d_plane(et, coords, E, nu, Ke, go);
    }
}

} // namespace webaster::gpu
