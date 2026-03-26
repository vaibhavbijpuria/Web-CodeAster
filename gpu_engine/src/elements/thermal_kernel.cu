#include "thermal_kernel.h"

#include "gauss_quadrature.h"
#include "jacobian.h"
#include "shape_functions.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace webaster::gpu {

namespace {

__device__ void thermal_conductivity_element(ElementType et, float coords[3][kJacobianMaxNodes], float k_iso,
                                             const float Kortho[9], bool ortho, float* Ke, int nNodes, int gaussOrder) {
    GaussRule rule{};
    fillGaussRuleOnDevice(et, gaussOrder, rule);
    float N[kMaxShapeNodes];
    float dNdxi[kMaxShapeNodes][3];
    int nn = 0;
    int dof = nNodes;
    for (int gp = 0; gp < rule.nPoints; ++gp) {
        eval_shape_and_grad(et, rule.xi[gp], rule.eta[gp], rule.zeta[gp], N, dNdxi, nn);
        float J[3][3];
        computeJacobian3D(coords, dNdxi, nn, J);
        float Jinv[3][3];
        float detJ = invertJacobian3D(J, Jinv);
        float dNdx[kMaxShapeNodes][3];
        mapGradients(Jinv, dNdxi, dNdx, nn, 3);
        float dV = fabsf(detJ) * rule.w[gp];
        for (int a = 0; a < nn; ++a) {
            for (int b = 0; b < nn; ++b) {
                float kab = 0.f;
                if (!ortho) {
                    for (int i = 0; i < 3; ++i) {
                        kab += dNdx[a][i] * dNdx[b][i];
                    }
                    kab *= k_iso;
                } else {
                    for (int i = 0; i < 3; ++i) {
                        float Ki = Kortho[i * 3 + i];
                        kab += Ki * dNdx[a][i] * dNdx[b][i];
                    }
                }
                Ke[a * dof + b] += kab * dV;
            }
        }
    }
}

__device__ void heat_capacity_element(ElementType et, float coords[3][kJacobianMaxNodes], float rho, float Cp,
                                      float* Ce, int nNodes, int gaussOrder) {
    GaussRule rule{};
    fillGaussRuleOnDevice(et, gaussOrder, rule);
    float N[kMaxShapeNodes];
    float dNdxi[kMaxShapeNodes][3];
    int nn = 0;
    int dof = nNodes;
    for (int gp = 0; gp < rule.nPoints; ++gp) {
        eval_shape_and_grad(et, rule.xi[gp], rule.eta[gp], rule.zeta[gp], N, dNdxi, nn);
        float J[3][3];
        computeJacobian3D(coords, dNdxi, nn, J);
        float Jinv[3][3];
        float detJ = invertJacobian3D(J, Jinv);
        float dV = fabsf(detJ) * rule.w[gp];
        float c = rho * Cp;
        for (int a = 0; a < nn; ++a) {
            for (int b = 0; b < nn; ++b) {
                Ce[a * dof + b] += c * N[a] * N[b] * dV;
            }
        }
    }
}

} // namespace

__global__ void computeThermalConductivity(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                         const int* elem_types, const float* mat_thermal, float* elem_K, int nElements,
                                         int dofPerElem, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float k = mat_thermal[e * 16 + 0];
    float kx = mat_thermal[e * 16 + 1];
    float ky = mat_thermal[e * 16 + 2];
    float kz = mat_thermal[e * 16 + 3];
    int mode = static_cast<int>(mat_thermal[e * 16 + 4]);
    float Kortho[9] = {kx, 0, 0, 0, ky, 0, 0, 0, kz};
    bool ortho = (mode != 0);
    float k_use = k;
    float* Ke = elem_K + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem) *
                            static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem * dofPerElem; ++i) {
        Ke[i] = 0.f;
    }
    int nn = element_max_nodes(et);
    if (t1 - t0 < nn) {
        return;
    }
    float coords[3][kJacobianMaxNodes] = {};
    for (int a = 0; a < nn; ++a) {
        int nid = elem_conn[t0 + a];
        coords[0][a] = node_coords[3 * nid + 0];
        coords[1][a] = node_coords[3 * nid + 1];
        coords[2][a] = node_coords[3 * nid + 2];
    }
    thermal_conductivity_element(et, coords, k_use, Kortho, ortho, Ke, nn, gaussOrder);
}

__global__ void computeHeatCapacity(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                    const int* elem_types, const float* mat_thermal, float* elem_C, int nElements,
                                    int dofPerElem, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float rho = mat_thermal[e * 16 + 5];
    float Cp = mat_thermal[e * 16 + 6];
    float* Ce = elem_C + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem) *
                            static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem * dofPerElem; ++i) {
        Ce[i] = 0.f;
    }
    int nn = element_max_nodes(et);
    if (t1 - t0 < nn) {
        return;
    }
    float coords[3][kJacobianMaxNodes] = {};
    for (int a = 0; a < nn; ++a) {
        int nid = elem_conn[t0 + a];
        coords[0][a] = node_coords[3 * nid + 0];
        coords[1][a] = node_coords[3 * nid + 1];
        coords[2][a] = node_coords[3 * nid + 2];
    }
    heat_capacity_element(et, coords, rho, Cp, Ce, nn, gaussOrder);
}

} // namespace webaster::gpu
