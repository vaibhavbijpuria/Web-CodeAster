#include "mass_kernel.h"

#include "gauss_quadrature.h"
#include "jacobian.h"
#include "shape_functions.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace webaster::gpu {

__device__ int getElementMassSize(ElementType et) {
    int n = element_max_nodes(et);
    int dof = n * 3;
    return dof * dof;
}

namespace {

__device__ void integrate_consistent_mass(ElementType et, float coords[3][kJacobianMaxNodes], float rho, float* Me,
                                         int gaussOrder) {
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
        float dV = fabsf(detJ) * rule.w[gp];
        for (int a = 0; a < nn; ++a) {
            for (int b = 0; b < nn; ++b) {
                float mab = rho * N[a] * N[b] * dV;
                int ba = 3 * a;
                int bb = 3 * b;
                int dof = 3 * nn;
                Me[ba * dof + bb + 0] += mab;
                Me[(ba + 1) * dof + bb + 1] += mab;
                Me[(ba + 2) * dof + bb + 2] += mab;
            }
        }
    }
}

__device__ void row_sum_lump(ElementType et, float* Me, int dof) {
    (void)et;
    float tmp[96];
    if (dof > 96) {
        return;
    }
    for (int i = 0; i < dof; ++i) {
        float s = 0.f;
        for (int j = 0; j < dof; ++j) {
            s += Me[i * dof + j];
        }
        tmp[i] = s;
    }
    for (int i = 0; i < dof; ++i) {
        for (int j = 0; j < dof; ++j) {
            Me[i * dof + j] = (i == j) ? tmp[i] : 0.f;
        }
    }
}

} // namespace

__global__ void computeConsistentMass(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                      const int* elem_types, const float* density, float* elem_M, int nElements,
                                      int massSize, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float rho = density[e];
    float* Me = elem_M + static_cast<std::size_t>(e) * static_cast<std::size_t>(massSize);
    for (int i = 0; i < massSize; ++i) {
        Me[i] = 0.f;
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
    integrate_consistent_mass(et, coords, rho, Me, gaussOrder);
}

__global__ void computeLumpedMass(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                  const int* elem_types, const float* density, float* elem_M, int nElements,
                                  int massSize, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float rho = density[e];
    float* Me = elem_M + static_cast<std::size_t>(e) * static_cast<std::size_t>(massSize);
    for (int i = 0; i < massSize; ++i) {
        Me[i] = 0.f;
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
    integrate_consistent_mass(et, coords, rho, Me, gaussOrder);
    int dof = nn * 3;
    row_sum_lump(et, Me, dof);
}

} // namespace webaster::gpu
