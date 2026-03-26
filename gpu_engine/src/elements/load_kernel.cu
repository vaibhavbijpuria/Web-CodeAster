#include "load_kernel.h"

#include "../materials/elastic.h"
#include "gauss_quadrature.h"
#include "jacobian.h"
#include "shape_functions.h"
#include "strain_displacement.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace webaster::gpu {

namespace {

__device__ void body_force_volume(ElementType et, float coords[3][kJacobianMaxNodes], const float bvec[3], float* Fe,
                                  int nn, int gaussOrder) {
    GaussRule rule{};
    fillGaussRuleOnDevice(et, gaussOrder, rule);
    float N[kMaxShapeNodes];
    float dNdxi[kMaxShapeNodes][3];
    int nloc = 0;
    for (int gp = 0; gp < rule.nPoints; ++gp) {
        eval_shape_and_grad(et, rule.xi[gp], rule.eta[gp], rule.zeta[gp], N, dNdxi, nloc);
        float J[3][3];
        computeJacobian3D(coords, dNdxi, nloc, J);
        float Jinv[3][3];
        float detJ = invertJacobian3D(J, Jinv);
        float dV = fabsf(detJ) * rule.w[gp];
        for (int a = 0; a < nloc; ++a) {
            float s = N[a] * dV;
            Fe[3 * a + 0] += s * bvec[0];
            Fe[3 * a + 1] += s * bvec[1];
            Fe[3 * a + 2] += s * bvec[2];
        }
    }
}

__device__ bool is_surface_2d(ElementType et) {
    switch (et) {
    case ElementType::TRIA3:
    case ElementType::TRIA6:
    case ElementType::QUAD4:
    case ElementType::QUAD8:
        return true;
    default:
        return false;
    }
}

__device__ void surface_pressure_load(ElementType et, float coords[3][kJacobianMaxNodes], float pressure, float* Fe,
                                     int nn, int gaussOrder) {
    GaussRule rule{};
    fillGaussRuleOnDevice(et, gaussOrder, rule);
    float N[kMaxShapeNodes];
    float dNdxi[kMaxShapeNodes][3];
    int nloc = 0;
    for (int gp = 0; gp < rule.nPoints; ++gp) {
        eval_shape_and_grad(et, rule.xi[gp], rule.eta[gp], rule.zeta[gp], N, dNdxi, nloc);
        float J[3][2];
        float normal[3];
        computeJacobian2D(coords, dNdxi, nloc, J, normal);
        float J2[2][2] = {{J[0][0], J[0][1]}, {J[1][0], J[1][1]}};
        float det2 = J2[0][0] * J2[1][1] - J2[0][1] * J2[1][0];
        float dA = fabsf(det2) * rule.w[gp];
        float fx = pressure * normal[0];
        float fy = pressure * normal[1];
        float fz = pressure * normal[2];
        for (int a = 0; a < nloc; ++a) {
            float s = N[a] * dA;
            Fe[3 * a + 0] += s * fx;
            Fe[3 * a + 1] += s * fy;
            Fe[3 * a + 2] += s * fz;
        }
    }
}

__device__ void thermal_strain_load(ElementType et, float coords[3][kJacobianMaxNodes], float E, float nu, float alpha,
                                   float dT, float* Fe, int nn, int gaussOrder) {
    float Df[36];
    computeIsotropicElasticity3D(E, nu, Df);
    float D6[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            D6[i][j] = Df[i * 6 + j];
        }
    }
    float eps_th[6];
    computeThermalStrainVector(alpha, dT, 3, eps_th);
    float sig_th[6];
    for (int i = 0; i < 6; ++i) {
        sig_th[i] = 0.f;
        for (int j = 0; j < 6; ++j) {
            sig_th[i] += D6[i][j] * eps_th[j];
        }
    }
    GaussRule rule{};
    fillGaussRuleOnDevice(et, gaussOrder, rule);
    float N[kMaxShapeNodes];
    float dNdxi[kMaxShapeNodes][3];
    int nloc = 0;
    for (int gp = 0; gp < rule.nPoints; ++gp) {
        eval_shape_and_grad(et, rule.xi[gp], rule.eta[gp], rule.zeta[gp], N, dNdxi, nloc);
        float J[3][3];
        computeJacobian3D(coords, dNdxi, nloc, J);
        float Jinv[3][3];
        float detJ = invertJacobian3D(J, Jinv);
        float dNdx[kMaxShapeNodes][3];
        mapGradients(Jinv, dNdxi, dNdx, nloc, 3);
        float B[6][kStrainBMaxDof];
        computeBMatrix3D(dNdx, nloc, B);
        float dV = fabsf(detJ) * rule.w[gp];
        int dof = 3 * nloc;
        for (int i = 0; i < dof; ++i) {
            float s = 0.f;
            for (int j = 0; j < 6; ++j) {
                s += B[j][i] * sig_th[j];
            }
            Fe[i] += s * dV;
        }
    }
}

} // namespace

__global__ void computeBodyForce(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                 const int* elem_types, const float* body_vec, float* elem_F, int nElements,
                                 int dofPerElem, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float bvec[3] = {body_vec[3 * e + 0], body_vec[3 * e + 1], body_vec[3 * e + 2]};
    float* Fe = elem_F + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem; ++i) {
        Fe[i] = 0.f;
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
    body_force_volume(et, coords, bvec, Fe, nn, gaussOrder);
}

__global__ void computeSurfacePressure(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                       const int* elem_types, const float* pressure, float* elem_F, int nElements,
                                       int dofPerElem, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    ElementType et = static_cast<ElementType>(elem_types[e]);
    if (!is_surface_2d(et)) {
        return;
    }
    float p = pressure[e];
    float* Fe = elem_F + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem; ++i) {
        Fe[i] = 0.f;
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
    surface_pressure_load(et, coords, p, Fe, nn, gaussOrder);
}

__global__ void computeThermalLoad(const float* node_coords, const int* elem_offsets, const int* elem_conn,
                                   const int* elem_types, const float* mat_props, float* elem_F, int nElements,
                                   int dofPerElem, int gaussOrder) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int t0 = elem_offsets[e];
    int t1 = elem_offsets[e + 1];
    ElementType et = static_cast<ElementType>(elem_types[e]);
    float E = mat_props[e * 16 + 0];
    float nu = mat_props[e * 16 + 1];
    float alpha = mat_props[e * 16 + 2];
    float dT = mat_props[e * 16 + 3];
    float* Fe = elem_F + static_cast<std::size_t>(e) * static_cast<std::size_t>(dofPerElem);
    for (int i = 0; i < dofPerElem; ++i) {
        Fe[i] = 0.f;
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
    thermal_strain_load(et, coords, E, nu, alpha, dT, Fe, nn, gaussOrder);
}

__global__ void computeNodalForce(const float* point_coords, const float* point_forces, const int* dof_indices,
                                  float* global_F, int nPoints) {
    (void)point_coords;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nPoints) {
        return;
    }
    int base = dof_indices[i];
    global_F[base + 0] += point_forces[3 * i + 0];
    global_F[base + 1] += point_forces[3 * i + 1];
    global_F[base + 2] += point_forces[3 * i + 2];
}

} // namespace webaster::gpu
