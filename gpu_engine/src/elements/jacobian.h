/**
 * Jacobian matrices and natural-to-physical gradient mappings for isoparametric elements.
 *
 * For 3D solids, J[i][j] = d x_i / d xi_j with (xi_1,xi_2,xi_3) = (xi, eta, zeta).
 * For 2D plane elements embedded in 3D, the first two Jacobian rows span the tangent
 * plane; the third row stores the unit normal components for surface integrals.
 *
 * INDEXING AND STORAGE
 * --------------------
 * Physical coordinates x = (x,y,z) are indexed by i = 0,1,2. Natural coordinates are
 * (xi, eta, zeta) indexed by j = 0,1,2 in the code as dNdxi[][0..2].
 *
 * The Jacobian is stored row-major as J[i][j] = d x_i / d xi_j. The inverse Jinv satisfies
 * Jinv[k][j] = d xi_k / d x_j (same matrix layout as a plain 3x3 inverse of J).
 *
 * Shape function derivatives transform as
 *   dN_a / d x_j = sum_k (d xi_k / d x_j) * (dN_a / d xi_k)
 *               = sum_k Jinv[k][j] * dN_a / d xi_k
 * which is what mapGradients() implements for ndim = 1..3.
 *
 * DETERMINANTS
 * ------------
 * invertJacobian3D returns det(J). The volume element is dV = |det J| d xi d eta d zeta on
 * the reference brick; for tetrahedra the reference volume measure is combined with the
 * quadrature weight in gauss_quadrature.h.
 *
 * For 2D planar facets in 3D space, invertJacobian2D_plane acts on the 2x2 in-plane block
 * extracted from the first two physical directions when the element lies in the x-y plane.
 * For general surfaces, use the metric from the 3x2 Jacobian: area element
 * dA = || t_xi x t_eta || d xi d eta, which equals |det J_2D| when the surface is
 * parameterized without shear in the chosen coordinates.
 *
 * LEGACY ALIASES
 * --------------
 * formJacobian3D, invertJacobian3x3, and mapGradients3D are thin wrappers kept so older
 * kernel code continues to compile without changes.
 */

#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

constexpr int kJacobianMaxNodes = 32;

/** 3 x 3 Jacobian J[i][j] = d x_i / d xi_j */
__device__ void computeJacobian3D(const float nodeCoords[3][kJacobianMaxNodes], const float dNdxi[][3], int nNodes,
                                  float J[3][3]);

/**
 * 3 x 2 surface Jacobian for 2D parent (xi,eta): columns are d x / d xi and d x / d eta.
 * Unit outward normal (length 1) is returned in normal[3] = normalize(t_xi x t_eta).
 */
__device__ void computeJacobian2D(const float nodeCoords[3][kJacobianMaxNodes], const float dNdxi[][3], int nNodes,
                                 float J[3][2], float normal[3]);

__device__ float invertJacobian3D(const float J[3][3], float Jinv[3][3]);

/** 2 x 2 inverse for plane problems (in-plane block only). */
__device__ float invertJacobian2D_plane(const float J2[2][2], float Jinv2[2][2]);

/**
 * Map natural derivatives to physical: dN/dx_k = sum_j Jinv[k][j] * dN/dxi_j
 * (using J = dx/dxi so Jinv = dxi/dx).
 */
__device__ void mapGradients(const float Jinv[3][3], const float dNdxi[][3], float dNdx[][3], int nNodes, int ndim);

/** Legacy names used in earlier kernels — thin wrappers. */
__device__ inline void formJacobian3D(const float coords[3][32], const float dNdxi[][3], int nNodes, float J[3][3]) {
    computeJacobian3D(coords, dNdxi, nNodes, J);
}

__device__ inline float invertJacobian3x3(const float J[3][3], float invJ[3][3]) {
    return invertJacobian3D(J, invJ);
}

__device__ inline void mapGradients3D(const float dNdxi[][3], int nNodes, const float invJ[3][3], float dNdx[][3]) {
    mapGradients(invJ, dNdxi, dNdx, nNodes, 3);
}

} // namespace webaster::gpu
