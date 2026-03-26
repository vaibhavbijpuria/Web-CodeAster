/**
 * Strain–displacement (B) operators in Voigt form:
 *   3D: [exx, eyy, ezz, gxy, gyz, gxz] = B * u
 *   2D plane: [exx, eyy, gxy]
 *   Axisymmetric: [err, ezz, eyy, grz] with hoop strain v/r.
 */

#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

constexpr int kStrainBMaxNodes = 32;
constexpr int kStrainBMaxDof = 96;

constexpr int kShellMaxNodes = 4;
constexpr int kShellDofPerNode = 5;

__device__ void computeBMatrix3D(const float dNdx[][3], int nNodes, float B[6][kStrainBMaxDof]);

__device__ void computeBMatrixPlaneStress(const float dNdx[][3], int nNodes, float B[3][64]);

__device__ void computeBMatrixPlaneStrain(const float dNdx[][3], int nNodes, float B[3][64]);

__device__ void computeBMatrixAxisymmetric(const float dNdx[][3], const float N[], float r, int nNodes,
                                           float B[4][64]);

/** Euler–Bernoulli beam (2 DOF per node: w, theta): B is 1 x 2*nNodes bending curvature. */
__device__ void computeBMatrixBeam(const float dNdx[][3], const float N[], int nNodes, float B[1][32]);

/**
 * MITC4 shell: 4-node facet in local coordinates; stores membrane (3), bending (3), and
 * transverse shear (2) strain components assembled into Bshear using tying points.
 * dofPerNode = 5 (u,v,w,beta_x,beta_y) in local shell coordinates.
 */
__device__ void computeBMatrixShell(const float dNdx[][3], const float N[], int nNodes, float B[8][20], float xi,
                                    float eta);

__device__ inline void computeBMatrix2DPlaneStress(const float dNdx[][3], int nNodes, float B[3][64]) {
    computeBMatrixPlaneStress(dNdx, nNodes, B);
}

} // namespace webaster::gpu
