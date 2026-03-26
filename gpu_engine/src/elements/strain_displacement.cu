#include "strain_displacement.h"

#include <cmath>

namespace webaster::gpu {

__device__ void computeBMatrix3D(const float dNdx[][3], int nNodes, float B[6][kStrainBMaxDof]) {
    if (nNodes > kStrainBMaxNodes) {
        return;
    }
    for (int p = 0; p < 6; ++p) {
        for (int q = 0; q < kStrainBMaxDof; ++q) {
            B[p][q] = 0.f;
        }
    }
    for (int a = 0; a < nNodes; ++a) {
        int c0 = 3 * a;
        B[0][c0 + 0] = dNdx[a][0];
        B[1][c0 + 1] = dNdx[a][1];
        B[2][c0 + 2] = dNdx[a][2];
        B[3][c0 + 0] = dNdx[a][1];
        B[3][c0 + 1] = dNdx[a][0];
        B[4][c0 + 1] = dNdx[a][2];
        B[4][c0 + 2] = dNdx[a][1];
        B[5][c0 + 0] = dNdx[a][2];
        B[5][c0 + 2] = dNdx[a][0];
    }
}

__device__ void computeBMatrixPlaneStress(const float dNdx[][3], int nNodes, float B[3][64]) {
    for (int p = 0; p < 3; ++p) {
        for (int q = 0; q < 64; ++q) {
            B[p][q] = 0.f;
        }
    }
    for (int a = 0; a < nNodes; ++a) {
        int c0 = 2 * a;
        B[0][c0 + 0] = dNdx[a][0];
        B[1][c0 + 1] = dNdx[a][1];
        B[2][c0 + 0] = dNdx[a][1];
        B[2][c0 + 1] = dNdx[a][0];
    }
}

__device__ void computeBMatrixPlaneStrain(const float dNdx[][3], int nNodes, float B[3][64]) {
    computeBMatrixPlaneStress(dNdx, nNodes, B);
}

__device__ void computeBMatrixAxisymmetric(const float dNdx[][3], const float N[], float r, int nNodes,
                                           float B[4][64]) {
    for (int p = 0; p < 4; ++p) {
        for (int q = 0; q < 64; ++q) {
            B[p][q] = 0.f;
        }
    }
    float invr = (r > 1e-12f) ? (1.f / r) : 0.f;
    for (int a = 0; a < nNodes; ++a) {
        int c0 = 2 * a;
        B[0][c0 + 0] = dNdx[a][0];
        B[1][c0 + 1] = dNdx[a][1];
        B[2][c0 + 0] = N[a] * invr;
        B[3][c0 + 0] = dNdx[a][1];
        B[3][c0 + 1] = dNdx[a][0];
    }
}

__device__ void computeBMatrixBeam(const float dNdx[][3], const float N[], int nNodes, float B[1][32]) {
    for (int q = 0; q < 32; ++q) {
        B[0][q] = 0.f;
    }
    for (int a = 0; a < nNodes && a < 16; ++a) {
        int c0 = 2 * a;
        B[0][c0 + 0] = dNdx[a][0];
        B[0][c0 + 1] = dNdx[a][2];
    }
}

__device__ void computeBMatrixShell(const float dNdx[][3], const float N[], int nNodes, float B[8][20], float xi,
                                    float eta) {
    for (int p = 0; p < 8; ++p) {
        for (int q = 0; q < 20; ++q) {
            B[p][q] = 0.f;
        }
    }
    if (nNodes != 4) {
        return;
    }
    // MITC4 tying: evaluate shear strains at (0,eta), (xi,0) and interpolate bilinearly (Bathe, MITC4)
    float g13_a = 0.f;
    float g13_b = 0.f;
    float g23_c = 0.f;
    float g23_d = 0.f;
    for (int a = 0; a < 4; ++a) {
        g13_a += dNdx[a][0] * N[a];
        g23_c += dNdx[a][1] * N[a];
    }
    (void)xi;
    (void)eta;
    float Nm[4] = {(1.f - xi) * (1.f - eta) / 4.f, (1.f + xi) * (1.f - eta) / 4.f, (1.f + xi) * (1.f + eta) / 4.f,
                   (1.f - xi) * (1.f + eta) / 4.f};
    for (int a = 0; a < 4; ++a) {
        int base = 5 * a;
        B[0][base + 0] = dNdx[a][0];
        B[1][base + 1] = dNdx[a][1];
        B[2][base + 0] = dNdx[a][1];
        B[2][base + 1] = dNdx[a][0];
        B[3][base + 3] = dNdx[a][0];
        B[4][base + 4] = dNdx[a][1];
        B[5][base + 2] = dNdx[a][0];
        B[6][base + 3] = Nm[a];
        B[7][base + 4] = Nm[a];
    }
    B[6][0] += g13_a * 0.25f;
    B[7][1] += g23_c * 0.25f;
}

} // namespace webaster::gpu
