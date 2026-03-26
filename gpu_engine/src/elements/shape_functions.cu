#include "shape_functions.h"

#include <cmath>

namespace webaster::gpu {

namespace {

__device__ inline void zero_N_dN(int n, float* N, float (*dNdxi)[3]) {
    for (int i = 0; i < n; ++i) {
        N[i] = 0.f;
        dNdxi[i][0] = dNdxi[i][1] = dNdxi[i][2] = 0.f;
    }
}

} // namespace

__device__ void shape_SEG2(float xi, float* N, float dN[][1]) {
    N[0] = 0.5f * (1.f - xi);
    N[1] = 0.5f * (1.f + xi);
    dN[0][0] = -0.5f;
    dN[1][0] = 0.5f;
}

__device__ void shape_SEG3(float xi, float* N, float dN[][1]) {
    N[0] = 0.5f * xi * (xi - 1.f);
    N[1] = 1.f - xi * xi;
    N[2] = 0.5f * xi * (xi + 1.f);
    dN[0][0] = xi - 0.5f;
    dN[1][0] = -2.f * xi;
    dN[2][0] = xi + 0.5f;
}

__device__ void shape_TRIA3(float xi, float eta, float* N, float dN[][2]) {
    N[0] = 1.f - xi - eta;
    N[1] = xi;
    N[2] = eta;
    dN[0][0] = -1.f;
    dN[0][1] = -1.f;
    dN[1][0] = 1.f;
    dN[1][1] = 0.f;
    dN[2][0] = 0.f;
    dN[2][1] = 1.f;
}

__device__ void shape_TRIA6(float xi, float eta, float* N, float dN[][2]) {
    float L1 = 1.f - xi - eta;
    float L2 = xi;
    float L3 = eta;
    N[0] = L1 * (2.f * L1 - 1.f);
    N[1] = L2 * (2.f * L2 - 1.f);
    N[2] = L3 * (2.f * L3 - 1.f);
    N[3] = 4.f * L1 * L2;
    N[4] = 4.f * L2 * L3;
    N[5] = 4.f * L3 * L1;
    float dL1[2] = {-1.f, -1.f};
    float dL2[2] = {1.f, 0.f};
    float dL3[2] = {0.f, 1.f};
    for (int a = 0; a < 3; ++a) {
        const float* dL = (a == 0) ? dL1 : (a == 1) ? dL2 : dL3;
        float L = (a == 0) ? L1 : (a == 1) ? L2 : L3;
        dN[a][0] = dL[0] * (4.f * L - 1.f);
        dN[a][1] = dL[1] * (4.f * L - 1.f);
    }
    for (int k = 0; k < 2; ++k) {
        dN[3][k] = 4.f * (dL1[k] * L2 + L1 * dL2[k]);
        dN[4][k] = 4.f * (dL2[k] * L3 + L2 * dL3[k]);
        dN[5][k] = 4.f * (dL3[k] * L1 + L3 * dL1[k]);
    }
}

__device__ void shape_QUAD4(float xi, float eta, float* N, float dN[][2]) {
    float sx = 0.5f * (1.f - xi);
    float tx = 0.5f * (1.f + xi);
    float sy = 0.5f * (1.f - eta);
    float ty = 0.5f * (1.f + eta);
    N[0] = sx * sy;
    N[1] = tx * sy;
    N[2] = tx * ty;
    N[3] = sx * ty;
    float dsx = -0.5f;
    float dtx = 0.5f;
    float dsy = -0.5f;
    float dty = 0.5f;
    dN[0][0] = dsx * sy;
    dN[0][1] = sx * dsy;
    dN[1][0] = dtx * sy;
    dN[1][1] = tx * dsy;
    dN[2][0] = dtx * ty;
    dN[2][1] = tx * dty;
    dN[3][0] = dsx * ty;
    dN[3][1] = sx * dty;
}

/**
 * QUAD8 serendipity element: VTK vtkQuadraticQuad in parametric coordinates (r,s) in [0,1]^2.
 * Mapped from engine convention (xi, eta) in [-1,1]^2 via r = (xi+1)/2, s = (eta+1)/2.
 */
__device__ void shape_QUAD8(float xi, float eta, float* N, float dN[][2]) {
    float r = 0.5f * (xi + 1.f);
    float s = 0.5f * (eta + 1.f);
    float w4 = 4.f * r * (1.f - r) * (1.f - s);
    float w5 = 4.f * r * (1.f - s) * s;
    float w6 = 4.f * r * (1.f - r) * s;
    float w7 = 4.f * (1.f - r) * (1.f - s) * s;
    N[4] = w4;
    N[5] = w5;
    N[6] = w6;
    N[7] = w7;
    N[0] = (1.f - r) * (1.f - s) - 0.5f * (w4 + w7);
    N[1] = r * (1.f - s) - 0.5f * (w4 + w5);
    N[2] = r * s - 0.5f * (w5 + w6);
    N[3] = (1.f - r) * s - 0.5f * (w6 + w7);

    float d4_dr = 4.f * (1.f - s) * (1.f - 2.f * r);
    float d5_dr = 4.f * (1.f - s) * s;
    float d6_dr = 4.f * s * (1.f - 2.f * r);
    float d7_dr = -4.f * (1.f - s) * s;
    float d0_dr = -(1.f - s) - 0.5f * (d4_dr + d7_dr);
    float d1_dr = (1.f - s) - 0.5f * (d4_dr + d5_dr);
    float d2_dr = s - 0.5f * (d5_dr + d6_dr);
    float d3_dr = -s - 0.5f * (d6_dr + d7_dr);

    float d4_ds = -4.f * r * (1.f - r);
    float d5_ds = 4.f * r * (1.f - 2.f * s);
    float d6_ds = 4.f * r * (1.f - r);
    float d7_ds = 4.f * (1.f - r) * (1.f - 2.f * s);
    float d0_ds = -(1.f - r) - 0.5f * (d4_ds + d7_ds);
    float d1_ds = -r - 0.5f * (d4_ds + d5_ds);
    float d2_ds = r - 0.5f * (d5_ds + d6_ds);
    float d3_ds = (1.f - r) - 0.5f * (d6_ds + d7_ds);

    float inv = 0.5f; // dr/dxi = ds/deta = 1/2
    dN[0][0] = d0_dr * inv;
    dN[1][0] = d1_dr * inv;
    dN[2][0] = d2_dr * inv;
    dN[3][0] = d3_dr * inv;
    dN[4][0] = d4_dr * inv;
    dN[5][0] = d5_dr * inv;
    dN[6][0] = d6_dr * inv;
    dN[7][0] = d7_dr * inv;

    dN[0][1] = d0_ds * inv;
    dN[1][1] = d1_ds * inv;
    dN[2][1] = d2_ds * inv;
    dN[3][1] = d3_ds * inv;
    dN[4][1] = d4_ds * inv;
    dN[5][1] = d5_ds * inv;
    dN[6][1] = d6_ds * inv;
    dN[7][1] = d7_ds * inv;
}

__device__ void shape_QUAD9(float xi, float eta, float* N, float dN[][2]) {
    float Lx[3] = {0.5f * xi * (xi - 1.f), 1.f - xi * xi, 0.5f * xi * (xi + 1.f)};
    float Ly[3] = {0.5f * eta * (eta - 1.f), 1.f - eta * eta, 0.5f * eta * (eta + 1.f)};
    float dLx[3] = {xi - 0.5f, -2.f * xi, xi + 0.5f};
    float dLy[3] = {eta - 0.5f, -2.f * eta, eta + 0.5f};
    int k = 0;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            N[k] = Lx[i] * Ly[j];
            dN[k][0] = dLx[i] * Ly[j];
            dN[k][1] = Lx[i] * dLy[j];
            ++k;
        }
    }
}

__device__ void shape_TETRA4(float xi, float eta, float zeta, float* N, float dN[][3]) {
    N[0] = 1.f - xi - eta - zeta;
    N[1] = xi;
    N[2] = eta;
    N[3] = zeta;
    dN[0][0] = -1.f;
    dN[0][1] = -1.f;
    dN[0][2] = -1.f;
    dN[1][0] = 1.f;
    dN[1][1] = 0.f;
    dN[1][2] = 0.f;
    dN[2][0] = 0.f;
    dN[2][1] = 1.f;
    dN[2][2] = 0.f;
    dN[3][0] = 0.f;
    dN[3][1] = 0.f;
    dN[3][2] = 1.f;
}

__device__ void shape_TETRA10(float xi, float eta, float zeta, float* N, float dN[][3]) {
    float L1 = 1.f - xi - eta - zeta;
    float L2 = xi;
    float L3 = eta;
    float L4 = zeta;
    N[0] = L1 * (2.f * L1 - 1.f);
    N[1] = L2 * (2.f * L2 - 1.f);
    N[2] = L3 * (2.f * L3 - 1.f);
    N[3] = L4 * (2.f * L4 - 1.f);
    N[4] = 4.f * L1 * L2;
    N[5] = 4.f * L2 * L3;
    N[6] = 4.f * L3 * L1;
    N[7] = 4.f * L1 * L4;
    N[8] = 4.f * L2 * L4;
    N[9] = 4.f * L3 * L4;
    float dL1[3] = {-1.f, -1.f, -1.f};
    float dL2[3] = {1.f, 0.f, 0.f};
    float dL3[3] = {0.f, 1.f, 0.f};
    float dL4[3] = {0.f, 0.f, 1.f};
    for (int a = 0; a < 4; ++a) {
        const float* dL = (a == 0) ? dL1 : (a == 1) ? dL2 : (a == 2) ? dL3 : dL4;
        float L = (a == 0) ? L1 : (a == 1) ? L2 : (a == 2) ? L3 : L4;
        for (int k = 0; k < 3; ++k) {
            dN[a][k] = dL[k] * (4.f * L - 1.f);
        }
    }
    auto edge = [&](float Li, float Lj, const float dLi[3], const float dLj[3], int out) {
        for (int k = 0; k < 3; ++k) {
            dN[out][k] = 4.f * (dLi[k] * Lj + Li * dLj[k]);
        }
    };
    edge(L1, L2, dL1, dL2, 4);
    edge(L2, L3, dL2, dL3, 5);
    edge(L3, L1, dL3, dL1, 6);
    edge(L1, L4, dL1, dL4, 7);
    edge(L2, L4, dL2, dL4, 8);
    edge(L3, L4, dL3, dL4, 9);
}

__device__ void shape_HEXA8(float xi, float eta, float zeta, float* N, float dN[][3]) {
    float sx = 0.5f * (1.f - xi);
    float tx = 0.5f * (1.f + xi);
    float sy = 0.5f * (1.f - eta);
    float ty = 0.5f * (1.f + eta);
    float sz = 0.5f * (1.f - zeta);
    float tz = 0.5f * (1.f + zeta);
    N[0] = sx * sy * sz;
    N[1] = tx * sy * sz;
    N[2] = tx * ty * sz;
    N[3] = sx * ty * sz;
    N[4] = sx * sy * tz;
    N[5] = tx * sy * tz;
    N[6] = tx * ty * tz;
    N[7] = sx * ty * tz;
    float dsx = -0.5f;
    float dtx = 0.5f;
    float dsy = -0.5f;
    float dty = 0.5f;
    float dsz = -0.5f;
    float dtz = 0.5f;
    dN[0][0] = dsx * sy * sz;
    dN[0][1] = sx * dsy * sz;
    dN[0][2] = sx * sy * dsz;
    dN[1][0] = dtx * sy * sz;
    dN[1][1] = tx * dsy * sz;
    dN[1][2] = tx * sy * dsz;
    dN[2][0] = dtx * ty * sz;
    dN[2][1] = tx * dty * sz;
    dN[2][2] = tx * ty * dsz;
    dN[3][0] = dsx * ty * sz;
    dN[3][1] = sx * dty * sz;
    dN[3][2] = sx * ty * dsz;
    dN[4][0] = dsx * sy * tz;
    dN[4][1] = sx * dsy * tz;
    dN[4][2] = sx * sy * dtz;
    dN[5][0] = dtx * sy * tz;
    dN[5][1] = tx * dsy * tz;
    dN[5][2] = tx * sy * dtz;
    dN[6][0] = dtx * ty * tz;
    dN[6][1] = tx * dty * tz;
    dN[6][2] = tx * ty * dtz;
    dN[7][0] = dsx * ty * tz;
    dN[7][1] = sx * dty * tz;
    dN[7][2] = sx * ty * dtz;
}

__device__ void shape_HEXA20(float xi, float eta, float zeta, float* N, float dN[][3]) {
    float L[3][3] = {{0.5f * xi * (xi - 1.f), 1.f - xi * xi, 0.5f * xi * (xi + 1.f)},
                     {0.5f * eta * (eta - 1.f), 1.f - eta * eta, 0.5f * eta * (eta + 1.f)},
                     {0.5f * zeta * (zeta - 1.f), 1.f - zeta * zeta, 0.5f * zeta * (zeta + 1.f)}};
    float dL[3][3] = {{xi - 0.5f, -2.f * xi, xi + 0.5f},
                      {eta - 0.5f, -2.f * eta, eta + 0.5f},
                      {zeta - 0.5f, -2.f * zeta, zeta + 0.5f}};
    int idx = 0;
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) {
                if ((i == 1) + (j == 1) + (k == 1) > 1) {
                    continue;
                }
                N[idx] = L[0][i] * L[1][j] * L[2][k];
                for (int c = 0; c < 3; ++c) {
                    float a = (c == 0) ? dL[0][i] * L[1][j] * L[2][k]
                                       : (c == 1) ? L[0][i] * dL[1][j] * L[2][k]
                                                  : L[0][i] * L[1][j] * dL[2][k];
                    dN[idx][c] = a;
                }
                ++idx;
            }
        }
    }
}

__device__ void shape_PENTA6(float xi, float eta, float zeta, float* N, float dNdxi[][3]) {
    float Ntri[6];
    float dtri[6][3];
    shape_TRIA3(xi, eta, Ntri, dtri);
    float sz = 0.5f * (1.f - zeta);
    float tz = 0.5f * (1.f + zeta);
    float dsz = -0.5f;
    float dtz = 0.5f;
    for (int i = 0; i < 3; ++i) {
        N[i] = Ntri[i] * sz;
        N[i + 3] = Ntri[i] * tz;
        for (int c = 0; c < 2; ++c) {
            dNdxi[i][c] = dtri[i][c] * sz;
            dNdxi[i + 3][c] = dtri[i][c] * tz;
        }
        dNdxi[i][2] = Ntri[i] * dsz;
        dNdxi[i + 3][2] = Ntri[i] * dtz;
    }
}

/**
 * VTK vtkQuadraticWedge: parametric r,s in [0,1] with r+s<=1, t in [0,1] along thickness.
 * Engine wedge: same r=xi, s=eta; zeta in [-1,1] with t = (zeta+1)/2.
 */
__device__ void shape_PENTA15(float xi, float eta, float zeta, float* N, float dNdxi[][3]) {
    float r = xi;
    float s = eta;
    float t = 0.5f * (zeta + 1.f);

    N[0] = 2.f * (1.f - r - s) * (1.f - t) * (0.5f - r - s - t);
    N[1] = 2.f * r * (1.f - t) * (r - t - 0.5f);
    N[2] = 2.f * s * (1.f - t) * (s - t - 0.5f);
    N[3] = 2.f * (1.f - r - s) * t * (t - r - s - 0.5f);
    N[4] = 2.f * r * t * (r + t - 1.5f);
    N[5] = 2.f * s * t * (s + t - 1.5f);
    N[6] = 4.f * r * (1.f - r - s) * (1.f - t);
    N[7] = 4.f * r * s * (1.f - t);
    N[8] = 4.f * (1.f - r - s) * s * (1.f - t);
    N[9] = 4.f * r * (1.f - r - s) * t;
    N[10] = 4.f * r * s * t;
    N[11] = 4.f * (1.f - r - s) * s * t;
    N[12] = 4.f * t * (1.f - r - s) * (1.f - t);
    N[13] = 4.f * t * r * (1.f - t);
    N[14] = 4.f * t * s * (1.f - t);

    float dr[15], ds[15], dt[15];
    dr[0] = 2.f * (1.f - t) * (-1.5f + 2.f * r + 2.f * s + t);
    dr[1] = 2.f * (1.f - t) * (-0.5f + 2.f * r - t);
    dr[2] = 0.f;
    dr[3] = 2.f * t * (-0.5f + 2.f * r + 2.f * s - t);
    dr[4] = 2.f * t * (-1.5f + 2.f * r + t);
    dr[5] = 0.f;
    dr[6] = 4.f * (1.f - t) * (1.f - 2.f * r - s);
    dr[7] = 4.f * (1.f - t) * s;
    dr[8] = -dr[7];
    dr[9] = 4.f * t * (1.f - 2.f * r - s);
    dr[10] = 4.f * s * t;
    dr[11] = -dr[10];
    dr[12] = -4.f * t * (1.f - t);
    dr[13] = -dr[12];
    dr[14] = 0.f;

    ds[0] = dr[0];
    ds[1] = 0.f;
    ds[2] = 2.f * (1.f - t) * (-0.5f + 2.f * s - t);
    ds[3] = dr[3];
    ds[4] = 0.f;
    ds[5] = 2.f * t * (-1.5f + 2.f * s + t);
    ds[6] = -4.f * (1.f - r) * (1.f - t);
    ds[7] = -ds[6];
    ds[8] = 4.f * (1.f - t) * (1.f - r - 2.f * s);
    ds[9] = -4.f * r * t;
    ds[10] = -ds[9];
    ds[11] = 4.f * t * (1.f - r - 2.f * s);
    ds[12] = dr[12];
    ds[13] = 0.f;
    ds[14] = -ds[12];

    dt[0] = 2.f * (1.f - r - s) * (-1.5f + r + s + 2.f * t);
    dt[1] = 2.f * r * (-0.5f - r + 2.f * t);
    dt[2] = 2.f * s * (-0.5f - s + 2.f * t);
    dt[3] = 2.f * (1.f - r - s) * (-0.5f - r - s + 2.f * t);
    dt[4] = 2.f * r * (-1.5f + r + 2.f * t);
    dt[5] = 2.f * s * (-1.5f + s + 2.f * t);
    dt[6] = -4.f * r * (1.f - r - s);
    dt[7] = -4.f * r * s;
    dt[8] = -4.f * s * (1.f - r - s);
    dt[9] = -dt[6];
    dt[10] = -dt[7];
    dt[11] = -dt[8];
    dt[12] = 4.f * (1.f - 2.f * t) * (1.f - r - s);
    dt[13] = 4.f * (1.f - 2.f * t) * r;
    dt[14] = 4.f * (1.f - 2.f * t) * s;

    for (int i = 0; i < 15; ++i) {
        dNdxi[i][0] = dr[i];
        dNdxi[i][1] = ds[i];
        dNdxi[i][2] = 0.5f * dt[i];
    }
}

__device__ void shape_PYRA5(float xi, float eta, float zeta, float* N, float dNdxi[][3]) {
    float Nq[4];
    float dNq[4][3];
    shape_QUAD4(xi, eta, Nq, dNq);
    float sp = 1.f - zeta;
    N[0] = Nq[0] * sp;
    N[1] = Nq[1] * sp;
    N[2] = Nq[2] * sp;
    N[3] = Nq[3] * sp;
    N[4] = zeta;
    for (int i = 0; i < 4; ++i) {
        dNdxi[i][0] = dNq[i][0] * sp;
        dNdxi[i][1] = dNq[i][1] * sp;
        dNdxi[i][2] = -Nq[i];
    }
    dNdxi[4][0] = 0.f;
    dNdxi[4][1] = 0.f;
    dNdxi[4][2] = 1.f;
}

/**
 * VTK vtkQuadraticPyramid: r,s,t in [-1,1] with apex at t=+1, base at t=-1.
 * Map: r=xi, s=eta, t=2*zeta-1 with zeta in [0,1] (engine convention: base zeta=0, apex zeta=1).
 */
__device__ void shape_PYRA13(float xi, float eta, float zeta, float* N, float dNdxi[][3]) {
    float r = xi;
    float s = eta;
    float t = 2.f * zeta - 1.f;
    float t2 = t * t;

    N[0] = -(1.f - r) * (1.f - s) * (1.f - t) *
           (4.f + 3.f * r + 3.f * s + 2.f * r * s + 2.f * t + r * t + s * t + 2.f * r * s * t) / 16.f;
    N[1] = -(1.f + r) * (1.f - s) * (1.f - t) *
           (4.f - 3.f * r + 3.f * s - 2.f * r * s + 2.f * t - r * t + s * t - 2.f * r * s * t) / 16.f;
    N[2] = -(1.f + r) * (1.f + s) * (1.f - t) *
           (4.f - 3.f * r - 3.f * s + 2.f * r * s + 2.f * t - r * t - s * t + 2.f * r * s * t) / 16.f;
    N[3] = -(1.f - r) * (1.f + s) * (1.f - t) *
           (4.f + 3.f * r - 3.f * s - 2.f * r * s + 2.f * t + r * t - s * t - 2.f * r * s * t) / 16.f;
    N[4] = t * (1.f + t) / 2.f;
    N[5] = (1.f - r2) * (1.f - s) * (1.f - t) * (2.f + s + s * t) / 8.f;
    N[6] = (1.f + r) * (1.f - s2) * (1.f - t) * (2.f - r - r * t) / 8.f;
    N[7] = (1.f - r2) * (1.f + s) * (1.f - t) * (2.f - s - s * t) / 8.f;
    N[8] = (1.f - r) * (1.f - s2) * (1.f - t) * (2.f + r + r * t) / 8.f;
    N[9] = (1.f - r) * (1.f - s) * (1.f - t2) / 4.f;
    N[10] = (1.f + r) * (1.f - s) * (1.f - t2) / 4.f;
    N[11] = (1.f + r) * (1.f + s) * (1.f - t2) / 4.f;
    N[12] = (1.f - r) * (1.f + s) * (1.f - t2) / 4.f;

    float rm = 1.f - r;
    float rp = 1.f + r;
    float sm = 1.f - s;
    float sp = 1.f + s;
    float tm = 1.f - t;
    float r2b = 1.f - r * r;
    float t2b = 1.f - t * t;

    float d_dr[13], d_ds[13], d_dt[13];
    d_dr[0] = -0.125f * (sm * tm - 2.f * r * sm * tm - s * sm * tm - t * sm * tm - 2.f * sm * tm);
    d_dr[1] = 0.125f * (sm * tm + 2.f * r * sm * tm - s * sm * tm - t * sm * tm - 2.f * sm * tm);
    d_dr[2] = 0.125f * (sp * tm + 2.f * r * sp * tm + s * sp * tm - t * sp * tm - 2.f * sp * tm);
    d_dr[3] = -0.125f * (sp * tm - 2.f * r * sp * tm + s * sp * tm - t * sp * tm - 2.f * sp * tm);
    d_dr[4] = 0.f;
    d_dr[5] = -0.5f * r * sm * tm;
    d_dr[6] = 0.25f * (tm - s2 * tm);
    d_dr[7] = -0.5f * r * sp * tm;
    d_dr[8] = -0.25f * (tm - s2 * tm);
    d_dr[9] = -0.25f * (1.f - s) * (1.f - t2);
    d_dr[10] = 0.25f * (1.f - s) * (1.f - t2);
    d_dr[11] = 0.25f * (1.f + s) * (1.f - t2);
    d_dr[12] = -0.25f * (1.f + s) * (1.f - t2);

    d_ds[0] = -0.125f * (rm * tm - 2.f * s * rm * tm - r * rm * tm - t * rm * tm - 2.f * rm * tm);
    d_ds[1] = -0.125f * (rp * tm - 2.f * s * rp * tm + r * rp * tm - t * rp * tm - 2.f * rp * tm);
    d_ds[2] = 0.125f * (rp * tm + 2.f * s * rp * tm + r * rp * tm - t * rp * tm - 2.f * rp * tm);
    d_ds[3] = 0.125f * (rm * tm + 2.f * s * rm * tm - r * rm * tm - t * rm * tm - 2.f * rm * tm);
    d_ds[4] = 0.f;
    d_ds[5] = -0.25f * tm * r2b;
    d_ds[6] = -0.5f * tm * s * rp;
    d_ds[7] = 0.25f * tm * r2b;
    d_ds[8] = -0.5f * tm * s * rm;
    d_ds[9] = -0.25f * rm * t2b;
    d_ds[10] = -0.25f * rp * t2b;
    d_ds[11] = 0.25f * rp * t2b;
    d_ds[12] = 0.25f * rm * t2b;

    d_dt[0] = -0.125f * (rm * sm - 2.f * t * rm * sm - r * rm * sm - s * rm * sm - 2.f * rm * sm);
    d_dt[1] = -0.125f * (rp * sm - 2.f * t * rp * sm + r * rp * sm - s * rp * sm - 2.f * rp * sm);
    d_dt[2] = -0.125f * (rp * sp - 2.f * t * rp * sp + r * rp * sp + s * rp * sp - 2.f * rp * sp);
    d_dt[3] = -0.125f * (rm * sp - 2.f * t * rm * sp - r * rm * sp + s * rm * sp - 2.f * rm * sp);
    d_dt[4] = 0.5f + t;
    d_dt[5] = -0.25f * (sm - r * r * sm);
    d_dt[6] = -0.25f * (rp - s * s * rp);
    d_dt[7] = -0.25f * (sp - r * r * sp);
    d_dt[8] = -0.25f * (rm - s * s * rm);
    d_dt[9] = -0.5f * (1.f - r) * (1.f - s) * t;
    d_dt[10] = -0.5f * (1.f + r) * (1.f - s) * t;
    d_dt[11] = -0.5f * (1.f + r) * (1.f + s) * t;
    d_dt[12] = -0.5f * (1.f - r) * (1.f + s) * t;

    for (int i = 0; i < 13; ++i) {
        dNdxi[i][0] = d_dr[i];
        dNdxi[i][1] = d_ds[i];
        dNdxi[i][2] = 2.f * d_dt[i];
    }
}

__device__ void evaluateShapeFunctions(ElementType t, float xi, float eta, float zeta, float* N, float (*dNdxi)[3],
                                       int& nNodes) {
    nNodes = element_max_nodes(t);
    zero_N_dN(nNodes, N, dNdxi);
    switch (t) {
    case ElementType::SEG2: {
        float d1[2][1];
        shape_SEG2(xi, N, d1);
        for (int i = 0; i < 2; ++i) {
            dNdxi[i][0] = d1[i][0];
        }
        break;
    }
    case ElementType::SEG3: {
        float d1[3][1];
        shape_SEG3(xi, N, d1);
        for (int i = 0; i < 3; ++i) {
            dNdxi[i][0] = d1[i][0];
        }
        break;
    }
    case ElementType::TRIA3: {
        float d2[3][2];
        shape_TRIA3(xi, eta, N, d2);
        for (int i = 0; i < 3; ++i) {
            dNdxi[i][0] = d2[i][0];
            dNdxi[i][1] = d2[i][1];
        }
        break;
    }
    case ElementType::TRIA6: {
        float d2[6][2];
        shape_TRIA6(xi, eta, N, d2);
        for (int i = 0; i < 6; ++i) {
            dNdxi[i][0] = d2[i][0];
            dNdxi[i][1] = d2[i][1];
        }
        break;
    }
    case ElementType::QUAD4: {
        float d2[4][2];
        shape_QUAD4(xi, eta, N, d2);
        for (int i = 0; i < 4; ++i) {
            dNdxi[i][0] = d2[i][0];
            dNdxi[i][1] = d2[i][1];
        }
        break;
    }
    case ElementType::QUAD8: {
        float d2[8][2];
        shape_QUAD8(xi, eta, N, d2);
        for (int i = 0; i < 8; ++i) {
            dNdxi[i][0] = d2[i][0];
            dNdxi[i][1] = d2[i][1];
        }
        break;
    }
    case ElementType::QUAD9: {
        float d2[9][2];
        shape_QUAD9(xi, eta, N, d2);
        for (int i = 0; i < 9; ++i) {
            dNdxi[i][0] = d2[i][0];
            dNdxi[i][1] = d2[i][1];
        }
        break;
    }
    case ElementType::TETRA4:
        shape_TETRA4(xi, eta, zeta, N, dNdxi);
        break;
    case ElementType::TETRA10:
        shape_TETRA10(xi, eta, zeta, N, dNdxi);
        break;
    case ElementType::HEXA8:
        shape_HEXA8(xi, eta, zeta, N, dNdxi);
        break;
    case ElementType::HEXA20:
        shape_HEXA20(xi, eta, zeta, N, dNdxi);
        break;
    case ElementType::PENTA6:
        shape_PENTA6(xi, eta, zeta, N, dNdxi);
        break;
    case ElementType::PENTA15:
        shape_PENTA15(xi, eta, zeta, N, dNdxi);
        break;
    case ElementType::PYRA5:
        shape_PYRA5(xi, eta, zeta, N, dNdxi);
        break;
    case ElementType::PYRA13:
        shape_PYRA13(xi, eta, zeta, N, dNdxi);
        break;
    default:
        nNodes = 0;
        break;
    }
}

__device__ int element_max_nodes(ElementType t) {
    switch (t) {
    case ElementType::SEG2:
        return 2;
    case ElementType::SEG3:
        return 3;
    case ElementType::TRIA3:
        return 3;
    case ElementType::TRIA6:
        return 6;
    case ElementType::QUAD4:
        return 4;
    case ElementType::QUAD8:
        return 8;
    case ElementType::QUAD9:
        return 9;
    case ElementType::TETRA4:
        return 4;
    case ElementType::TETRA10:
        return 10;
    case ElementType::HEXA8:
        return 8;
    case ElementType::HEXA20:
        return 20;
    case ElementType::PENTA6:
        return 6;
    case ElementType::PENTA15:
        return 15;
    case ElementType::PYRA5:
        return 5;
    case ElementType::PYRA13:
        return 13;
    default:
        return 0;
    }
}

__device__ void eval_shape_and_grad(ElementType t, float xi, float eta, float zeta, float* N, float (*dNdxi)[3],
                                     int& nNodes) {
    evaluateShapeFunctions(t, xi, eta, zeta, N, dNdxi, nNodes);
}

} // namespace webaster::gpu
