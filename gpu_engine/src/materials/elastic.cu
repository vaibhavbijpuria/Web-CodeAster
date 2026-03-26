#include "elastic.h"

#include <cmath>

namespace webaster::gpu {

__device__ void computeIsotropicElasticity3D(float E, float nu, float D[36]) {
    float lam = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
    float mu = E / (2.f * (1.f + nu));
    float c = lam + 2.f * mu;
    for (int i = 0; i < 36; ++i) {
        D[i] = 0.f;
    }
    auto set = [&](int r, int c, float v) { D[r * 6 + c] = v; };
    set(0, 0, c);
    set(0, 1, lam);
    set(0, 2, lam);
    set(1, 0, lam);
    set(1, 1, c);
    set(1, 2, lam);
    set(2, 0, lam);
    set(2, 1, lam);
    set(2, 2, c);
    set(3, 3, mu);
    set(4, 4, mu);
    set(5, 5, mu);
}

__device__ void computeOrthotropicElasticity3D(const float props[9], float D[36]) {
    float E1 = props[0];
    float E2 = props[1];
    float E3 = props[2];
    float nu12 = props[3];
    float nu13 = props[4];
    float nu23 = props[5];
    float G12 = props[6];
    float G13 = props[7];
    float G23 = props[8];
    float nu21 = nu12 * E2 / E1;
    float nu31 = nu13 * E3 / E1;
    float nu32 = nu23 * E3 / E2;
    float S[3][3] = {{1.f / E1, -nu12 / E1, -nu13 / E1},
                     {-nu12 / E1, 1.f / E2, -nu23 / E2},
                     {-nu13 / E1, -nu23 / E2, 1.f / E3}};
    (void)nu21;
    (void)nu31;
    (void)nu32;
    float det = S[0][0] * (S[1][1] * S[2][2] - S[1][2] * S[2][1]) -
                S[0][1] * (S[1][0] * S[2][2] - S[1][2] * S[2][0]) +
                S[0][2] * (S[1][0] * S[2][1] - S[1][1] * S[2][0]);
    for (int i = 0; i < 36; ++i) {
        D[i] = 0.f;
    }
    if (fabsf(det) < 1e-40f) {
        computeIsotropicElasticity3D(E1, 0.3f, D);
        return;
    }
    float invdet = 1.f / det;
    float C[3][3];
    C[0][0] = (S[1][1] * S[2][2] - S[1][2] * S[2][1]) * invdet;
    C[0][1] = (S[0][2] * S[2][1] - S[0][1] * S[2][2]) * invdet;
    C[0][2] = (S[0][1] * S[1][2] - S[0][2] * S[1][1]) * invdet;
    C[1][0] = (S[1][2] * S[2][0] - S[1][0] * S[2][2]) * invdet;
    C[1][1] = (S[0][0] * S[2][2] - S[0][2] * S[2][0]) * invdet;
    C[1][2] = (S[0][2] * S[1][0] - S[0][0] * S[1][2]) * invdet;
    C[2][0] = (S[1][0] * S[2][1] - S[1][1] * S[2][0]) * invdet;
    C[2][1] = (S[0][1] * S[2][0] - S[0][0] * S[2][1]) * invdet;
    C[2][2] = (S[0][0] * S[1][1] - S[0][1] * S[1][0]) * invdet;
    auto set = [&](int r, int c, float v) { D[r * 6 + c] = v; };
    set(0, 0, C[0][0]);
    set(0, 1, C[0][1]);
    set(0, 2, C[0][2]);
    set(1, 0, C[1][0]);
    set(1, 1, C[1][1]);
    set(1, 2, C[1][2]);
    set(2, 0, C[2][0]);
    set(2, 1, C[2][1]);
    set(2, 2, C[2][2]);
    set(3, 3, G12);
    set(4, 4, G23);
    set(5, 5, G13);
}

__device__ void computePlaneStressD(float E, float nu, float D[9]) {
    float c = E / (1.f - nu * nu);
    D[0] = c;
    D[1] = c * nu;
    D[2] = 0.f;
    D[3] = c * nu;
    D[4] = c;
    D[5] = 0.f;
    D[6] = 0.f;
    D[7] = 0.f;
    D[8] = E / (2.f * (1.f + nu));
}

__device__ void computePlaneStrainD(float E, float nu, float D[9]) {
    float lam = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
    float mu = E / (2.f * (1.f + nu));
    float c = lam + 2.f * mu;
    D[0] = c;
    D[1] = lam;
    D[2] = 0.f;
    D[3] = lam;
    D[4] = c;
    D[5] = 0.f;
    D[6] = 0.f;
    D[7] = 0.f;
    D[8] = mu;
}

__device__ void computeAxisymmetricD(float E, float nu, float D[16]) {
    float lam = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
    float mu = E / (2.f * (1.f + nu));
    float c = lam + 2.f * mu;
    for (int i = 0; i < 16; ++i) {
        D[i] = 0.f;
    }
    auto set = [&](int r, int c, float v) { D[r * 4 + c] = v; };
    set(0, 0, c);
    set(0, 1, lam);
    set(1, 0, lam);
    set(1, 1, c);
    set(2, 2, c);
    set(3, 3, mu);
}

__device__ void computeThermalStrainVector(float alpha, float dT, int dim, float eps_th[6]) {
    float e = alpha * dT;
    eps_th[0] = (dim >= 1) ? e : 0.f;
    eps_th[1] = (dim >= 2) ? e : 0.f;
    eps_th[2] = (dim >= 3) ? e : 0.f;
    eps_th[3] = 0.f;
    eps_th[4] = 0.f;
    eps_th[5] = 0.f;
}

__device__ void D6x6_from_flat(const float Df[36], float D[6][6]) {
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            D[i][j] = Df[i * 6 + j];
        }
    }
}

__device__ void computeIsotropicD(float E, float nu, float D[6][6]) {
    float Df[36];
    computeIsotropicElasticity3D(E, nu, Df);
    D6x6_from_flat(Df, D);
}

} // namespace webaster::gpu
