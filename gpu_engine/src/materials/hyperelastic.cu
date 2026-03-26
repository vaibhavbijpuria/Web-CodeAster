#include "hyperelastic.h"

#include <cmath>

namespace webaster::gpu {

__device__ void rightCauchyGreen(const float F[9], float C[9]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float s = 0.f;
            for (int k = 0; k < 3; ++k) {
                s += F[k * 3 + i] * F[k * 3 + j];
            }
            C[i * 3 + j] = s;
        }
    }
}

__device__ bool invert3x3(const float A[9], float Ainv[9]) {
    float a = A[0], b = A[1], c = A[2];
    float d = A[3], e = A[4], f = A[5];
    float g = A[6], h = A[7], i = A[8];
    float det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (fabsf(det) < 1e-20f) {
        return false;
    }
    float invdet = 1.f / det;
    Ainv[0] = (e * i - f * h) * invdet;
    Ainv[1] = (c * h - b * i) * invdet;
    Ainv[2] = (b * f - c * e) * invdet;
    Ainv[3] = (f * g - d * i) * invdet;
    Ainv[4] = (a * i - c * g) * invdet;
    Ainv[5] = (c * d - a * f) * invdet;
    Ainv[6] = (d * h - e * g) * invdet;
    Ainv[7] = (b * g - a * h) * invdet;
    Ainv[8] = (a * e - b * d) * invdet;
    return true;
}

__device__ void computeNeoHookeanStress(const float F[9], float mu, float lambda, float S[9]) {
    float C[9];
    rightCauchyGreen(F, C);
    float Cinv[9];
    if (!invert3x3(C, Cinv)) {
        for (int k = 0; k < 9; ++k) {
            S[k] = 0.f;
        }
        return;
    }
    float J = F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) +
              F[2] * (F[3] * F[7] - F[4] * F[6]);
    float Jpos = fabsf(J);
    if (Jpos < 1e-14f) {
        Jpos = 1e-14f;
    }
    float lnJ = logf(Jpos);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float I = (i == j) ? 1.f : 0.f;
            S[i * 3 + j] = mu * (I - Cinv[i * 3 + j]) + lambda * lnJ * Cinv[i * 3 + j];
        }
    }
}

__device__ void computeMooneyRivlinStress(const float F[9], float C10, float C01, float D1, float S[9]) {
    float C[9];
    rightCauchyGreen(F, C);
    float Cinv[9];
    if (!invert3x3(C, Cinv)) {
        for (int k = 0; k < 9; ++k) {
            S[k] = 0.f;
        }
        return;
    }
    float J = F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) +
              F[2] * (F[3] * F[7] - F[4] * F[6]);
    float I1 = C[0] + C[4] + C[8];
    float traceC2 = C[0] * C[0] + C[1] * C[3] + C[2] * C[6] + C[3] * C[1] + C[4] * C[4] + C[5] * C[7] +
                  C[6] * C[2] + C[7] * C[5] + C[8] * C[8];
    float I2 = 0.5f * (I1 * I1 - traceC2);
    float p = 2.f * (J - 1.f) / D1;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float I = (i == j) ? 1.f : 0.f;
            float term = 2.f * C10 * I + 2.f * C01 * (I1 * I - C[i * 3 + j]);
            S[i * 3 + j] = term - p * Cinv[i * 3 + j];
        }
    }
    (void)I2;
}

__device__ void computeDeformationGradient(const float dNdx[][3], const float u[][3], int nNodes, float F[9]) {
    F[0] = 1.f;
    F[4] = 1.f;
    F[8] = 1.f;
    F[1] = F[2] = F[3] = F[5] = F[6] = F[7] = 0.f;
    for (int a = 0; a < nNodes; ++a) {
        F[0] += dNdx[a][0] * u[a][0];
        F[1] += dNdx[a][1] * u[a][0];
        F[2] += dNdx[a][2] * u[a][0];
        F[3] += dNdx[a][0] * u[a][1];
        F[4] += dNdx[a][1] * u[a][1];
        F[5] += dNdx[a][2] * u[a][1];
        F[6] += dNdx[a][0] * u[a][2];
        F[7] += dNdx[a][1] * u[a][2];
        F[8] += dNdx[a][2] * u[a][2];
    }
}

__device__ void greenLagrangeStrain(const float C[9], float E[9]) {
    for (int i = 0; i < 9; ++i) {
        int r = i / 3;
        int c = i % 3;
        float I = (r == c) ? 1.f : 0.f;
        E[i] = 0.5f * (C[i] - I);
    }
}

__device__ void computeNeoHookeanTangent(const float F[9], float mu, float lambda, float CC[81]) {
    float C[9];
    rightCauchyGreen(F, C);
    float Cinv[9];
    if (!invert3x3(C, Cinv)) {
        for (int i = 0; i < 81; ++i) {
            CC[i] = 0.f;
        }
        return;
    }
    float J = F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) +
              F[2] * (F[3] * F[7] - F[4] * F[6]);
    float lnJ = logf(fmaxf(fabsf(J), 1e-14f));
    for (int A = 0; A < 3; ++A) {
        for (int B = 0; B < 3; ++B) {
            for (int Cidx = 0; Cidx < 3; ++Cidx) {
                for (int D = 0; D < 3; ++D) {
                    int row = A * 3 + B;
                    int col = Cidx * 3 + D;
                    float term = lambda * Cinv[A * 3 + B] * Cinv[Cidx * 3 + D];
                    term -= (mu + lambda * lnJ) * 0.5f *
                            (Cinv[A * 3 + Cidx] * Cinv[B * 3 + D] + Cinv[A * 3 + D] * Cinv[B * 3 + Cidx]);
                    term += mu * 0.5f * (Cinv[A * 3 + Cidx] * Cinv[B * 3 + D] + Cinv[A * 3 + D] * Cinv[B * 3 + Cidx]);
                    CC[row * 9 + col] = term;
                }
            }
        }
    }
}

} // namespace webaster::gpu
