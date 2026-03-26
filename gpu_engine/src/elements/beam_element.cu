#include "beam_element.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace webaster::gpu {

namespace {

__host__ __device__ float vecLen3(const float* v) {
    return sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

__host__ __device__ void vecUnit3(float* v) {
    float L = vecLen3(v);
    if (L > 1e-20f) {
        v[0] /= L;
        v[1] /= L;
        v[2] /= L;
    }
}

__host__ __device__ void cross3(const float a[3], const float b[3], float c[3]) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

__host__ __device__ void mat12_zero(float K[12][12]) {
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            K[i][j] = 0.f;
        }
    }
}

__host__ __device__ void add_axial(float EA_over_L, float K[12][12]) {
    int i = 0, j = 6;
    K[i][i] += EA_over_L;
    K[j][j] += EA_over_L;
    K[i][j] -= EA_over_L;
    K[j][i] -= EA_over_L;
}

__host__ __device__ void add_torsion(float GJ_over_L, float K[12][12]) {
    int i = 3, j = 9;
    K[i][i] += GJ_over_L;
    K[j][j] += GJ_over_L;
    K[i][j] -= GJ_over_L;
    K[j][i] -= GJ_over_L;
}

__host__ __device__ void bending4_euler(float EI, float L, int d0, int d1, int d2, int d3, float K[12][12]) {
    float L2 = L * L;
    float L3 = L2 * L;
    float c = EI / L3;
    float k11 = 12.f * c;
    float k12 = 6.f * L * c;
    float k22 = 4.f * L2 * c;
    float k23 = 2.f * L2 * c;
    float k33 = 12.f * c;
    float k34 = -6.f * L * c;
    float k44 = 4.f * L2 * c;
    int idx[4] = {d0, d1, d2, d3};
    float kb[4][4] = {{k11, k12, -k11, k12}, {k12, k22, -k12, k23}, {-k11, -k12, k11, -k12}, {k12, k23, -k12, k44}};
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            int ia = idx[a];
            int ib = idx[b];
            K[ia][ib] += kb[a][b];
        }
    }
}

__host__ __device__ void bending4_timoshenko(float EI, float GAk, float L, int d0, int d1, int d2, int d3,
                                           float K[12][12]) {
    float phi = 12.f * EI / (GAk * L * L);
    float L2 = L * L;
    float L3 = L2 * L;
    float den = 1.f + phi;
    float c = EI / (L3 * den);
    float k11 = 12.f * c;
    float k12 = 6.f * L * c;
    float k22 = (4.f + phi) * L2 * c;
    float k23 = (2.f - phi) * L2 * c;
    float k33 = 12.f * c;
    float k34 = -6.f * L * c;
    float k44 = (4.f + phi) * L2 * c;
    int idx[4] = {d0, d1, d2, d3};
    float kb[4][4] = {{k11, k12, -k11, k12}, {k12, k22, -k12, k23}, {-k11, -k12, k11, -k12}, {k12, k23, -k12, k44}};
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            int ia = idx[a];
            int ib = idx[b];
            K[ia][ib] += kb[a][b];
        }
    }
}

__host__ __device__ void mat12_mul_TKT(const float K[12][12], const float T[12][12], float out[12][12]) {
    float tmp[12][12];
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            float s = 0.f;
            for (int k = 0; k < 12; ++k) {
                s += K[i][k] * T[k][j];
            }
            tmp[i][j] = s;
        }
    }
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            float s = 0.f;
            for (int k = 0; k < 12; ++k) {
                s += T[k][i] * tmp[k][j];
            }
            out[i][j] = s;
        }
    }
}

} // namespace

__host__ __device__ void beamLocalStiffnessEulerBernoulli(const BeamSectionProps& sec, float L, float K12[12][12]) {
    mat12_zero(K12);
    float EA_L = sec.E * sec.A / L;
    float GJ_L = sec.G * sec.J / L;
    add_axial(EA_L, K12);
    add_torsion(GJ_L, K12);
    bending4_euler(sec.E * sec.Iz, L, 2, 4, 8, 10, K12);
    bending4_euler(sec.E * sec.Iy, L, 1, 5, 7, 11, K12);
}

__host__ __device__ void beamLocalStiffnessTimoshenko(const BeamSectionProps& sec, float L, float K12[12][12]) {
    mat12_zero(K12);
    float EA_L = sec.E * sec.A / L;
    float GJ_L = sec.G * sec.J / L;
    add_axial(EA_L, K12);
    add_torsion(GJ_L, K12);
    float GAkz = sec.G * sec.A * sec.kappa_z;
    float GAky = sec.G * sec.A * sec.kappa_y;
    bending4_timoshenko(sec.E * sec.Iz, GAkz, L, 2, 4, 8, 10, K12);
    bending4_timoshenko(sec.E * sec.Iy, GAky, L, 1, 5, 7, 11, K12);
}

__host__ __device__ void beamTransform12(const float ex[3], const float ey[3], const float ez[3], float T[12][12]) {
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            T[i][j] = 0.f;
        }
    }
    float R[3][3] = {{ex[0], ex[1], ex[2]}, {ey[0], ey[1], ey[2]}, {ez[0], ez[1], ez[2]}};
    for (int n = 0; n < 2; ++n) {
        int o = n * 6;
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                T[o + a][o + b] = R[a][b];
                T[o + 3 + a][o + 3 + b] = R[a][b];
            }
        }
    }
}

__host__ __device__ void beamGlobalStiffness12(const BeamSectionProps& sec, const float x1[3], const float x2[3],
                                               float Kg[12][12]) {
    float dx[3] = {x2[0] - x1[0], x2[1] - x1[1], x2[2] - x1[2]};
    float L = vecLen3(dx);
    if (L < 1e-20f) {
        mat12_zero(Kg);
        return;
    }
    float ex[3] = {dx[0] / L, dx[1] / L, dx[2] / L};
    float ref[3] = {0.f, 0.f, 1.f};
    float ez[3];
    cross3(ex, ref, ez);
    if (vecLen3(ez) < 1e-6f) {
        ref[0] = 0.f;
        ref[1] = 1.f;
        ref[2] = 0.f;
        cross3(ex, ref, ez);
    }
    vecUnit3(ez);
    float ey[3];
    cross3(ez, ex, ey);
    vecUnit3(ey);
    float Kl[12][12];
    if (sec.timoshenko) {
        beamLocalStiffnessTimoshenko(sec, L, Kl);
    } else {
        beamLocalStiffnessEulerBernoulli(sec, L, Kl);
    }
    float T[12][12];
    beamTransform12(ex, ey, ez, T);
    mat12_mul_TKT(Kl, T, Kg);
}

__host__ void beamConsistentMass12(const BeamSectionProps& sec, float L, float M12[12][12]) {
    mat12_zero(M12);
    float m = sec.rho * sec.A * L;
    float mL = m * L;
    float rx2 = sec.J / (sec.A > 1e-20f ? sec.A : 1.f);
    float c_ax = m / 6.f;
    M12[0][0] = 2.f * c_ax;
    M12[0][6] = c_ax;
    M12[6][0] = c_ax;
    M12[6][6] = 2.f * c_ax;
    float mu = m / 420.f;
    float a = 156.f * mu;
    float b = 22.f * mL * mu;
    float c = 4.f * mL * mL * mu;
    float d = 54.f * mu;
    float e = -13.f * mL * mu;
    float f = -3.f * mL * mL * mu;
    int idxv[4] = {1, 5, 7, 11};
    float Mv[4][4] = {{a, b, d, e}, {b, c, e, f}, {d, e, a, -b}, {e, f, -b, c}};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int ii = idxv[i];
            int jj = idxv[j];
            M12[ii][jj] += Mv[i][j];
        }
    }
    int idxw[4] = {2, 4, 8, 10};
    float Mw[4][4] = {{a, b, d, e}, {b, c, e, f}, {d, e, a, -b}, {e, f, -b, c}};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int ii = idxw[i];
            int jj = idxw[j];
            M12[ii][jj] += Mw[i][j];
        }
    }
    float mt = sec.rho * rx2 * L / 6.f;
    M12[3][3] += 2.f * mt;
    M12[3][9] += mt;
    M12[9][3] += mt;
    M12[9][9] += 2.f * mt;
}

__host__ void beamDistributedLoadUniformLocal(const float w[3], float L, float F12[12]) {
    for (int i = 0; i < 12; ++i) {
        F12[i] = 0.f;
    }
    float wx = w[0], wy = w[1], wz = w[2];
    F12[0] = wx * L * 0.5f;
    F12[6] = wx * L * 0.5f;
    F12[1] = wy * L * 0.5f;
    F12[5] = wy * L * L / 12.f;
    F12[7] = wy * L * 0.5f;
    F12[11] = -wy * L * L / 12.f;
    F12[2] = wz * L * 0.5f;
    F12[4] = -wz * L * L / 12.f;
    F12[8] = wz * L * 0.5f;
    F12[10] = wz * L * L / 12.f;
}

__host__ void beamDistributedLoadLinearLocal(const float w1[3], const float w2[3], float L, float F12[12]) {
    for (int i = 0; i < 12; ++i) {
        F12[i] = 0.f;
    }
    auto trap = [&](float a, float b, float& integ, float& mom1, float& mom2) {
        integ = 0.5f * (a + b) * L;
        float da = (b - a) / L;
        float Q1 = a * L + 0.5f * da * L * L;
        float Q2 = 0.5f * a * L * L + da * L * L * L / 3.f;
        mom1 = -(2.f * Q2 - Q1 * L) / L;
        mom2 = (Q2 - 0.5f * Q1 * L) / L;
    };
    float ix, mx1, mx2;
    trap(w1[0], w2[0], ix, mx1, mx2);
    F12[0] += ix * 0.5f;
    F12[6] += ix * 0.5f;
    float iy, my1, my2;
    trap(w1[1], w2[1], iy, my1, my2);
    F12[1] += iy * 0.5f;
    F12[5] += my1;
    F12[7] += iy * 0.5f;
    F12[11] += my2;
    float iz, mz1, mz2;
    trap(w1[2], w2[2], iz, mz1, mz2);
    F12[2] += iz * 0.5f;
    F12[4] += mz1;
    F12[8] += iz * 0.5f;
    F12[10] += mz2;
}

__host__ void beamPointLoadLocal(const float P[3], float L, float a, float F12[12]) {
    for (int i = 0; i < 12; ++i) {
        F12[i] = 0.f;
    }
    float b = L - a;
    if (L < 1e-20f) {
        return;
    }
    float L2 = L * L;
    float L3 = L2 * L;
    F12[0] += P[0] * b / L;
    F12[6] += P[0] * a / L;
    float Qy = P[1];
    F12[1] += Qy * b * b * (3.f * a + b) / L3;
    F12[7] += Qy * a * a * (a + 3.f * b) / L3;
    F12[5] += Qy * a * b * b / L2;
    F12[11] += -Qy * a * a * b / L2;
    float Qz = P[2];
    F12[2] += Qz * b * b * (3.f * a + b) / L3;
    F12[8] += Qz * a * a * (a + 3.f * b) / L3;
    F12[4] += -Qz * a * b * b / L2;
    F12[10] += Qz * a * a * b / L2;
}

__host__ float beamCantileverTipZAnalytical(float P, float L, float E, float Iz) {
    return P * L * L * L / (3.f * E * Iz);
}

__host__ float beamSimplySupportedMidZAnalytical(float P, float L, float E, float Iz) {
    return P * L * L * L / (48.f * E * Iz);
}

__host__ float beamEulerBernoulliBendingFrequency(int mode, float L, float E, float rho, float A, float Iz) {
    if (mode < 1) {
        mode = 1;
    }
    const float pi = 3.14159265f;
    float kn = static_cast<float>(mode) * pi / L;
    float mu = rho * A;
    if (mu < 1e-30f || Iz < 1e-30f) {
        return 0.f;
    }
    return kn * kn * sqrtf(E * Iz / mu);
}

__global__ void computeBeamStiffness(const float* node_coords, const int* elem_conn, const BeamSectionProps* sections,
                                     float* elem_K, int nElements, int use_timoshenko) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nElements) {
        return;
    }
    int n1 = elem_conn[e * 2 + 0];
    int n2 = elem_conn[e * 2 + 1];
    float x1[3] = {node_coords[n1 * 3 + 0], node_coords[n1 * 3 + 1], node_coords[n1 * 3 + 2]};
    float x2[3] = {node_coords[n2 * 3 + 0], node_coords[n2 * 3 + 1], node_coords[n2 * 3 + 2]};
    BeamSectionProps sec = sections[e];
    sec.timoshenko = (use_timoshenko != 0);
    float Kg[12][12];
    beamGlobalStiffness12(sec, x1, x2, Kg);
    float* out = elem_K + e * 144;
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            out[i * 12 + j] = Kg[i][j];
        }
    }
}

__host__ float beamTimoshenkoShearParameterY(float E, float Iy, float G, float A, float kappa_y, float L) {
    float GAk = G * A * kappa_y;
    if (GAk < 1e-30f || L < 1e-30f) {
        return 0.f;
    }
    return 12.f * E * Iy / (GAk * L * L);
}

__host__ float beamTimoshenkoShearParameterZ(float E, float Iz, float G, float A, float kappa_z, float L) {
    float GAk = G * A * kappa_z;
    if (GAk < 1e-30f || L < 1e-30f) {
        return 0.f;
    }
    return 12.f * E * Iz / (GAk * L * L);
}

__host__ bool beamLocalStiffnessIsSymmetric(const float K[12][12], float rel_tol) {
    for (int i = 0; i < 12; ++i) {
        for (int j = i + 1; j < 12; ++j) {
            float a = K[i][j];
            float b = K[j][i];
            float scale = 1.f + std::fabs(a) + std::fabs(b);
            if (std::fabs(a - b) > rel_tol * scale) {
                return false;
            }
        }
    }
    return true;
}

__host__ void beamRotateVec3ToGlobal(const float T[12][12], const float v_local[3], int node_index, float v_global[3]) {
    int o = node_index * 6;
    for (int i = 0; i < 3; ++i) {
        v_global[i] = T[o + i][o + 0] * v_local[0] + T[o + i][o + 1] * v_local[1] + T[o + i][o + 2] * v_local[2];
    }
}

__host__ float beamStrainEnergyLocal(const float K[12][12], const float u[12]) {
    float e = 0.f;
    for (int i = 0; i < 12; ++i) {
        float Ku = 0.f;
        for (int j = 0; j < 12; ++j) {
            Ku += K[i][j] * u[j];
        }
        e += 0.5f * u[i] * Ku;
    }
    return e;
}

__host__ float beamEquivalentTipLoadFromUDL(float wz, float L) {
    return wz * L;
}

__host__ void beamAddSelfWeightLocal(const BeamSectionProps& sec, float L, const float dir[3], float F12[12]) {
    float gmag = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (gmag < 1e-20f) {
        return;
    }
    float w[3] = {sec.rho * sec.A * dir[0] / gmag * 9.80665f, sec.rho * sec.A * dir[1] / gmag * 9.80665f,
                  sec.rho * sec.A * dir[2] / gmag * 9.80665f};
    float Fg[12];
    beamDistributedLoadUniformLocal(w, L, Fg);
    for (int i = 0; i < 12; ++i) {
        F12[i] += Fg[i];
    }
}

__host__ float beamCantileverFirstBendingFrequencyEuler(float L, float E, float rho, float A, float Iz) {
    const float betaL = 1.8751040687f;
    float mu = rho * A;
    if (mu < 1e-30f || Iz < 1e-30f || L < 1e-30f) {
        return 0.f;
    }
    float kn = betaL / L;
    return kn * kn * sqrtf(E * Iz / mu);
}

__host__ void beamCopyStiffnessRowMajor(const float K[12][12], float* out_row_major) {
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            out_row_major[i * 12 + j] = K[i][j];
        }
    }
}

__host__ void beamAxialBarStiffness2x2(float EA, float L, float k2[2][2]) {
    float c = EA / L;
    k2[0][0] = c;
    k2[0][1] = -c;
    k2[1][0] = -c;
    k2[1][1] = c;
}

__host__ float beamMaxEntryAbs12(const float K[12][12]) {
    float m = 0.f;
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            m = std::max(m, std::fabs(K[i][j]));
        }
    }
    return m;
}

} // namespace webaster::gpu
