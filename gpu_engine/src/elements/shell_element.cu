#include "shell_element.h"

#include <cmath>
#include <cstring>

namespace webaster::gpu {

namespace {

constexpr int kMaxDof = 40;

__host__ __device__ void quad4Shape(float xi, float eta, float* N, float* dNdxi, float* dNdeta) {
    float xm = 0.5f * (1.f - xi);
    float xp = 0.5f * (1.f + xi);
    float ym = 0.5f * (1.f - eta);
    float yp = 0.5f * (1.f + eta);
    N[0] = xm * ym;
    N[1] = xp * ym;
    N[2] = xp * yp;
    N[3] = xm * yp;
    dNdxi[0] = -0.5f * ym;
    dNdxi[1] = 0.5f * ym;
    dNdxi[2] = 0.5f * yp;
    dNdxi[3] = -0.5f * yp;
    dNdeta[0] = -0.5f * xm;
    dNdeta[1] = -0.5f * xp;
    dNdeta[2] = 0.5f * xp;
    dNdeta[3] = 0.5f * xm;
}

__host__ __device__ void quad8Shape(float xi, float eta, float* N, float* dNdxi, float* dNdeta) {
    float x = xi;
    float e = eta;
    float xm = 1.f - x;
    float xp = 1.f + x;
    float em = 1.f - e;
    float ep = 1.f + e;
    N[0] = 0.25f * xm * em * (-x - e - 1.f);
    N[1] = 0.25f * xp * em * (x - e - 1.f);
    N[2] = 0.25f * xp * ep * (x + e - 1.f);
    N[3] = 0.25f * xm * ep * (-x + e - 1.f);
    N[4] = 0.5f * (1.f - x * x) * em;
    N[5] = 0.5f * xp * (1.f - e * e);
    N[6] = 0.5f * (1.f - x * x) * ep;
    N[7] = 0.5f * xm * (1.f - e * e);
    float dNdx[8];
    float dNde[8];
    dNdx[0] = 0.25f * em * (2.f * x + e);
    dNdx[1] = 0.25f * em * (2.f * x - e);
    dNdx[2] = 0.25f * ep * (2.f * x + e);
    dNdx[3] = 0.25f * ep * (2.f * x - e);
    dNdx[4] = -x * em;
    dNdx[5] = 0.5f * (1.f - e * e);
    dNdx[6] = -x * ep;
    dNdx[7] = -0.5f * (1.f - e * e);
    dNde[0] = 0.25f * xm * (x + 2.f * e);
    dNde[1] = 0.25f * xp * (-x + 2.f * e);
    dNde[2] = 0.25f * xp * (x + 2.f * e);
    dNde[3] = 0.25f * xm * (-x + 2.f * e);
    dNde[4] = -0.5f * (1.f - x * x);
    dNde[5] = -e * xp;
    dNde[6] = 0.5f * (1.f - x * x);
    dNde[7] = -e * xm;
    for (int i = 0; i < 8; ++i) {
        dNdxi[i] = dNdx[i];
        dNdeta[i] = dNde[i];
    }
}

__host__ __device__ void planeJacobian(int num_nodes, const float* dNdxi, const float* dNdeta, const float* node_xyz,
                                       float Jp[2][2], float& det2) {
    float dx_dxi = 0.f, dx_deta = 0.f, dy_dxi = 0.f, dy_deta = 0.f;
    for (int a = 0; a < num_nodes; ++a) {
        float x = node_xyz[a * 3 + 0];
        float y = node_xyz[a * 3 + 1];
        dx_dxi += dNdxi[a] * x;
        dx_deta += dNdeta[a] * x;
        dy_dxi += dNdxi[a] * y;
        dy_deta += dNdeta[a] * y;
    }
    Jp[0][0] = dx_dxi;
    Jp[0][1] = dx_deta;
    Jp[1][0] = dy_dxi;
    Jp[1][1] = dy_deta;
    det2 = Jp[0][0] * Jp[1][1] - Jp[0][1] * Jp[1][0];
}

__host__ __device__ void inv2(const float J[2][2], float inv[2][2], float det) {
    float id = 1.f / det;
    inv[0][0] = J[1][1] * id;
    inv[0][1] = -J[0][1] * id;
    inv[1][0] = -J[1][0] * id;
    inv[1][1] = J[0][0] * id;
}

__host__ __device__ void dNdx_plane(int num_nodes, const float* dNdxi, const float* dNdeta, const float invJp[2][2],
                                    float* dNdx, float* dNdy) {
    for (int a = 0; a < num_nodes; ++a) {
        float gx = dNdxi[a];
        float gy = dNdeta[a];
        dNdx[a] = invJp[0][0] * gx + invJp[0][1] * gy;
        dNdy[a] = invJp[1][0] * gx + invJp[1][1] * gy;
    }
}

__host__ __device__ void fillDmDbDs(const ShellMaterialProps& mat, float Dm[3][3], float Db[3][3], float Ds[2][2]) {
    float E = mat.E;
    float nu = mat.nu;
    float t = mat.thickness;
    float G = E / (2.f * (1.f + nu));
    float fac_m = E * t / (1.f - nu * nu);
    float fac_b = E * t * t * t / (12.f * (1.f - nu * nu));
    Dm[0][0] = fac_m;
    Dm[0][1] = fac_m * nu;
    Dm[0][2] = 0.f;
    Dm[1][0] = fac_m * nu;
    Dm[1][1] = fac_m;
    Dm[1][2] = 0.f;
    Dm[2][0] = 0.f;
    Dm[2][1] = 0.f;
    Dm[2][2] = fac_m * 0.5f * (1.f - nu);
    Db[0][0] = fac_b;
    Db[0][1] = fac_b * nu;
    Db[0][2] = 0.f;
    Db[1][0] = fac_b * nu;
    Db[1][1] = fac_b;
    Db[1][2] = 0.f;
    Db[2][0] = 0.f;
    Db[2][1] = 0.f;
    Db[2][2] = fac_b * 0.5f * (1.f - nu);
    float ks = mat.k_shear;
    Ds[0][0] = ks * G * t;
    Ds[0][1] = 0.f;
    Ds[1][0] = 0.f;
    Ds[1][1] = ks * G * t;
}

__host__ __device__ void accumKB(int num_nodes, const float* dNdx, const float* dNdy, const float D[3][3], float w_detJ,
                                 float* K, int ld) {
    float Bm[3 * kMaxDof];
    int ndof = num_nodes * 5;
    for (int i = 0; i < 3 * ndof; ++i) {
        Bm[i] = 0.f;
    }
    for (int a = 0; a < num_nodes; ++a) {
        int o = a * 5;
        Bm[0 * ndof + o + 0] = dNdx[a];
        Bm[1 * ndof + o + 1] = dNdy[a];
        Bm[2 * ndof + o + 0] = dNdy[a];
        Bm[2 * ndof + o + 1] = dNdx[a];
    }
    for (int i = 0; i < ndof; ++i) {
        for (int j = i; j < ndof; ++j) {
            float sum = 0.f;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    float br = Bm[r * ndof + i];
                    float bc = Bm[c * ndof + j];
                    sum += br * D[r][c] * bc;
                }
            }
            K[i * ld + j] += sum * w_detJ;
            if (i != j) {
                K[j * ld + i] += sum * w_detJ;
            }
        }
    }
    float Bb[3 * kMaxDof];
    for (int i = 0; i < 3 * ndof; ++i) {
        Bb[i] = 0.f;
    }
    for (int a = 0; a < num_nodes; ++a) {
        int o = a * 5;
        Bb[0 * ndof + o + 3] = dNdx[a];
        Bb[1 * ndof + o + 4] = dNdy[a];
        Bb[2 * ndof + o + 3] = dNdy[a];
        Bb[2 * ndof + o + 4] = dNdx[a];
    }
    for (int i = 0; i < ndof; ++i) {
        for (int j = i; j < ndof; ++j) {
            float sum = 0.f;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    float br = Bb[r * ndof + i];
                    float bc = Bb[c * ndof + j];
                    sum += br * D[r][c] * bc;
                }
            }
            K[i * ld + j] += sum * w_detJ;
            if (i != j) {
                K[j * ld + i] += sum * w_detJ;
            }
        }
    }
}

__host__ __device__ void accumKs(int num_nodes, const float* dNdx, const float* dNdy, const float* N, const float Ds[2][2],
                                 float w_detJ, float* K, int ld) {
    int ndof = num_nodes * 5;
    float Bs[2 * kMaxDof];
    for (int i = 0; i < 2 * ndof; ++i) {
        Bs[i] = 0.f;
    }
    for (int a = 0; a < num_nodes; ++a) {
        int o = a * 5;
        Bs[0 * ndof + o + 2] = dNdx[a];
        Bs[0 * ndof + o + 3] = -N[a];
        Bs[1 * ndof + o + 2] = dNdy[a];
        Bs[1 * ndof + o + 4] = -N[a];
    }
    for (int i = 0; i < ndof; ++i) {
        for (int j = i; j < ndof; ++j) {
            float sum = 0.f;
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    float br = Bs[r * ndof + i];
                    float bc = Bs[c * ndof + j];
                    sum += br * Ds[r][c] * bc;
                }
            }
            K[i * ld + j] += sum * w_detJ;
            if (i != j) {
                K[j * ld + i] += sum * w_detJ;
            }
        }
    }
}

__host__ __device__ void shellGauss1D(int n, float* pts, float* w) {
    if (n == 1) {
        pts[0] = 0.f;
        w[0] = 2.f;
    } else if (n == 3) {
        pts[0] = -0.774596669241483f;
        pts[1] = 0.f;
        pts[2] = 0.774596669241483f;
        w[0] = w[2] = 5.f / 9.f;
        w[1] = 8.f / 9.f;
    } else {
        pts[0] = -0.577350269189626f;
        pts[1] = 0.577350269189626f;
        w[0] = w[1] = 1.f;
    }
}

} // namespace

__host__ __device__ int shellNodesPerElement(ShellElementType t) {
    switch (t) {
    case ShellElementType::TRIA3:
        return 3;
    case ShellElementType::QUAD4:
        return 4;
    case ShellElementType::QUAD8:
        return 8;
    default:
        return 4;
    }
}

__host__ __device__ int shellDofCount(ShellElementType t) {
    return shellNodesPerElement(t) * kShellDofPerNode;
}

__host__ void shellQuad4LocalCoords(float xi, float eta, float* N, float* dNdxi, float* dNdeta) {
    quad4Shape(xi, eta, N, dNdxi, dNdeta);
}

__host__ void shellTria3LocalCoords(float xi, float eta, float* N, float* dNdxi, float* dNdeta) {
    float z = 1.f - xi - eta;
    N[0] = z;
    N[1] = xi;
    N[2] = eta;
    dNdxi[0] = -1.f;
    dNdxi[1] = 1.f;
    dNdxi[2] = 0.f;
    dNdeta[0] = -1.f;
    dNdeta[1] = 0.f;
    dNdeta[2] = 1.f;
}

__host__ void shellQuad8LocalCoords(float xi, float eta, float* N, float* dNdxi, float* dNdeta) {
    quad8Shape(xi, eta, N, dNdxi, dNdeta);
}

__host__ void shellJacobianQuad4(const float* node_xyz, const float* dNdxi, const float* dNdeta, int num_nodes,
                                 float& detJ, float J[3][3], float invJ[3][3]) {
    (void)J;
    (void)invJ;
    float Jp[2][2];
    planeJacobian(num_nodes, dNdxi, dNdeta, node_xyz, Jp, detJ);
}

__host__ void shellBMatrixMindlin(const float* dNdx, const float* dNdy, const float* N, int num_nodes, float zeta,
                                  float t, float B[6][32]) {
    (void)zeta;
    (void)t;
    (void)N;
    int ndof = num_nodes * 5;
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 32; ++c) {
            B[r][c] = 0.f;
        }
    }
    for (int a = 0; a < num_nodes; ++a) {
        int o = a * 5;
        B[0][o + 0] = dNdx[a];
        B[1][o + 1] = dNdy[a];
        B[2][o + 0] = dNdy[a];
        B[2][o + 1] = dNdx[a];
        B[3][o + 3] = dNdx[a];
        B[4][o + 4] = dNdy[a];
        B[5][o + 3] = dNdy[a];
        B[5][o + 4] = dNdx[a];
    }
    (void)ndof;
}

__host__ void multiplyBtDB_Shell(const float B[6][32], const float D[6][6], int ncols, float Kpart[32][32]) {
    float DB[6][32];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < ncols; ++j) {
            float s = 0.f;
            for (int k = 0; k < 6; ++k) {
                s += D[i][k] * B[k][j];
            }
            DB[i][j] = s;
        }
    }
    for (int i = 0; i < ncols; ++i) {
        for (int j = 0; j < ncols; ++j) {
            float s = 0.f;
            for (int k = 0; k < 6; ++k) {
                s += B[k][i] * DB[k][j];
            }
            Kpart[i][j] = s;
        }
    }
}

__host__ void shellElasticDMatrix(const ShellMaterialProps& mat, float D[6][6]) {
    float Dm[3][3], Db[3][3], Ds[2][2];
    fillDmDbDs(mat, Dm, Db, Ds);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            D[i][j] = 0.f;
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            D[i][j] = Dm[i][j];
            D[i + 3][j + 3] = Db[i][j];
        }
    }
    (void)Ds;
}

__host__ __device__ void assembleShellStiffnessQuad4Core(const float* node_xyz4, const ShellMaterialProps& mat,
                                                       float* K_out, int bending_gp, int thickness_gp,
                                                       bool selective_shear) {
    (void)thickness_gp;
    int nn = 4;
    int ndof = nn * 5;
    int ld = ndof;
    for (int i = 0; i < ndof * ndof; ++i) {
        K_out[i] = 0.f;
    }
    float Dm[3][3], Db[3][3], Ds[2][2];
    fillDmDbDs(mat, Dm, Db, Ds);
    float gp1[5], gw1[5];
    shellGauss1D(bending_gp == 3 ? 3 : 2, gp1, gw1);
    int n1 = (bending_gp == 3) ? 3 : 2;
    for (int i = 0; i < n1; ++i) {
        for (int j = 0; j < n1; ++j) {
            float xi = gp1[i];
            float eta = gp1[j];
            float wij = gw1[i] * gw1[j];
            float N[8], dNdxi[8], dNdeta[8];
            quad4Shape(xi, eta, N, dNdxi, dNdeta);
            float Jp[2][2];
            float det2;
            planeJacobian(nn, dNdxi, dNdeta, node_xyz4, Jp, det2);
            float invJp[2][2];
            inv2(Jp, invJp, det2);
            float dNdx[8], dNdy[8];
            dNdx_plane(nn, dNdxi, dNdeta, invJp, dNdx, dNdy);
            float w_det = wij * fabsf(det2);
            accumKB(nn, dNdx, dNdy, Dm, w_det, K_out, ld);
            accumKB(nn, dNdx, dNdy, Db, w_det, K_out, ld);
        }
    }
    if (selective_shear) {
        float xi = 0.f, eta = 0.f;
        float N[8], dNdxi[8], dNdeta[8];
        quad4Shape(xi, eta, N, dNdxi, dNdeta);
        float Jp[2][2];
        float det2;
        planeJacobian(nn, dNdxi, dNdeta, node_xyz4, Jp, det2);
        float invJp[2][2];
        inv2(Jp, invJp, det2);
        float dNdx[8], dNdy[8];
        dNdx_plane(nn, dNdxi, dNdeta, invJp, dNdx, dNdy);
        float w_det = 4.f * fabsf(det2);
        accumKs(nn, dNdx, dNdy, N, Ds, w_det, K_out, ld);
    } else {
        for (int i = 0; i < n1; ++i) {
            for (int j = 0; j < n1; ++j) {
                float xi = gp1[i];
                float eta = gp1[j];
                float wij = gw1[i] * gw1[j];
                float N[8], dNdxi[8], dNdeta[8];
                quad4Shape(xi, eta, N, dNdxi, dNdeta);
                float Jp[2][2];
                float det2;
                planeJacobian(nn, dNdxi, dNdeta, node_xyz4, Jp, det2);
                float invJp[2][2];
                inv2(Jp, invJp, det2);
                float dNdx[8], dNdy[8];
                dNdx_plane(nn, dNdxi, dNdeta, invJp, dNdx, dNdy);
                float w_det = wij * fabsf(det2);
                accumKs(nn, dNdx, dNdy, N, Ds, w_det, K_out, ld);
            }
        }
    }
}

__host__ void assembleShellStiffnessQuad4Host(const float* node_xyz4, const ShellMaterialProps& mat, float* K_out,
                                              int bending_gp, int thickness_gp, bool selective_shear) {
    assembleShellStiffnessQuad4Core(node_xyz4, mat, K_out, bending_gp, thickness_gp, selective_shear);
}

__host__ void assembleShellMassQuad4Host(const float* node_xyz4, const ShellMaterialProps& mat, float* M_out,
                                         int thickness_gp) {
    int nn = 4;
    int ndof = nn * 5;
    for (int i = 0; i < ndof * ndof; ++i) {
        M_out[i] = 0.f;
    }
    float rho = mat.rho;
    float t = mat.thickness;
    float gpz[5], gwz[5];
    int nz = (thickness_gp >= 5) ? 3 : 3;
    shellGauss1D(3, gpz, gwz);
    (void)nz;
    float gp1[5], gw1[5];
    shellGauss1D(2, gp1, gw1);
    int n1 = 2;
    for (int i = 0; i < n1; ++i) {
        for (int j = 0; j < n1; ++j) {
            float xi = gp1[i];
            float eta = gp1[j];
            float wij = gw1[i] * gw1[j];
            float N[8], dNdxi[8], dNdeta[8];
            quad4Shape(xi, eta, N, dNdxi, dNdeta);
            float Jp[2][2];
            float det2;
            planeJacobian(nn, dNdxi, dNdeta, node_xyz4, Jp, det2);
            float w_det = wij * fabsf(det2);
            for (int iz = 0; iz < 3; ++iz) {
                float wz = gwz[iz];
                float coeff = rho * w_det * wz * t * 0.5f;
                for (int a = 0; a < nn; ++a) {
                    for (int b = 0; b < nn; ++b) {
                        float mab = coeff * N[a] * N[b];
                        for (int d = 0; d < 5; ++d) {
                            int ia = a * 5 + d;
                            int ib = b * 5 + d;
                            M_out[ia * ndof + ib] += mab;
                        }
                    }
                }
            }
        }
    }
}

__host__ void shellPressureLoadQuad4Host(const float* node_xyz4, float pressure, float* F_out) {
    int nn = 4;
    int ndof = nn * 5;
    for (int i = 0; i < ndof; ++i) {
        F_out[i] = 0.f;
    }
    float gp1[5], gw1[5];
    shellGauss1D(2, gp1, gw1);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            float xi = gp1[i];
            float eta = gp1[j];
            float wij = gw1[i] * gw1[j];
            float N[8], dNdxi[8], dNdeta[8];
            quad4Shape(xi, eta, N, dNdxi, dNdeta);
            float Jp[2][2];
            float det2;
            planeJacobian(nn, dNdxi, dNdeta, node_xyz4, Jp, det2);
            float w = pressure * wij * fabsf(det2);
            for (int a = 0; a < nn; ++a) {
                F_out[a * 5 + 2] += N[a] * w;
            }
        }
    }
}

__host__ void shellGravityLoadQuad4Host(const float* node_xyz4, const ShellMaterialProps& mat, const float g[3],
                                        float* F_out) {
    int nn = 4;
    int ndof = nn * 5;
    for (int i = 0; i < ndof; ++i) {
        F_out[i] = 0.f;
    }
    float rho = mat.rho;
    float t = mat.thickness;
    float gp1[5], gw1[5];
    shellGauss1D(2, gp1, gw1);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            float xi = gp1[i];
            float eta = gp1[j];
            float wij = gw1[i] * gw1[j];
            float N[8], dNdxi[8], dNdeta[8];
            quad4Shape(xi, eta, N, dNdxi, dNdeta);
            float Jp[2][2];
            float det2;
            planeJacobian(nn, dNdxi, dNdeta, node_xyz4, Jp, det2);
            float wvol = rho * t * wij * fabsf(det2);
            for (int a = 0; a < nn; ++a) {
                F_out[a * 5 + 0] += N[a] * wvol * g[0];
                F_out[a * 5 + 1] += N[a] * wvol * g[1];
                F_out[a * 5 + 2] += N[a] * wvol * g[2];
            }
        }
    }
}

__host__ void shellRecoverStressQuad4Host(const float* node_xyz4, const ShellMaterialProps& mat,
                                          const float* elem_disp20, float sigma_top[6], float sigma_bot[6]) {
    float xi = 0.f, eta = 0.f;
    float N[8], dNdxi[8], dNdeta[8];
    quad4Shape(xi, eta, N, dNdxi, dNdeta);
    int nn = 4;
    float Jp[2][2];
    float det2;
    planeJacobian(nn, dNdxi, dNdeta, node_xyz4, Jp, det2);
    float invJp[2][2];
    inv2(Jp, invJp, det2);
    float dNdx[8], dNdy[8];
    dNdx_plane(nn, dNdxi, dNdeta, invJp, dNdx, dNdy);
    float eps_m[3]{0.f, 0.f, 0.f};
    float kap[3]{0.f, 0.f, 0.f};
    for (int a = 0; a < nn; ++a) {
        int o = a * 5;
        float tx = elem_disp20[o + 3];
        float ty = elem_disp20[o + 4];
        eps_m[0] += dNdx[a] * elem_disp20[o + 0];
        eps_m[1] += dNdy[a] * elem_disp20[o + 1];
        eps_m[2] += dNdy[a] * elem_disp20[o + 0] + dNdx[a] * elem_disp20[o + 1];
        kap[0] += dNdx[a] * tx;
        kap[1] += dNdy[a] * ty;
        kap[2] += dNdy[a] * tx + dNdx[a] * ty;
    }
    float E = mat.E;
    float nu = mat.nu;
    float thk = mat.thickness;
    float fac = E / (1.f - nu * nu);
    auto planeStress = [&](const float em[3], float sg[3]) {
        sg[0] = fac * (em[0] + nu * em[1]);
        sg[1] = fac * (nu * em[0] + em[1]);
        sg[2] = fac * 0.5f * (1.f - nu) * em[2];
    };
    float zm = 0.5f * thk;
    float em_top[3] = {eps_m[0] - zm * kap[0], eps_m[1] - zm * kap[1], eps_m[2] - zm * kap[2]};
    float em_bot[3] = {eps_m[0] + zm * kap[0], eps_m[1] + zm * kap[1], eps_m[2] + zm * kap[2]};
    float sm[3], sb[3];
    planeStress(em_top, sm);
    planeStress(em_bot, sb);
    for (int k = 0; k < 3; ++k) {
        sigma_top[k] = sm[k];
        sigma_bot[k] = sb[k];
    }
    float gxz = 0.f, gyz = 0.f;
    for (int a = 0; a < nn; ++a) {
        int o = a * 5;
        float w = elem_disp20[o + 2];
        gxz += dNdx[a] * w - N[a] * elem_disp20[o + 3];
        gyz += dNdy[a] * w - N[a] * elem_disp20[o + 4];
    }
    float G = E / (2.f * (1.f + nu));
    float tau_xz = mat.k_shear * G * gxz;
    float tau_yz = mat.k_shear * G * gyz;
    sigma_top[3] = sigma_bot[3] = tau_xz;
    sigma_top[4] = sigma_bot[4] = tau_yz;
    sigma_top[5] = sigma_bot[5] = 0.f;
    (void)tau_yz;
}

__global__ void computeShellStiffness(const float* node_coords, const int* elem_conn, const int* elem_types,
                                      const ShellMaterialProps* mat_props, float* elem_K, int nElements,
                                      int bending_gp, int thickness_gp, int selective_shear) {
    int eid = blockIdx.x * blockDim.x + threadIdx.x;
    if (eid >= nElements) {
        return;
    }
    ShellElementType st = static_cast<ShellElementType>(elem_types[eid]);
    int nn = shellNodesPerElement(st);
    if (nn != 4) {
        return;
    }
    float node_xyz[4 * 3];
    for (int a = 0; a < nn; ++a) {
        int nid = elem_conn[eid * nn + a];
        node_xyz[a * 3 + 0] = node_coords[nid * 3 + 0];
        node_xyz[a * 3 + 1] = node_coords[nid * 3 + 1];
        node_xyz[a * 3 + 2] = node_coords[nid * 3 + 2];
    }
    ShellMaterialProps mat = mat_props[eid];
    int ndof = nn * 5;
    float* Kloc = elem_K + eid * ndof * ndof;
    assembleShellStiffnessQuad4Core(node_xyz, mat, Kloc, bending_gp, thickness_gp, selective_shear != 0);
    (void)st;
}

} // namespace webaster::gpu
