#include "jacobian.h"

#include <cmath>

namespace webaster::gpu {

__device__ void computeJacobian3D(const float nodeCoords[3][kJacobianMaxNodes], const float dNdxi[][3], int nNodes,
                                  float J[3][3]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float s = 0.f;
            for (int a = 0; a < nNodes; ++a) {
                s += nodeCoords[i][a] * dNdxi[a][j];
            }
            J[i][j] = s;
        }
    }
}

__device__ void computeJacobian2D(const float nodeCoords[3][kJacobianMaxNodes], const float dNdxi[][3], int nNodes,
                                  float J[3][2], float normal[3]) {
    float txi[3] = {0.f, 0.f, 0.f};
    float teta[3] = {0.f, 0.f, 0.f};
    for (int i = 0; i < 3; ++i) {
        for (int a = 0; a < nNodes; ++a) {
            txi[i] += nodeCoords[i][a] * dNdxi[a][0];
            teta[i] += nodeCoords[i][a] * dNdxi[a][1];
        }
        J[i][0] = txi[i];
        J[i][1] = teta[i];
    }
    float cx = txi[1] * teta[2] - txi[2] * teta[1];
    float cy = txi[2] * teta[0] - txi[0] * teta[2];
    float cz = txi[0] * teta[1] - txi[1] * teta[0];
    float len = sqrtf(cx * cx + cy * cy + cz * cz);
    if (len > 1e-20f) {
        float invl = 1.f / len;
        normal[0] = cx * invl;
        normal[1] = cy * invl;
        normal[2] = cz * invl;
    } else {
        normal[0] = 0.f;
        normal[1] = 0.f;
        normal[2] = 1.f;
    }
}

__device__ float invertJacobian3D(const float J[3][3], float Jinv[3][3]) {
    float det = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
                J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
    if (det == 0.f) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                Jinv[i][j] = 0.f;
            }
        }
        return 0.f;
    }
    float invdet = 1.f / det;
    Jinv[0][0] = (J[1][1] * J[2][2] - J[1][2] * J[2][1]) * invdet;
    Jinv[0][1] = (J[0][2] * J[2][1] - J[0][1] * J[2][2]) * invdet;
    Jinv[0][2] = (J[0][1] * J[1][2] - J[0][2] * J[1][1]) * invdet;
    Jinv[1][0] = (J[1][2] * J[2][0] - J[1][0] * J[2][2]) * invdet;
    Jinv[1][1] = (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * invdet;
    Jinv[1][2] = (J[0][2] * J[1][0] - J[0][0] * J[1][2]) * invdet;
    Jinv[2][0] = (J[1][0] * J[2][1] - J[1][1] * J[2][0]) * invdet;
    Jinv[2][1] = (J[0][1] * J[2][0] - J[0][0] * J[2][1]) * invdet;
    Jinv[2][2] = (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * invdet;
    return det;
}

__device__ float invertJacobian2D_plane(const float J2[2][2], float Jinv2[2][2]) {
    float det = J2[0][0] * J2[1][1] - J2[0][1] * J2[1][0];
    if (det == 0.f) {
        Jinv2[0][0] = Jinv2[0][1] = Jinv2[1][0] = Jinv2[1][1] = 0.f;
        return 0.f;
    }
    float invdet = 1.f / det;
    Jinv2[0][0] = J2[1][1] * invdet;
    Jinv2[0][1] = -J2[0][1] * invdet;
    Jinv2[1][0] = -J2[1][0] * invdet;
    Jinv2[1][1] = J2[0][0] * invdet;
    return det;
}

__device__ void mapGradients(const float Jinv[3][3], const float dNdxi[][3], float dNdx[][3], int nNodes, int ndim) {
    for (int a = 0; a < nNodes; ++a) {
        for (int i = 0; i < ndim; ++i) {
            float s = 0.f;
            for (int j = 0; j < ndim; ++j) {
                s += Jinv[j][i] * dNdxi[a][j];
            }
            dNdx[a][i] = s;
        }
        for (int i = ndim; i < 3; ++i) {
            dNdx[a][i] = 0.f;
        }
    }
}

} // namespace webaster::gpu
