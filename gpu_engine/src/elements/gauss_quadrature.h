/**
 * Gauss quadrature on reference parent domains (MFEM-style tensor products and
 * classical simplex rules). Tetrahedra of order >= 4 use a tensor construction
 * in volume coordinates as a high-order fallback.
 */

#pragma once

#include "shape_functions.h"

#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <stdexcept>

namespace webaster::gpu {

struct GaussRule {
    static constexpr int kMaxPoints = 125;
    float xi[kMaxPoints]{};
    float eta[kMaxPoints]{};
    float zeta[kMaxPoints]{};
    float w[kMaxPoints]{};
    int nPoints{0};
};

namespace detail {

inline int tensor_1d_gauss(int order, float* pts, float* weights) {
    switch (order) {
    case 1:
        pts[0] = 0.f;
        weights[0] = 2.f;
        return 1;
    case 2:
        pts[0] = -0.577350269189626f;
        pts[1] = 0.577350269189626f;
        weights[0] = weights[1] = 1.f;
        return 2;
    case 3:
        pts[0] = -0.774596669241483f;
        pts[1] = 0.f;
        pts[2] = 0.774596669241483f;
        weights[0] = weights[2] = 5.f / 9.f;
        weights[1] = 8.f / 9.f;
        return 3;
    case 4: {
        const float a = 0.339981043584856f;
        const float b = 0.861136311594053f;
        pts[0] = -b;
        pts[1] = -a;
        pts[2] = a;
        pts[3] = b;
        float w0 = 0.652145154862546f;
        float w1 = 0.347854845137454f;
        weights[0] = weights[3] = w1;
        weights[1] = weights[2] = w0;
        return 4;
    }
    case 5: {
        const float a = 0.538469310105683f;
        const float b = 0.906179845938664f;
        pts[0] = -b;
        pts[1] = -a;
        pts[2] = 0.f;
        pts[3] = a;
        pts[4] = b;
        weights[0] = weights[4] = 0.236926885056189f;
        weights[1] = weights[3] = 0.478628670499366f;
        weights[2] = 0.568888888888889f;
        return 5;
    }
    default:
        throw std::invalid_argument("Gauss 1D order must be 1..5");
    }
}

inline void tria_rule_reference(int order, GaussRule& rule) {
    if (order == 1) {
        rule.nPoints = 1;
        rule.xi[0] = 1.f / 3.f;
        rule.eta[0] = 1.f / 3.f;
        rule.w[0] = 0.5f;
        return;
    }
    if (order == 2) {
        const float a = 1.f / 6.f;
        const float b = 2.f / 3.f;
        rule.nPoints = 3;
        rule.xi[0] = a;
        rule.eta[0] = a;
        rule.xi[1] = b;
        rule.eta[1] = a;
        rule.xi[2] = a;
        rule.eta[2] = b;
        rule.w[0] = rule.w[1] = rule.w[2] = 1.f / 6.f;
        return;
    }
    if (order == 3) {
        rule.nPoints = 4;
        rule.xi[0] = rule.eta[0] = 1.f / 3.f;
        rule.w[0] = -9.f / 32.f;
        const float a = 0.2f;
        const float b = 0.6f;
        rule.xi[1] = a;
        rule.eta[1] = a;
        rule.xi[2] = b;
        rule.eta[2] = a;
        rule.xi[3] = a;
        rule.eta[3] = b;
        rule.w[1] = rule.w[2] = rule.w[3] = 25.f / 96.f;
        return;
    }
    if (order == 4) {
        const float a1 = 0.091576213509770743460f;
        const float b1 = 1.f - 2.f * a1;
        const float a2 = 0.44594849091596488632f;
        const float b2 = 1.f - 2.f * a2;
        rule.nPoints = 6;
        rule.xi[0] = a1;
        rule.eta[0] = a1;
        rule.xi[1] = a1;
        rule.eta[1] = b1;
        rule.xi[2] = b1;
        rule.eta[2] = a1;
        rule.xi[3] = a2;
        rule.eta[3] = a2;
        rule.xi[4] = a2;
        rule.eta[4] = b2;
        rule.xi[5] = b2;
        rule.eta[5] = a2;
        float w0 = 0.054975871827660933819f;
        float w1 = 0.11169079483900573285f;
        rule.w[0] = rule.w[1] = rule.w[2] = w0;
        rule.w[3] = rule.w[4] = rule.w[5] = w1;
        return;
    }
    if (order == 5) {
        rule.nPoints = 7;
        rule.xi[0] = rule.eta[0] = 1.f / 3.f;
        rule.w[0] = 0.1125f;
        const float a = 0.10128650732345633880f;
        const float b = 0.47014206410511508977f;
        const float w1 = 0.062969590272413576298f;
        const float w2 = 0.066197076394253090369f;
        rule.xi[1] = a;
        rule.eta[1] = a;
        rule.xi[2] = b;
        rule.eta[2] = a;
        rule.xi[3] = a;
        rule.eta[3] = b;
        rule.w[1] = rule.w[2] = rule.w[3] = w1;
        rule.xi[4] = b;
        rule.eta[4] = b;
        rule.xi[5] = b;
        rule.eta[5] = a;
        rule.xi[6] = a;
        rule.eta[6] = b;
        rule.w[4] = rule.w[5] = rule.w[6] = w2;
        return;
    }
    float gp[5], gw[5];
    int ng = tensor_1d_gauss(std::min(order, 5), gp, gw);
    rule.nPoints = ng * ng;
    int p = 0;
    for (int i = 0; i < ng; ++i) {
        for (int j = 0; j < ng; ++j) {
            float u = 0.5f * (1.f + gp[i]);
            float v = 0.5f * (1.f + gp[j]) * (1.f - u);
            rule.xi[p] = u;
            rule.eta[p] = v;
            rule.w[p] = 0.5f * gw[i] * gw[j] * (1.f - u);
            rule.zeta[p] = 0.f;
            ++p;
        }
    }
}

inline void tetra_rule_reference(int order, GaussRule& rule) {
    if (order == 1) {
        rule.nPoints = 1;
        rule.xi[0] = 0.25f;
        rule.eta[0] = 0.25f;
        rule.zeta[0] = 0.25f;
        rule.w[0] = 1.f / 6.f;
        return;
    }
    if (order == 2) {
        const float a = (5.f - std::sqrt(5.f)) / 20.f;
        const float b = (5.f + 3.f * std::sqrt(5.f)) / 20.f;
        rule.nPoints = 4;
        rule.xi[0] = a;
        rule.eta[0] = a;
        rule.zeta[0] = a;
        rule.xi[1] = b;
        rule.eta[1] = a;
        rule.zeta[1] = a;
        rule.xi[2] = a;
        rule.eta[2] = b;
        rule.zeta[2] = a;
        rule.xi[3] = a;
        rule.eta[3] = a;
        rule.zeta[3] = b;
        float ww = 1.f / 24.f;
        rule.w[0] = rule.w[1] = rule.w[2] = rule.w[3] = ww;
        return;
    }
    if (order == 3) {
        rule.nPoints = 5;
        rule.xi[0] = rule.eta[0] = rule.zeta[0] = 0.25f;
        rule.w[0] = -2.f / 15.f;
        const float a = (1.f - 0.5f) / 3.f;
        const float b = 0.5f;
        rule.xi[1] = a;
        rule.eta[1] = a;
        rule.zeta[1] = b;
        rule.xi[2] = a;
        rule.eta[2] = b;
        rule.zeta[2] = a;
        rule.xi[3] = b;
        rule.eta[3] = a;
        rule.zeta[3] = a;
        rule.xi[4] = a;
        rule.eta[4] = b;
        rule.zeta[4] = b;
        for (int i = 1; i < 5; ++i) {
            rule.w[i] = 0.075f;
        }
        return;
    }
    float gp[5], gw[5];
    int ng = tensor_1d_gauss(std::min(order, 5), gp, gw);
    rule.nPoints = ng * ng * ng;
    int p = 0;
    for (int i = 0; i < ng; ++i) {
        for (int j = 0; j < ng; ++j) {
            for (int k = 0; k < ng; ++k) {
                float u = 0.5f * (1.f + gp[i]);
                float v = 0.5f * (1.f + gp[j]) * (1.f - u);
                float w = 0.5f * (1.f + gp[k]) * (1.f - u - v);
                rule.xi[p] = u;
                rule.eta[p] = v;
                rule.zeta[p] = w;
                rule.w[p] = gw[i] * gw[j] * gw[k] * (1.f - u) * (1.f - u - v) / 8.f;
                ++p;
            }
        }
    }
}

} // namespace detail

namespace detail_device {

__device__ __forceinline__ int tensor_1d_gauss_d(int order, float* pts, float* weights) {
    switch (order) {
    case 1:
        pts[0] = 0.f;
        weights[0] = 2.f;
        return 1;
    case 2:
        pts[0] = -0.577350269189626f;
        pts[1] = 0.577350269189626f;
        weights[0] = weights[1] = 1.f;
        return 2;
    case 3:
        pts[0] = -0.774596669241483f;
        pts[1] = 0.f;
        pts[2] = 0.774596669241483f;
        weights[0] = weights[2] = 5.f / 9.f;
        weights[1] = 8.f / 9.f;
        return 3;
    case 4: {
        const float a = 0.339981043584856f;
        const float b = 0.861136311594053f;
        pts[0] = -b;
        pts[1] = -a;
        pts[2] = a;
        pts[3] = b;
        float w0 = 0.652145154862546f;
        float w1 = 0.347854845137454f;
        weights[0] = weights[3] = w1;
        weights[1] = weights[2] = w0;
        return 4;
    }
    case 5: {
        const float a = 0.538469310105683f;
        const float b = 0.906179845938664f;
        pts[0] = -b;
        pts[1] = -a;
        pts[2] = 0.f;
        pts[3] = a;
        pts[4] = b;
        weights[0] = weights[4] = 0.236926885056189f;
        weights[1] = weights[3] = 0.478628670499366f;
        weights[2] = 0.568888888888889f;
        return 5;
    }
    default:
        pts[0] = 0.f;
        weights[0] = 2.f;
        return 1;
    }
}

__device__ __forceinline__ void tria_rule_d(int order, GaussRule& rule) {
    if (order == 1) {
        rule.nPoints = 1;
        rule.xi[0] = 1.f / 3.f;
        rule.eta[0] = 1.f / 3.f;
        rule.w[0] = 0.5f;
        return;
    }
    if (order == 2) {
        const float a = 1.f / 6.f;
        const float b = 2.f / 3.f;
        rule.nPoints = 3;
        rule.xi[0] = a;
        rule.eta[0] = a;
        rule.xi[1] = b;
        rule.eta[1] = a;
        rule.xi[2] = a;
        rule.eta[2] = b;
        rule.w[0] = rule.w[1] = rule.w[2] = 1.f / 6.f;
        return;
    }
    if (order == 3) {
        rule.nPoints = 4;
        rule.xi[0] = rule.eta[0] = 1.f / 3.f;
        rule.w[0] = -9.f / 32.f;
        const float a = 0.2f;
        const float b = 0.6f;
        rule.xi[1] = a;
        rule.eta[1] = a;
        rule.xi[2] = b;
        rule.eta[2] = a;
        rule.xi[3] = a;
        rule.eta[3] = b;
        rule.w[1] = rule.w[2] = rule.w[3] = 25.f / 96.f;
        return;
    }
    if (order == 4) {
        const float a1 = 0.091576213509770743460f;
        const float b1 = 1.f - 2.f * a1;
        const float a2 = 0.44594849091596488632f;
        const float b2 = 1.f - 2.f * a2;
        rule.nPoints = 6;
        rule.xi[0] = a1;
        rule.eta[0] = a1;
        rule.xi[1] = a1;
        rule.eta[1] = b1;
        rule.xi[2] = b1;
        rule.eta[2] = a1;
        rule.xi[3] = a2;
        rule.eta[3] = a2;
        rule.xi[4] = a2;
        rule.eta[4] = b2;
        rule.xi[5] = b2;
        rule.eta[5] = a2;
        float w0 = 0.054975871827660933819f;
        float w1 = 0.11169079483900573285f;
        rule.w[0] = rule.w[1] = rule.w[2] = w0;
        rule.w[3] = rule.w[4] = rule.w[5] = w1;
        return;
    }
    if (order == 5) {
        rule.nPoints = 7;
        rule.xi[0] = rule.eta[0] = 1.f / 3.f;
        rule.w[0] = 0.1125f;
        const float a = 0.10128650732345633880f;
        const float b = 0.47014206410511508977f;
        const float w1 = 0.062969590272413576298f;
        const float w2 = 0.066197076394253090369f;
        rule.xi[1] = a;
        rule.eta[1] = a;
        rule.xi[2] = b;
        rule.eta[2] = a;
        rule.xi[3] = a;
        rule.eta[3] = b;
        rule.w[1] = rule.w[2] = rule.w[3] = w1;
        rule.xi[4] = b;
        rule.eta[4] = b;
        rule.xi[5] = b;
        rule.eta[5] = a;
        rule.xi[6] = a;
        rule.eta[6] = b;
        rule.w[4] = rule.w[5] = rule.w[6] = w2;
        return;
    }
    float gp[5], gw[5];
    int o = order;
    if (o > 5) {
        o = 5;
    }
    if (o < 1) {
        o = 1;
    }
    int ng = tensor_1d_gauss_d(o, gp, gw);
    rule.nPoints = ng * ng;
    int p = 0;
    for (int i = 0; i < ng; ++i) {
        for (int j = 0; j < ng; ++j) {
            float u = 0.5f * (1.f + gp[i]);
            float v = 0.5f * (1.f + gp[j]) * (1.f - u);
            rule.xi[p] = u;
            rule.eta[p] = v;
            rule.w[p] = 0.5f * gw[i] * gw[j] * (1.f - u);
            rule.zeta[p] = 0.f;
            ++p;
        }
    }
}

__device__ __forceinline__ void tetra_rule_d(int order, GaussRule& rule) {
    if (order == 1) {
        rule.nPoints = 1;
        rule.xi[0] = 0.25f;
        rule.eta[0] = 0.25f;
        rule.zeta[0] = 0.25f;
        rule.w[0] = 1.f / 6.f;
        return;
    }
    if (order == 2) {
        const float a = (5.f - sqrtf(5.f)) / 20.f;
        const float b = (5.f + 3.f * sqrtf(5.f)) / 20.f;
        rule.nPoints = 4;
        rule.xi[0] = a;
        rule.eta[0] = a;
        rule.zeta[0] = a;
        rule.xi[1] = b;
        rule.eta[1] = a;
        rule.zeta[1] = a;
        rule.xi[2] = a;
        rule.eta[2] = b;
        rule.zeta[2] = a;
        rule.xi[3] = a;
        rule.eta[3] = a;
        rule.zeta[3] = b;
        float ww = 1.f / 24.f;
        rule.w[0] = rule.w[1] = rule.w[2] = rule.w[3] = ww;
        return;
    }
    if (order == 3) {
        rule.nPoints = 5;
        rule.xi[0] = rule.eta[0] = rule.zeta[0] = 0.25f;
        rule.w[0] = -2.f / 15.f;
        const float a = (1.f - 0.5f) / 3.f;
        const float b = 0.5f;
        rule.xi[1] = a;
        rule.eta[1] = a;
        rule.zeta[1] = b;
        rule.xi[2] = a;
        rule.eta[2] = b;
        rule.zeta[2] = a;
        rule.xi[3] = b;
        rule.eta[3] = a;
        rule.zeta[3] = a;
        rule.xi[4] = a;
        rule.eta[4] = b;
        rule.zeta[4] = b;
        for (int i = 1; i < 5; ++i) {
            rule.w[i] = 0.075f;
        }
        return;
    }
    float gp[5], gw[5];
    int o = order;
    if (o > 5) {
        o = 5;
    }
    if (o < 1) {
        o = 1;
    }
    int ng = tensor_1d_gauss_d(o, gp, gw);
    rule.nPoints = ng * ng * ng;
    int p = 0;
    for (int i = 0; i < ng; ++i) {
        for (int j = 0; j < ng; ++j) {
            for (int k = 0; k < ng; ++k) {
                float u = 0.5f * (1.f + gp[i]);
                float v = 0.5f * (1.f + gp[j]) * (1.f - u);
                float w = 0.5f * (1.f + gp[k]) * (1.f - u - v);
                rule.xi[p] = u;
                rule.eta[p] = v;
                rule.zeta[p] = w;
                rule.w[p] = gw[i] * gw[j] * gw[k] * (1.f - u) * (1.f - u - v) / 8.f;
                ++p;
            }
        }
    }
}

} // namespace detail_device

/** Device-side Gauss rule matching getGaussRule (order clamped to [1,5]). */
__device__ __forceinline__ void fillGaussRuleOnDevice(ElementType et, int order, GaussRule& rule) {
    int o = order;
    if (o < 1) {
        o = 1;
    }
    if (o > 5) {
        o = 5;
    }
    float gp[5], gw[5];
    int ng = detail_device::tensor_1d_gauss_d(o, gp, gw);
    rule.nPoints = 0;
    switch (et) {
    case ElementType::SEG2:
    case ElementType::SEG3:
        rule.nPoints = ng;
        for (int i = 0; i < ng; ++i) {
            rule.xi[i] = gp[i];
            rule.w[i] = gw[i];
        }
        return;
    case ElementType::TRIA3:
    case ElementType::TRIA6:
        detail_device::tria_rule_d(o, rule);
        for (int i = 0; i < rule.nPoints; ++i) {
            rule.zeta[i] = 0.f;
        }
        return;
    case ElementType::QUAD4:
    case ElementType::QUAD8:
    case ElementType::QUAD9:
        rule.nPoints = ng * ng;
        {
            int p = 0;
            for (int i = 0; i < ng; ++i) {
                for (int j = 0; j < ng; ++j) {
                    rule.xi[p] = gp[i];
                    rule.eta[p] = gp[j];
                    rule.w[p] = gw[i] * gw[j];
                    ++p;
                }
            }
        }
        return;
    case ElementType::TETRA4:
    case ElementType::TETRA10:
        detail_device::tetra_rule_d(o, rule);
        return;
    case ElementType::HEXA8:
    case ElementType::HEXA20:
        rule.nPoints = ng * ng * ng;
        {
            int p = 0;
            for (int i = 0; i < ng; ++i) {
                for (int j = 0; j < ng; ++j) {
                    for (int k = 0; k < ng; ++k) {
                        rule.xi[p] = gp[i];
                        rule.eta[p] = gp[j];
                        rule.zeta[p] = gp[k];
                        rule.w[p] = gw[i] * gw[j] * gw[k];
                        ++p;
                    }
                }
            }
        }
        return;
    case ElementType::PENTA6:
    case ElementType::PENTA15:
        rule.nPoints = ng * ng * ng;
        {
            int p = 0;
            for (int i = 0; i < ng; ++i) {
                for (int j = 0; j < ng; ++j) {
                    for (int k = 0; k < ng; ++k) {
                        float u = 0.5f * (1.f + gp[i]);
                        float v = 0.5f * (1.f + gp[j]) * u;
                        float w = 0.5f * (1.f + gp[k]);
                        rule.xi[p] = u;
                        rule.eta[p] = v;
                        rule.zeta[p] = w;
                        rule.w[p] = gw[i] * gw[j] * gw[k] * 0.125f * u;
                        ++p;
                    }
                }
            }
        }
        return;
    case ElementType::PYRA5:
    case ElementType::PYRA13:
        rule.nPoints = ng * ng * ng;
        {
            int p = 0;
            for (int i = 0; i < ng; ++i) {
                for (int j = 0; j < ng; ++j) {
                    for (int k = 0; k < ng; ++k) {
                        float u = gp[i];
                        float v = gp[j];
                        float t = 0.5f * (1.f + gp[k]);
                        rule.xi[p] = u * (1.f - t);
                        rule.eta[p] = v * (1.f - t);
                        rule.zeta[p] = t;
                        float jac = (1.f - t) * (1.f - t);
                        rule.w[p] = gw[i] * gw[j] * gw[k] * 0.5f * jac;
                        ++p;
                    }
                }
            }
        }
        return;
    default:
        rule.nPoints = 1;
        rule.xi[0] = rule.eta[0] = rule.zeta[0] = 0.f;
        rule.w[0] = 1.f;
        return;
    }
}

__host__ __device__ inline int getDefaultOrder(ElementType et) {
    switch (et) {
    case ElementType::SEG2:
    case ElementType::SEG3:
        return 3;
    case ElementType::TRIA3:
    case ElementType::TRIA6:
        return 3;
    case ElementType::QUAD4:
    case ElementType::QUAD8:
    case ElementType::QUAD9:
        return 2;
    case ElementType::TETRA4:
    case ElementType::TETRA10:
        return 3;
    case ElementType::HEXA8:
    case ElementType::HEXA20:
        return 2;
    case ElementType::PENTA6:
    case ElementType::PENTA15:
        return 3;
    case ElementType::PYRA5:
    case ElementType::PYRA13:
        return 3;
    default:
        return 2;
    }
}

inline GaussRule getGaussRule(ElementType et, int order) {
    if (order < 1 || order > 5) {
        throw std::invalid_argument("Gauss order must be in [1,5]");
    }
    GaussRule rule{};
    float gp[5], gw[5];
    int ng = detail::tensor_1d_gauss(order, gp, gw);

    switch (et) {
    case ElementType::SEG2:
    case ElementType::SEG3:
        rule.nPoints = ng;
        for (int i = 0; i < ng; ++i) {
            rule.xi[i] = gp[i];
            rule.w[i] = gw[i];
        }
        return rule;

    case ElementType::TRIA3:
    case ElementType::TRIA6:
        detail::tria_rule_reference(order, rule);
        for (int i = 0; i < rule.nPoints; ++i) {
            rule.zeta[i] = 0.f;
        }
        return rule;

    case ElementType::QUAD4:
    case ElementType::QUAD8:
    case ElementType::QUAD9:
        rule.nPoints = ng * ng;
        {
            int p = 0;
            for (int i = 0; i < ng; ++i) {
                for (int j = 0; j < ng; ++j) {
                    rule.xi[p] = gp[i];
                    rule.eta[p] = gp[j];
                    rule.w[p] = gw[i] * gw[j];
                    ++p;
                }
            }
        }
        return rule;

    case ElementType::TETRA4:
    case ElementType::TETRA10:
        detail::tetra_rule_reference(order, rule);
        return rule;

    case ElementType::HEXA8:
    case ElementType::HEXA20:
        rule.nPoints = ng * ng * ng;
        {
            int p = 0;
            for (int i = 0; i < ng; ++i) {
                for (int j = 0; j < ng; ++j) {
                    for (int k = 0; k < ng; ++k) {
                        rule.xi[p] = gp[i];
                        rule.eta[p] = gp[j];
                        rule.zeta[p] = gp[k];
                        rule.w[p] = gw[i] * gw[j] * gw[k];
                        ++p;
                    }
                }
            }
        }
        return rule;

    case ElementType::PENTA6:
    case ElementType::PENTA15:
        rule.nPoints = ng * ng * ng;
        {
            int p = 0;
            for (int i = 0; i < ng; ++i) {
                for (int j = 0; j < ng; ++j) {
                    for (int k = 0; k < ng; ++k) {
                        float u = 0.5f * (1.f + gp[i]);
                        float v = 0.5f * (1.f + gp[j]) * u;
                        float w = 0.5f * (1.f + gp[k]);
                        rule.xi[p] = u;
                        rule.eta[p] = v;
                        rule.zeta[p] = w;
                        rule.w[p] = gw[i] * gw[j] * gw[k] * 0.125f * u;
                        ++p;
                    }
                }
            }
        }
        return rule;

    case ElementType::PYRA5:
    case ElementType::PYRA13:
        rule.nPoints = ng * ng * ng;
        {
            int p = 0;
            for (int i = 0; i < ng; ++i) {
                for (int j = 0; j < ng; ++j) {
                    for (int k = 0; k < ng; ++k) {
                        float u = gp[i];
                        float v = gp[j];
                        float t = 0.5f * (1.f + gp[k]);
                        rule.xi[p] = u * (1.f - t);
                        rule.eta[p] = v * (1.f - t);
                        rule.zeta[p] = t;
                        float jac = (1.f - t) * (1.f - t);
                        rule.w[p] = gw[i] * gw[j] * gw[k] * 0.5f * jac;
                        ++p;
                    }
                }
            }
        }
        return rule;

    default:
        throw std::invalid_argument("Unsupported element type for Gauss rule");
    }
}

__device__ __forceinline__ void loadGaussRuleDevice(ElementType et, int order, GaussRule& rule) {
    fillGaussRuleOnDevice(et, order, rule);
}

} // namespace webaster::gpu
