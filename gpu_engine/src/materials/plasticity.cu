#include "plasticity.h"

#include <cmath>

namespace webaster::gpu {

__device__ float vonMisesStress(const float sigma[6]) {
    float sxx = sigma[0];
    float syy = sigma[1];
    float szz = sigma[2];
    float sxy = sigma[3];
    float syz = sigma[4];
    float sxz = sigma[5];
    float sm = (sxx + syy + szz) / 3.f;
    float dxx = sxx - sm;
    float dyy = syy - sm;
    float dzz = szz - sm;
    float j2 = 0.5f * (dxx * dxx + dyy * dyy + dzz * dzz) + sxy * sxy + syz * syz + sxz * sxz;
    return sqrtf(3.f * j2);
}

__device__ void deviatoricStress(const float sigma[6], float dev[6]) {
    float sm = (sigma[0] + sigma[1] + sigma[2]) / 3.f;
    dev[0] = sigma[0] - sm;
    dev[1] = sigma[1] - sm;
    dev[2] = sigma[2] - sm;
    dev[3] = sigma[3];
    dev[4] = sigma[4];
    dev[5] = sigma[5];
}

__device__ void vonMisesReturnMapping(const float trial[6], float sigma_y, float H, float G, float* eps_p,
                                      float sigma[6], float* deps_p) {
    float dev[6];
    deviatoricStress(trial, dev);
    float j2 = 0.5f * (dev[0] * dev[0] + dev[1] * dev[1] + dev[2] * dev[2]) + dev[3] * dev[3] + dev[4] * dev[4] +
                    dev[5] * dev[5];
    float svm = sqrtf(3.f * j2);
    float yield = sigma_y + H * (*eps_p);
    float f = svm - yield;
    if (f <= 0.f || svm < 1e-14f) {
        for (int i = 0; i < 6; ++i) {
            sigma[i] = trial[i];
        }
        *deps_p = 0.f;
        return;
    }
    float denom = 3.f * G + H;
    float dgamma = f / denom;
    float n[6];
    float invsvm = 1.f / svm;
    n[0] = dev[0] * invsvm;
    n[1] = dev[1] * invsvm;
    n[2] = dev[2] * invsvm;
    n[3] = dev[3] * invsvm;
    n[4] = dev[4] * invsvm;
    n[5] = dev[5] * invsvm;
    float sm = (trial[0] + trial[1] + trial[2]) / 3.f;
    sigma[0] = sm + dev[0] - 3.f * G * dgamma * n[0];
    sigma[1] = sm + dev[1] - 3.f * G * dgamma * n[1];
    sigma[2] = sm + dev[2] - 3.f * G * dgamma * n[2];
    sigma[3] = trial[3] - 3.f * G * dgamma * n[3];
    sigma[4] = trial[4] - 3.f * G * dgamma * n[4];
    sigma[5] = trial[5] - 3.f * G * dgamma * n[5];
    *eps_p += dgamma;
    *deps_p = dgamma;
}

__device__ void computeConsistentTangent(const float sigma[6], float sigma_y, float H, float eps_p, float G, float K,
                                         float Dep[36]) {
    float dev[6];
    deviatoricStress(sigma, dev);
    float j2 = 0.5f * (dev[0] * dev[0] + dev[1] * dev[1] + dev[2] * dev[2]) + dev[3] * dev[3] + dev[4] * dev[4] +
                    dev[5] * dev[5];
    float svm = sqrtf(3.f * fmaxf(j2, 1e-30f));
    float yield = sigma_y + H * eps_p;
    float f = svm - yield;
    for (int i = 0; i < 36; ++i) {
        Dep[i] = 0.f;
    }
    if (f <= 0.f) {
        float lam = K - 2.f * G / 3.f;
        float mu = G;
        auto set = [&](int r, int c, float v) { Dep[r * 6 + c] = v; };
        set(0, 0, lam + 2.f * mu);
        set(0, 1, lam);
        set(0, 2, lam);
        set(1, 0, lam);
        set(1, 1, lam + 2.f * mu);
        set(1, 2, lam);
        set(2, 0, lam);
        set(2, 1, lam);
        set(2, 2, lam + 2.f * mu);
        set(3, 3, mu);
        set(4, 4, mu);
        set(5, 5, mu);
        return;
    }
    float n[6];
    float invsvm = 1.f / svm;
    n[0] = dev[0] * invsvm;
    n[1] = dev[1] * invsvm;
    n[2] = dev[2] * invsvm;
    n[3] = dev[3] * invsvm;
    n[4] = dev[4] * invsvm;
    n[5] = dev[5] * invsvm;
    float dg = 3.f * G * H / (3.f * G + H);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            float delta = (i == j) ? 1.f : 0.f;
            float Idev = delta;
            if (i < 3 && j < 3) {
                Idev -= (i == j) ? 1.f / 3.f : 0.f;
            }
            float nn = n[i] * n[j];
            Dep[i * 6 + j] = 2.f * G * (Idev - nn) + dg * nn;
        }
    }
}

__device__ void druckerPragerReturnMapping(const float trial[6], float cohesion, float friction, float Kbulk, float G,
                                           float sigma[6]) {
    float sxx = trial[0];
    float syy = trial[1];
    float szz = trial[2];
    float p = (sxx + syy + szz) / 3.f;
    float dev[6];
    deviatoricStress(trial, dev);
    float j2 = 0.5f * (dev[0] * dev[0] + dev[1] * dev[1] + dev[2] * dev[2]) + dev[3] * dev[3] + dev[4] * dev[4] +
                    dev[5] * dev[5];
    float s = sqrtf(2.f * j2);
    float phi = friction;
    float tanphi = tanf(phi);
    float alpha = tanphi / sqrtf(3.f);
    float k = cohesion * 3.f / sqrtf(3.f) - alpha * p;
    float f = s + sqrtf(3.f) * alpha * p - k;
    if (f <= 0.f) {
        for (int i = 0; i < 6; ++i) {
            sigma[i] = trial[i];
        }
        return;
    }
    float denom = 1.f + 3.f * alpha * alpha * Kbulk / G;
    float dlam = f / denom;
    float pnew = p - 3.f * alpha * Kbulk * dlam;
    float scale = 1.f - sqrtf(3.f) * G * dlam / fmaxf(s, 1e-14f);
    sigma[0] = pnew + scale * dev[0];
    sigma[1] = pnew + scale * dev[1];
    sigma[2] = pnew + scale * dev[2];
    sigma[3] = scale * dev[3];
    sigma[4] = scale * dev[4];
    sigma[5] = scale * dev[5];
}

__device__ float isotropicHardeningCurve(float eps_p, const float* table, int n_points) {
    if (n_points < 2 || table == nullptr) {
        return 0.f;
    }
    int cols = 2;
    if (eps_p <= table[0 * cols + 0]) {
        return table[0 * cols + 1];
    }
    if (eps_p >= table[(n_points - 1) * cols + 0]) {
        return table[(n_points - 1) * cols + 1];
    }
    for (int i = 0; i < n_points - 1; ++i) {
        float e0 = table[i * cols + 0];
        float e1 = table[(i + 1) * cols + 0];
        if (eps_p >= e0 && eps_p <= e1) {
            float s0 = table[i * cols + 1];
            float s1 = table[(i + 1) * cols + 1];
            float t = (eps_p - e0) / (e1 - e0);
            return s0 + t * (s1 - s0);
        }
    }
    return table[(n_points - 1) * cols + 1];
}

} // namespace webaster::gpu
