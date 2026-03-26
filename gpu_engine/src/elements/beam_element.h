#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

constexpr int kBeamNodes = 2;
constexpr int kBeamDofPerNode = 6;
constexpr int kBeamMatSize = 12;

struct BeamSectionProps {
    float A{1.f};
    float Iy{1.f};
    float Iz{1.f};
    float J{1.f};
    float Sy{0.f};
    float Sz{0.f};
    float E{210e9f};
    float G{80e9f};
    float rho{7850.f};
    float kappa_y{5.f / 6.f};
    float kappa_z{5.f / 6.f};
    bool timoshenko{false};
};

__host__ __device__ void beamLocalStiffnessEulerBernoulli(const BeamSectionProps& sec, float L, float K12[12][12]);

__host__ __device__ void beamLocalStiffnessTimoshenko(const BeamSectionProps& sec, float L, float K12[12][12]);

__host__ __device__ void beamTransform12(const float ex[3], const float ey[3], const float ez[3], float T[12][12]);

__host__ __device__ void beamGlobalStiffness12(const BeamSectionProps& sec, const float x1[3], const float x2[3],
                                               float Kg[12][12]);

__host__ void beamConsistentMass12(const BeamSectionProps& sec, float L, float M12[12][12]);

__host__ void beamDistributedLoadUniformLocal(const float w[3], float L, float F12[12]);

__host__ void beamDistributedLoadLinearLocal(const float w1[3], const float w2[3], float L, float F12[12]);

__host__ void beamPointLoadLocal(const float P[3], float L, float a, float F12[12]);

__host__ float beamCantileverTipZAnalytical(float P, float L, float E, float Iz);

__host__ float beamSimplySupportedMidZAnalytical(float P, float L, float E, float Iz);

__host__ float beamEulerBernoulliBendingFrequency(int mode, float L, float E, float rho, float A, float Iz);

__global__ void computeBeamStiffness(const float* node_coords, const int* elem_conn, const BeamSectionProps* sections,
                                     float* elem_K, int nElements, int use_timoshenko);

} // namespace webaster::gpu
