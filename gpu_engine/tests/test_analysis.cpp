#include <gtest/gtest.h>

#include "analysis/linear_static.h"
#include "analysis/modal.h"
#include "analysis/thermal_steady.h"
#include "assembly/assembly_manager.h"
#include "core/dense_vector.h"
#include "core/gpu_memory.h"
#include "core/sparse_matrix.h"
#include "materials/material_manager.h"
#include "mesh/gpu_mesh.h"

#include <vector>

using webaster::gpu::memcpy_d2h_sync;

TEST(LinearStatic_SimpleBeam, AssemblesAndSolvesSmallSystem) {
    std::vector<float> coords = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 0.f,
                                 0.f, 0.f, 1.f, 1.f, 0.f, 1.f, 1.f, 1.f, 1.f, 0.f, 1.f, 1.f};
    std::vector<int> conn = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int> offsets = {0, 8};
    std::vector<int> types = {50};
    webaster::gpu::GPUMesh mesh;
    mesh.fromHostArrays(8, 1, coords.data(), conn.data(), offsets.data(), types.data());

    webaster::gpu::MaterialManager materials;
    materials.resize(1);
    materials.setMaterialBlock(0, 1, webaster::gpu::MaterialType::ElasticIsotropic, {210e9f, 0.3f});

    std::vector<webaster::gpu::BoundaryCondition> bcs;
    std::vector<webaster::gpu::LoadCondition> loads;

    webaster::gpu::LinearStaticAnalysis lin;
    lin.setAnalysisType(webaster::gpu::AnalysisType::STATIC_3D);
    auto res = lin.solve(mesh, materials, bcs, loads);
    EXPECT_GT(res.displacement.size(), 0u);
}

TEST(Thermal_1DBar, SteadyConduction) {
    std::vector<float> coords;
    for (int i = 0; i < 5; ++i) {
        coords.push_back(static_cast<float>(i) * 0.25f);
        coords.push_back(0.f);
        coords.push_back(0.f);
    }
    std::vector<int> conn = {0, 1, 1, 2, 2, 3, 3, 4};
    std::vector<int> offsets = {0, 2, 4, 6, 8};
    std::vector<int> types(4, 10);
    webaster::gpu::GPUMesh mesh;
    mesh.fromHostArrays(5, 4, coords.data(), conn.data(), offsets.data(), types.data());

    webaster::gpu::MaterialManager materials;
    materials.resize(4);
    materials.setMaterialBlock(0, 4, webaster::gpu::MaterialType::ThermalIsotropic, {200.f});

    std::vector<webaster::gpu::BoundaryCondition> bcs;
    std::vector<webaster::gpu::LoadCondition> loads;

    webaster::gpu::ThermalSteadyAnalysis th;
    auto res = th.solve(mesh, materials, bcs, loads);
    EXPECT_GT(res.temperature.size(), 0u);
}

TEST(Modal_SmallMesh, EigenvaluesPositive) {
    std::vector<float> coords = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
    std::vector<int> conn = {0, 1, 2, 3};
    std::vector<int> offsets = {0, 4};
    std::vector<int> types = {40};
    webaster::gpu::GPUMesh mesh;
    mesh.fromHostArrays(4, 1, coords.data(), conn.data(), offsets.data(), types.data());

    webaster::gpu::MaterialManager materials;
    materials.resize(1);
    materials.setMaterialBlock(0, 1, webaster::gpu::MaterialType::ElasticIsotropic, {1e9f, 0.3f});

    webaster::gpu::ModalAnalysis modal;
    auto res = modal.solve(mesh, materials, 2);
    for (float ev : res.eigenvalues) {
        EXPECT_GE(ev, -1e-3f);
    }
}
