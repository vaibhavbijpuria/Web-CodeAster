#include <gtest/gtest.h>

#include "core/gpu_memory.h"
#include "core/sparse_matrix.h"
#include "core/dense_vector.h"

#include <vector>

using webaster::gpu::memcpy_d2h_sync;

TEST(GPUMemoryPool, AllocateReset) {
    webaster::gpu::GPUMemoryPool pool(1024 * 1024);
    void* p = pool.allocate(4096);
    ASSERT_NE(p, nullptr);
    EXPECT_GE(pool.getUsed(), 4096u);
    pool.reset();
}

TEST(CSRMatrix, SpmvSmall) {
    std::vector<int> rp = {0, 2, 4};
    std::vector<int> ci = {0, 1, 0, 1};
    std::vector<float> va = {2.f, 0.f, 0.f, 3.f};
    webaster::gpu::CSRMatrix A(2, 2, 4, rp, ci, va);
    webaster::gpu::DenseVector x(2);
    webaster::gpu::DenseVector y(2);
    x.fill(1.f);
    y.fill(0.f);
    A.spmv(x, y, 1.f, 0.f);
    std::vector<float> host(2);
    memcpy_d2h_sync(host.data(), y.data(), 2 * sizeof(float));
    EXPECT_NEAR(host[0], 2.f, 1e-4f);
    EXPECT_NEAR(host[1], 3.f, 1e-4f);
}
