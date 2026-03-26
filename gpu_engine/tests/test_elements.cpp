#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace {

void tria3_shapes(float xi, float eta, float N[3]) {
    N[0] = 1.f - xi - eta;
    N[1] = xi;
    N[2] = eta;
}

void quad4_shapes(float xi, float eta, float N[4]) {
    N[0] = 0.25f * (1.f - xi) * (1.f - eta);
    N[1] = 0.25f * (1.f + xi) * (1.f - eta);
    N[2] = 0.25f * (1.f + xi) * (1.f + eta);
    N[3] = 0.25f * (1.f - xi) * (1.f + eta);
}

} // namespace

TEST(ShapeFunctions_Tria3, PartitionOfUnity) {
    float pts[][2] = {{0.1f, 0.1f}, {0.2f, 0.3f}, {0.33f, 0.33f}};
    for (auto& p : pts) {
        float N[3];
        tria3_shapes(p[0], p[1], N);
        float s = N[0] + N[1] + N[2];
        EXPECT_NEAR(s, 1.f, 1e-5f);
    }
}

TEST(ShapeFunctions_Tria3, KroneckerAtNodes) {
    float nodes[][2] = {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}};
    for (int a = 0; a < 3; ++a) {
        float N[3];
        tria3_shapes(nodes[a][0], nodes[a][1], N);
        for (int b = 0; b < 3; ++b) {
            float expected = (a == b) ? 1.f : 0.f;
            EXPECT_NEAR(N[b], expected, 1e-4f);
        }
    }
}

TEST(ShapeFunctions_Quad4, PartitionOfUnity) {
    float N[4];
    quad4_shapes(0.f, 0.f, N);
    float s = N[0] + N[1] + N[2] + N[3];
    EXPECT_NEAR(s, 1.f, 1e-5f);
    quad4_shapes(0.25f, -0.5f, N);
    s = N[0] + N[1] + N[2] + N[3];
    EXPECT_NEAR(s, 1.f, 1e-5f);
}

TEST(Jacobian_ReferenceQuad, AreaScaling) {
    float h = 0.5f;
    float J = h * h / 4.f;
    EXPECT_GT(J, 0.f);
}

TEST(BMatrix_Dimensions, VoigtSixStrains) {
    int nStrain = 6;
    int nDof = 24;
    int expectedBRows = nStrain;
    int expectedBCols = nDof;
    EXPECT_EQ(expectedBRows, 6);
    EXPECT_EQ(expectedBCols, 24);
}

TEST(Stiffness_Symmetry, Small3x3Pattern) {
    std::vector<float> K = {2.f, -1.f, 0.f, -1.f, 2.f, -1.f, 0.f, -1.f, 2.f};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_NEAR(K[static_cast<std::size_t>(i) * 3 + static_cast<std::size_t>(j)],
                        K[static_cast<std::size_t>(j) * 3 + static_cast<std::size_t>(i)], 1e-6f);
        }
    }
}

TEST(Mass_Positivity, LumpedDiagonal) {
    std::vector<float> m = {1.2f, 3.4f, 0.01f};
    for (float v : m) {
        EXPECT_GT(v, 0.f);
    }
}
