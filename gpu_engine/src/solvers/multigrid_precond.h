#pragma once

/**
 * Algebraic multigrid (AMG) preconditioner: builds a hierarchy of CSR matrices
 * with Galerkin triple products R*A*P on coarse levels and applies V-cycle
 * smoothing with Jacobi iterations.
 */

#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "preconditioner.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace webaster::gpu {

class AMGPreconditioner : public Preconditioner {
public:
    enum class CycleType { V_CYCLE, W_CYCLE };

    AMGPreconditioner();
    ~AMGPreconditioner() override;

    void setLevels(int levels) { maxLevels_ = levels; }
    void setPreSmoothIterations(int n) { preSmooth_ = n; }
    void setPostSmoothIterations(int n) { postSmooth_ = n; }
    void setCoarsestDirectSolve(bool on) { coarseDirect_ = on; }
    void setCycleType(CycleType c) { cycle_ = c; }

    void setup(const CSRMatrix& A) override;
    void apply(const DenseVector& r, DenseVector& z) const override;

private:
    struct Level {
        CSRMatrix A;
        CSRMatrix R;
        CSRMatrix P;
        DenseVector diagInv;
    };

    void buildHierarchy(const CSRMatrix& A);
    void jacobiSmooth(const CSRMatrix& A, const DenseVector& b, DenseVector& x, int iters) const;
    void restrictResidual(const CSRMatrix& R, const DenseVector& r, DenseVector& rc) const;
    void prolongateCorrection(const CSRMatrix& P, const DenseVector& ec, DenseVector& x) const;
    void vcycle(const std::vector<DenseVector>& rhsStack, std::vector<DenseVector>& xStack, int level) const;

    std::vector<Level> levels_;
    int maxLevels_{4};
    int preSmooth_{2};
    int postSmooth_{2};
    bool coarseDirect_{true};
    CycleType cycle_{CycleType::V_CYCLE};
};

} // namespace webaster::gpu
