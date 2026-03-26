#pragma once

#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "preconditioner.h"

#include <cstddef>

namespace webaster::gpu {

/**
 * Symmetric successive over-relaxation (SSOR) style preconditioner.
 * Stores the matrix diagonal and applies forward/backward weighted Jacobi sweeps
 * using the CSR pattern (approximate SSOR step commonly used as a Krylov preconditioner).
 */
class SSORPreconditioner : public Preconditioner {
public:
    explicit SSORPreconditioner(float omega = 1.2f);

    void setup(const CSRMatrix& A);
    void apply(const DenseVector& r, DenseVector& z) const override;

    void setOmega(float w) { omega_ = w; }

private:
    float omega_{1.2f};
    const CSRMatrix* A_{nullptr};
    DenseVector diag_;
    mutable DenseVector tmp0_;
    mutable DenseVector tmp1_;
};

} // namespace webaster::gpu
