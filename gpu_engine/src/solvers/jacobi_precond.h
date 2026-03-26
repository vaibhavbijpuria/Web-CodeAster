#pragma once

#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "preconditioner.h"

namespace webaster::gpu {

class JacobiPreconditioner : public Preconditioner {
public:
    void setup(const CSRMatrix& A);
    void apply(const DenseVector& r, DenseVector& z) const override;

private:
    const CSRMatrix* A_{nullptr};
    DenseVector diag_;
};

} // namespace webaster::gpu
