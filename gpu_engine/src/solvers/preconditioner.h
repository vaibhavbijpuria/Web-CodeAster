#pragma once

#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"

namespace webaster::gpu {

/**
 * Abstract interface for left (or split) preconditioners used by PCG and GMRES.
 * Implementations own any GPU buffers required for apply().
 */
class Preconditioner {
public:
    virtual ~Preconditioner() = default;

    virtual void setup(const CSRMatrix& A) = 0;
    virtual void apply(const DenseVector& r, DenseVector& z) const = 0;
};

} // namespace webaster::gpu
