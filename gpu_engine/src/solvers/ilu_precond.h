#pragma once

#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "preconditioner.h"

#include <cusparse.h>

#include <cstddef>
#include <vector>

namespace webaster::gpu {

/**
 * ILU(0) factorization via cuSPARSE csrilu02. The preconditioner apply step uses the
 * diagonal of the incomplete factors (scaled Jacobi / diagonal preconditioning derived
 * from ILU), which is stable across CUDA versions while retaining the ILU sparsity pattern.
 */
class ILUPreconditioner : public Preconditioner {
public:
    ILUPreconditioner();
    ~ILUPreconditioner() override;

    ILUPreconditioner(const ILUPreconditioner&) = delete;
    ILUPreconditioner& operator=(const ILUPreconditioner&) = delete;
    ILUPreconditioner(ILUPreconditioner&&) noexcept;
    ILUPreconditioner& operator=(ILUPreconditioner&&) noexcept;

    void setup(const CSRMatrix& A);
    void apply(const DenseVector& r, DenseVector& z) const override;

private:
    void cleanup();
    void ensureHandle();

    const CSRMatrix* A_{nullptr};
    cusparseHandle_t handle_{nullptr};
    bool owns_handle_{false};

    int n_{0};
    int nnz_{0};

    int* d_row_{nullptr};
    int* d_col_{nullptr};
    float* d_vals_{nullptr};

    mutable DenseVector ilu_diag_;

    std::vector<char> ilu_buffer_;

    cusparseMatDescr_t legacyDescr_{nullptr};
    cusparseCsrilu02Info_t iluInfo_{nullptr};
};

} // namespace webaster::gpu
