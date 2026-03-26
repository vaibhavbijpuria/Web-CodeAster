#pragma once

/**
 * GPU complex dense vectors in SOA layout (separate real and imaginary buffers).
 * Used by harmonic response and complex-valued linear algebra kernels.
 */

#include "dense_vector.h"
#include "error_handler.h"
#include "sparse_matrix.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

class ComplexVector {
public:
    ComplexVector();
    explicit ComplexVector(std::size_t n);
    ComplexVector(std::size_t n, float fillValueRe, float fillValueIm);

    ~ComplexVector();

    ComplexVector(const ComplexVector& other);
    ComplexVector& operator=(const ComplexVector& other);

    ComplexVector(ComplexVector&& other) noexcept;
    ComplexVector& operator=(ComplexVector&& other) noexcept;

    std::size_t size() const { return size_; }
    float* real() { return real_; }
    float* imag() { return imag_; }
    const float* real() const { return real_; }
    const float* imag() const { return imag_; }

    void resize(std::size_t n);
    void fill(float re, float im);

    void add(const ComplexVector& other, ComplexVector& out) const;
    void scale(float s);
    void addScaled(float s, const ComplexVector& other);

    /** Complex conjugate dot (sum_i conj(a_i) * b_i) */
    void dotConjugate(const ComplexVector& other, float& outRe, float& outIm) const;

    void axpy(float aRe, float aIm, const ComplexVector& x);

    ComplexVector conj() const;
    void magnitude(std::vector<float>& mag) const;
    void phase(std::vector<float>& phaseRad) const;

    float norm() const;

    static void spmvComplex(const CSRMatrix& A, const ComplexVector& x, ComplexVector& y);

    static void fromMagnitudePhase(const std::vector<float>& mag, const std::vector<float>& phaseRad,
                                   ComplexVector& out);

private:
    void free_device();

    std::size_t size_{0};
    float* real_{nullptr};
    float* imag_{nullptr};
};

} // namespace webaster::gpu
