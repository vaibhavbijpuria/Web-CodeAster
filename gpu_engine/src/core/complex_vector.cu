#include "complex_vector.h"

#include "gpu_memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace webaster::gpu {

namespace {

__global__ void complex_add_kernel(const float* aRe, const float* aIm, const float* bRe, const float* bIm,
                                 float* oRe, float* oIm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        oRe[i] = aRe[i] + bRe[i];
        oIm[i] = aIm[i] + bIm[i];
    }
}

__global__ void complex_scale_kernel(float* aRe, float* aIm, float sRe, float sIm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float re = aRe[i];
        float im = aIm[i];
        aRe[i] = re * sRe - im * sIm;
        aIm[i] = re * sIm + im * sRe;
    }
}

__global__ void complex_axpy_kernel(float* yRe, float* yIm, float aRe, float aIm, const float* xRe,
                                  const float* xIm, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xr = xRe[i];
        float xi = xIm[i];
        yRe[i] += aRe * xr - aIm * xi;
        yIm[i] += aRe * xi + aIm * xr;
    }
}

__global__ void complex_mag_phase_kernel(const float* re, const float* im, float* mag, float* phase, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float r = re[i];
        float imv = im[i];
        mag[i] = sqrtf(r * r + imv * imv);
        phase[i] = atan2f(imv, r);
    }
}

__global__ void complex_spmv_accum_kernel(const int* rowptr, const int* colidx, const float* vals,
                                          const float* aRe, const float* aIm, float* yRe, float* yIm, int nrows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) {
        return;
    }
    float sumRe = 0.f;
    float sumIm = 0.f;
    int s = rowptr[r];
    int e = rowptr[r + 1];
    for (int k = s; k < e; ++k) {
        int c = colidx[k];
        float v = vals[k];
        sumRe += v * aRe[c];
        sumIm += v * aIm[c];
    }
    yRe[r] += sumRe;
    yIm[r] += sumIm;
}

} // namespace

ComplexVector::ComplexVector() = default;

ComplexVector::ComplexVector(std::size_t n) {
    resize(n);
}

ComplexVector::ComplexVector(std::size_t n, float fillValueRe, float fillValueIm) {
    resize(n);
    fill(fillValueRe, fillValueIm);
}

ComplexVector::~ComplexVector() {
    free_device();
}

void ComplexVector::free_device() {
    device_free(real_);
    device_free(imag_);
    real_ = nullptr;
    imag_ = nullptr;
    size_ = 0;
}

ComplexVector::ComplexVector(const ComplexVector& other) : size_(0), real_(nullptr), imag_(nullptr) {
    if (other.size_ > 0) {
        resize(other.size_);
        std::vector<float> tr(other.size_);
        std::vector<float> ti(other.size_);
        memcpy_d2h_sync(tr.data(), other.real_, other.size_ * sizeof(float));
        memcpy_d2h_sync(ti.data(), other.imag_, other.size_ * sizeof(float));
        memcpy_h2d_sync(real_, tr.data(), tr.size() * sizeof(float));
        memcpy_h2d_sync(imag_, ti.data(), ti.size() * sizeof(float));
    }
}

ComplexVector& ComplexVector::operator=(const ComplexVector& other) {
    if (this == &other) {
        return *this;
    }
    resize(other.size_);
    if (size_ > 0) {
        std::vector<float> tr(other.size_);
        std::vector<float> ti(other.size_);
        memcpy_d2h_sync(tr.data(), other.real_, other.size_ * sizeof(float));
        memcpy_d2h_sync(ti.data(), other.imag_, other.size_ * sizeof(float));
        memcpy_h2d_sync(real_, tr.data(), tr.size() * sizeof(float));
        memcpy_h2d_sync(imag_, ti.data(), ti.size() * sizeof(float));
    }
    return *this;
}

ComplexVector::ComplexVector(ComplexVector&& other) noexcept
    : size_(other.size_), real_(other.real_), imag_(other.imag_) {
    other.size_ = 0;
    other.real_ = nullptr;
    other.imag_ = nullptr;
}

ComplexVector& ComplexVector::operator=(ComplexVector&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_device();
    size_ = other.size_;
    real_ = other.real_;
    imag_ = other.imag_;
    other.size_ = 0;
    other.real_ = nullptr;
    other.imag_ = nullptr;
    return *this;
}

void ComplexVector::resize(std::size_t n) {
    free_device();
    size_ = n;
    if (n > 0) {
        real_ = static_cast<float*>(device_alloc(n * sizeof(float)));
        imag_ = static_cast<float*>(device_alloc(n * sizeof(float)));
    }
}

void ComplexVector::fill(float re, float im) {
    if (size_ == 0) {
        return;
    }
    std::vector<float> hr(size_, re);
    std::vector<float> hi(size_, im);
    memcpy_h2d_sync(real_, hr.data(), hr.size() * sizeof(float));
    memcpy_h2d_sync(imag_, hi.data(), hi.size() * sizeof(float));
}

void ComplexVector::add(const ComplexVector& other, ComplexVector& out) const {
    if (size_ != other.size_ || out.size_ != size_) {
        throw std::invalid_argument("ComplexVector::add size mismatch");
    }
    int threads = 256;
    int blocks = static_cast<int>((size_ + threads - 1) / threads);
    complex_add_kernel<<<blocks, threads>>>(real_, imag_, other.real_, other.imag_, out.real(), out.imag(),
                                            static_cast<int>(size_));
    CUDA_CHECK(cudaGetLastError());
}

void ComplexVector::scale(float s) {
    if (size_ == 0) {
        return;
    }
    int threads = 256;
    int blocks = static_cast<int>((size_ + threads - 1) / threads);
    complex_scale_kernel<<<blocks, threads>>>(real_, imag_, s, 0.f, static_cast<int>(size_));
    CUDA_CHECK(cudaGetLastError());
}

void ComplexVector::addScaled(float s, const ComplexVector& other) {
    if (size_ != other.size_) {
        throw std::invalid_argument("ComplexVector::addScaled size mismatch");
    }
    int threads = 256;
    int blocks = static_cast<int>((size_ + threads - 1) / threads);
    complex_axpy_kernel<<<blocks, threads>>>(real_, imag_, s, 0.f, other.real_, other.imag_,
                                             static_cast<int>(size_));
    CUDA_CHECK(cudaGetLastError());
}

void ComplexVector::dotConjugate(const ComplexVector& other, float& outRe, float& outIm) const {
    if (size_ != other.size_) {
        throw std::invalid_argument("ComplexVector::dotConjugate size mismatch");
    }
    std::vector<float> ar(size_);
    std::vector<float> ai(size_);
    std::vector<float> br(size_);
    std::vector<float> bi(size_);
    memcpy_d2h_sync(ar.data(), real_, size_ * sizeof(float));
    memcpy_d2h_sync(ai.data(), imag_, size_ * sizeof(float));
    memcpy_d2h_sync(br.data(), other.real_, size_ * sizeof(float));
    memcpy_d2h_sync(bi.data(), other.imag_, size_ * sizeof(float));
    float sumRe = 0.f;
    float sumIm = 0.f;
    for (std::size_t i = 0; i < size_; ++i) {
        sumRe += ar[i] * br[i] + ai[i] * bi[i];
        sumIm += ai[i] * br[i] - ar[i] * bi[i];
    }
    outRe = sumRe;
    outIm = sumIm;
}

void ComplexVector::axpy(float aRe, float aIm, const ComplexVector& x) {
    if (size_ != x.size_) {
        throw std::invalid_argument("ComplexVector::axpy size mismatch");
    }
    int threads = 256;
    int blocks = static_cast<int>((size_ + threads - 1) / threads);
    complex_axpy_kernel<<<blocks, threads>>>(real_, imag_, aRe, aIm, x.real_, x.imag_, static_cast<int>(size_));
    CUDA_CHECK(cudaGetLastError());
}

ComplexVector ComplexVector::conj() const {
    ComplexVector out(size_);
    std::vector<float> tr(size_);
    std::vector<float> ti(size_);
    memcpy_d2h_sync(tr.data(), real_, size_ * sizeof(float));
    memcpy_d2h_sync(ti.data(), imag_, size_ * sizeof(float));
    for (int i = 0; i < static_cast<int>(size_); ++i) {
        ti[static_cast<std::size_t>(i)] = -ti[static_cast<std::size_t>(i)];
    }
    memcpy_h2d_sync(out.real_, tr.data(), tr.size() * sizeof(float));
    memcpy_h2d_sync(out.imag_, ti.data(), ti.size() * sizeof(float));
    return out;
}

void ComplexVector::magnitude(std::vector<float>& mag) const {
    mag.resize(size_);
    if (size_ == 0) {
        return;
    }
    float* dmag = nullptr;
    float* dph = nullptr;
    CUDA_CHECK(cudaMalloc(&dmag, size_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dph, size_ * sizeof(float)));
    int threads = 256;
    int blocks = static_cast<int>((size_ + threads - 1) / threads);
    complex_mag_phase_kernel<<<blocks, threads>>>(real_, imag_, dmag, dph, static_cast<int>(size_));
    CUDA_CHECK(cudaGetLastError());
    memcpy_d2h_sync(mag.data(), dmag, size_ * sizeof(float));
    CUDA_CHECK(cudaFree(dmag));
    CUDA_CHECK(cudaFree(dph));
}

void ComplexVector::phase(std::vector<float>& phaseRad) const {
    phaseRad.resize(size_);
    if (size_ == 0) {
        return;
    }
    float* dmag = nullptr;
    float* dph = nullptr;
    CUDA_CHECK(cudaMalloc(&dmag, size_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dph, size_ * sizeof(float)));
    int threads = 256;
    int blocks = static_cast<int>((size_ + threads - 1) / threads);
    complex_mag_phase_kernel<<<blocks, threads>>>(real_, imag_, dmag, dph, static_cast<int>(size_));
    CUDA_CHECK(cudaGetLastError());
    memcpy_d2h_sync(phaseRad.data(), dph, size_ * sizeof(float));
    CUDA_CHECK(cudaFree(dmag));
    CUDA_CHECK(cudaFree(dph));
}

float ComplexVector::norm() const {
    float re = 0.f, im = 0.f;
    dotConjugate(*this, re, im);
    return std::sqrt(std::max(0.f, re));
}

void ComplexVector::spmvComplex(const CSRMatrix& A, const ComplexVector& x, ComplexVector& y) {
    if (A.rows() != y.size() || A.cols() != x.size()) {
        throw std::invalid_argument("ComplexVector::spmvComplex dimension mismatch");
    }
    y.fill(0.f, 0.f);
    int threads = 256;
    int blocks = static_cast<int>((A.rows() + threads - 1) / threads);
    complex_spmv_accum_kernel<<<blocks, threads>>>(A.rowPtr(), A.colIdx(), A.values(), x.real(), x.imag(),
                                                   y.real(), y.imag(), static_cast<int>(A.rows()));
    CUDA_CHECK(cudaGetLastError());
}

void ComplexVector::fromMagnitudePhase(const std::vector<float>& mag, const std::vector<float>& phaseRad,
                                       ComplexVector& out) {
    if (mag.size() != phaseRad.size()) {
        throw std::invalid_argument("fromMagnitudePhase: size mismatch");
    }
    out.resize(mag.size());
    std::vector<float> re(mag.size());
    std::vector<float> im(mag.size());
    for (std::size_t i = 0; i < mag.size(); ++i) {
        re[i] = mag[i] * std::cos(phaseRad[i]);
        im[i] = mag[i] * std::sin(phaseRad[i]);
    }
    memcpy_h2d_sync(out.real_, re.data(), re.size() * sizeof(float));
    memcpy_h2d_sync(out.imag_, im.data(), im.size() * sizeof(float));
}

} // namespace webaster::gpu
