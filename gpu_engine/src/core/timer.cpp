#include "timer.h"

#include "error_handler.h"

namespace webaster::gpu {

GPUTimer::GPUTimer() {
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&stop_));
    created_ = true;
}

GPUTimer::~GPUTimer() {
    if (created_) {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
}

GPUTimer::GPUTimer(GPUTimer&& other) noexcept
    : start_(other.start_), stop_(other.stop_), created_(other.created_) {
    other.created_ = false;
}

GPUTimer& GPUTimer::operator=(GPUTimer&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (created_) {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    start_ = other.start_;
    stop_ = other.stop_;
    created_ = other.created_;
    other.created_ = false;
    return *this;
}

void GPUTimer::start(cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(start_, stream));
}

void GPUTimer::stop(cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(stop_, stream));
}

float GPUTimer::elapsed_ms() const {
    CUDA_CHECK(cudaEventSynchronize(stop_));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
}

ScopedTimer::ScopedTimer(GPUTimer& t, cudaStream_t stream) : timer_(&t), stream_(stream) {
    timer_->start(stream_);
}

ScopedTimer::~ScopedTimer() {
    if (timer_) {
        timer_->stop(stream_);
    }
}

} // namespace webaster::gpu
