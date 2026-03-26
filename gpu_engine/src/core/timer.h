#pragma once

#include <cuda_runtime.h>

namespace webaster::gpu {

class GPUTimer {
public:
    GPUTimer();
    ~GPUTimer();

    GPUTimer(const GPUTimer&) = delete;
    GPUTimer& operator=(const GPUTimer&) = delete;

    GPUTimer(GPUTimer&& other) noexcept;
    GPUTimer& operator=(GPUTimer&& other) noexcept;

    void start(cudaStream_t stream = 0);
    void stop(cudaStream_t stream = 0);
    float elapsed_ms() const;

private:
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
    bool created_{false};
};

class ScopedTimer {
public:
    explicit ScopedTimer(GPUTimer& t, cudaStream_t stream = 0);
    ~ScopedTimer();

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    GPUTimer* timer_{nullptr};
    cudaStream_t stream_{0};
};

} // namespace webaster::gpu
