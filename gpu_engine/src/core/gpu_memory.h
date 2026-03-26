#pragma once

#include "error_handler.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

class GPUMemoryPool {
public:
    explicit GPUMemoryPool(std::size_t initialBytes = 64ull * 1024 * 1024);
    ~GPUMemoryPool();

    GPUMemoryPool(const GPUMemoryPool&) = delete;
    GPUMemoryPool& operator=(const GPUMemoryPool&) = delete;

    GPUMemoryPool(GPUMemoryPool&& other) noexcept;
    GPUMemoryPool& operator=(GPUMemoryPool&& other) noexcept;

    void* allocate(std::size_t bytes, std::size_t alignment = 256);
    void deallocate(void* ptr, std::size_t bytes);
    void reset();

    std::size_t getUsed() const { return used_; }
    std::size_t getFree() const { return capacity_ > used_ ? capacity_ - used_ : 0; }
    std::size_t getCapacity() const { return capacity_; }

private:
    void grow(std::size_t minExtra);

    std::uint8_t* base_{nullptr};
    std::size_t capacity_{0};
    std::size_t offset_{0};
    std::size_t used_{0};
};

void* device_alloc(std::size_t bytes);
void device_free(void* ptr);

void* pinned_host_alloc(std::size_t bytes);
void pinned_host_free(void* ptr);

void memcpy_h2d_async(void* dstDevice, const void* srcHost, std::size_t bytes, cudaStream_t stream = 0);
void memcpy_d2h_async(void* dstHost, const void* srcDevice, std::size_t bytes, cudaStream_t stream = 0);
void memcpy_d2d_async(void* dst, const void* src, std::size_t bytes, cudaStream_t stream = 0);

void memcpy_h2d_sync(void* dstDevice, const void* srcHost, std::size_t bytes);
void memcpy_d2h_sync(void* dstHost, const void* srcDevice, std::size_t bytes);
void memcpy_d2d_sync(void* dst, const void* src, std::size_t bytes);

} // namespace webaster::gpu
