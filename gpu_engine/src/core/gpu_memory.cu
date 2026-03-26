#include "gpu_memory.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace webaster::gpu {

namespace {

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

} // namespace

GPUMemoryPool::GPUMemoryPool(std::size_t initialBytes) {
    if (initialBytes > 0) {
        CUDA_CHECK(cudaMalloc(&base_, initialBytes));
        capacity_ = initialBytes;
    }
}

GPUMemoryPool::~GPUMemoryPool() {
    if (base_) {
        cudaFree(base_);
        base_ = nullptr;
    }
}

GPUMemoryPool::GPUMemoryPool(GPUMemoryPool&& other) noexcept
    : base_(other.base_), capacity_(other.capacity_), offset_(other.offset_), used_(other.used_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
    other.used_ = 0;
}

GPUMemoryPool& GPUMemoryPool::operator=(GPUMemoryPool&& other) noexcept {
    if (this != &other) {
        if (base_) {
            cudaFree(base_);
        }
        base_ = other.base_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        used_ = other.used_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.used_ = 0;
    }
    return *this;
}

void GPUMemoryPool::grow(std::size_t minExtra) {
    std::size_t newCap = std::max(capacity_ * 2, capacity_ + minExtra);
    std::uint8_t* newBase = nullptr;
    CUDA_CHECK(cudaMalloc(&newBase, newCap));
    if (base_ && offset_ > 0) {
        CUDA_CHECK(cudaMemcpy(newBase, base_, offset_, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaFree(base_));
    }
    base_ = newBase;
    capacity_ = newCap;
}

void* GPUMemoryPool::allocate(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) {
        return nullptr;
    }
    std::size_t start = align_up(offset_, alignment);
    if (start + bytes > capacity_) {
        grow(start + bytes - capacity_);
        start = align_up(offset_, alignment);
    }
    void* out = base_ + start;
    offset_ = start + bytes;
    used_ = std::max(used_, offset_);
    return out;
}

void GPUMemoryPool::deallocate(void* /*ptr*/, std::size_t /*bytes*/) {
    // Bump allocator: individual deallocation not tracked; use reset() for full recycle.
}

void GPUMemoryPool::reset() {
    offset_ = 0;
    used_ = 0;
}

void* device_alloc(std::size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    return p;
}

void device_free(void* ptr) {
    if (ptr) {
        CUDA_CHECK(cudaFree(ptr));
    }
}

void* pinned_host_alloc(std::size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    void* p = nullptr;
    CUDA_CHECK(cudaMallocHost(&p, bytes));
    return p;
}

void pinned_host_free(void* ptr) {
    if (ptr) {
        CUDA_CHECK(cudaFreeHost(ptr));
    }
}

void memcpy_h2d_async(void* dstDevice, const void* srcHost, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) {
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(dstDevice, srcHost, bytes, cudaMemcpyHostToDevice, stream));
}

void memcpy_d2h_async(void* dstHost, const void* srcDevice, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) {
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(dstHost, srcDevice, bytes, cudaMemcpyDeviceToHost, stream));
}

void memcpy_d2d_async(void* dst, const void* src, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) {
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
}

void memcpy_h2d_sync(void* dstDevice, const void* srcHost, std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    CUDA_CHECK(cudaMemcpy(dstDevice, srcHost, bytes, cudaMemcpyHostToDevice));
}

void memcpy_d2h_sync(void* dstHost, const void* srcDevice, std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    CUDA_CHECK(cudaMemcpy(dstHost, srcDevice, bytes, cudaMemcpyDeviceToHost));
}

void memcpy_d2d_sync(void* dst, const void* src, std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
}

} // namespace webaster::gpu
