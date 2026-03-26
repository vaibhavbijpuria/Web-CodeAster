#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace webaster::gpu {

struct ProfileRegionStats {
    double total_seconds{0.0};
    std::uint64_t samples{0};
};

class GPUProfiler {
public:
    static GPUProfiler& instance();

    GPUProfiler(const GPUProfiler&) = delete;
    GPUProfiler& operator=(const GPUProfiler&) = delete;

    void reset();

    void startRegion(const std::string& name, cudaStream_t stream = nullptr);
    void endRegion(const std::string& name, cudaStream_t stream = nullptr);

    void recordGpuMemory();
    std::size_t gpuMemoryCurrentBytes() const { return gpu_mem_current_; }
    std::size_t gpuMemoryPeakBytes() const { return gpu_mem_peak_; }

    void addFlopCount(std::uint64_t flops);
    void addBytesMoved(std::uint64_t bytes);
    std::uint64_t flopCount() const { return flop_counter_; }
    double estimatedBandwidthGBs() const;

    std::string getReport() const;
    std::string exportJson() const;

private:
    GPUProfiler();

    mutable std::recursive_mutex mutex_;
    std::map<std::string, ProfileRegionStats> regions_;
    std::map<std::string, cudaEvent_t> pending_start_;

    std::size_t gpu_mem_current_{0};
    std::size_t gpu_mem_peak_{0};
    std::uint64_t flop_counter_{0};
    std::uint64_t bytes_moved_{0};
    double wall_base_{0.0};
};

class ScopedGpuRegion {
public:
    ScopedGpuRegion(const std::string& name, cudaStream_t stream = nullptr);
    ~ScopedGpuRegion();

    ScopedGpuRegion(const ScopedGpuRegion&) = delete;
    ScopedGpuRegion& operator=(const ScopedGpuRegion&) = delete;

private:
    std::string name_;
    cudaStream_t stream_{nullptr};
};

} // namespace webaster::gpu
