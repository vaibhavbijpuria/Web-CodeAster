#include "profiler.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace webaster::gpu {

namespace {

double wallNowSeconds() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double>(clock::now() - t0).count();
}

} // namespace

GPUProfiler::GPUProfiler() : wall_base_(wallNowSeconds()) {}

GPUProfiler& GPUProfiler::instance() {
    static GPUProfiler p;
    return p;
}

void GPUProfiler::reset() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    regions_.clear();
    for (auto& kv : pending_start_) {
        cudaEventDestroy(kv.second);
    }
    pending_start_.clear();
    gpu_mem_current_ = 0;
    gpu_mem_peak_ = 0;
    flop_counter_ = 0;
    bytes_moved_ = 0;
    wall_base_ = wallNowSeconds();
}

void GPUProfiler::startRegion(const std::string& name, cudaStream_t stream) {
    cudaEvent_t ev{};
    cudaEventCreateWithFlags(&ev, cudaEventDefault);
    cudaEventRecord(ev, stream);
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    pending_start_[name] = ev;
}

void GPUProfiler::endRegion(const std::string& name, cudaStream_t stream) {
    cudaEvent_t end{};
    cudaEventCreateWithFlags(&end, cudaEventDefault);
    cudaEventRecord(end, stream);
    cudaEventSynchronize(end);
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = pending_start_.find(name);
    if (it == pending_start_.end()) {
        cudaEventDestroy(end);
        return;
    }
    cudaEvent_t start = it->second;
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, end);
    ProfileRegionStats& st = regions_[name];
    st.total_seconds += static_cast<double>(ms) * 1e-3;
    st.samples += 1;
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    pending_start_.erase(it);
}

void GPUProfiler::recordGpuMemory() {
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    gpu_mem_current_ = total_b - free_b;
    if (gpu_mem_current_ > gpu_mem_peak_) {
        gpu_mem_peak_ = gpu_mem_current_;
    }
}

void GPUProfiler::addFlopCount(std::uint64_t flops) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    flop_counter_ += flops;
}

void GPUProfiler::addBytesMoved(std::uint64_t bytes) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    bytes_moved_ += bytes;
}

double GPUProfiler::estimatedBandwidthGBs() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    double t = wallNowSeconds() - wall_base_;
    if (t <= 1e-12) {
        return 0.0;
    }
    double gb = static_cast<double>(bytes_moved_) / (1024.0 * 1024.0 * 1024.0);
    return gb / t;
}

std::string GPUProfiler::getReport() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    double total = 1e-12;
    for (const auto& kv : regions_) {
        total += kv.second.total_seconds;
    }
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "GPUProfiler regions (cudaEvent timing)\n";
    os << std::setw(32) << "name" << std::setw(14) << "time_s" << std::setw(12) << "pct" << std::setw(12) << "samples"
       << "\n";
    for (const auto& kv : regions_) {
        double pct = 100.0 * kv.second.total_seconds / total;
        os << std::setw(32) << kv.first << std::setw(14) << kv.second.total_seconds << std::setw(12) << pct
           << std::setw(12) << kv.second.samples << "\n";
    }
    os << "GPU memory current (bytes): " << gpu_mem_current_ << "\n";
    os << "GPU memory peak (bytes):    " << gpu_mem_peak_ << "\n";
    os << "FLOP counter:               " << flop_counter_ << "\n";
    os << "Bytes moved (tracked):      " << bytes_moved_ << "\n";
    os << "Est. bandwidth (GB/s):      " << estimatedBandwidthGBs() << "\n";
    return os.str();
}

std::string GPUProfiler::exportJson() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    std::ostringstream os;
    os << "{";
    os << "\"regions\":[";
    bool first = true;
    double total = 1e-12;
    for (const auto& kv : regions_) {
        total += kv.second.total_seconds;
    }
    for (const auto& kv : regions_) {
        if (!first) {
            os << ",";
        }
        first = false;
        double pct = 100.0 * kv.second.total_seconds / total;
        os << "{\"name\":\"" << kv.first << "\",\"total_seconds\":" << kv.second.total_seconds << ",\"samples\":"
           << kv.second.samples << ",\"percent\":" << pct << "}";
    }
    os << "],";
    os << "\"gpu_memory_current_bytes\":" << gpu_mem_current_ << ",";
    os << "\"gpu_memory_peak_bytes\":" << gpu_mem_peak_ << ",";
    os << "\"flop_count\":" << flop_counter_ << ",";
    os << "\"bytes_moved\":" << bytes_moved_;
    os << "}";
    return os.str();
}

ScopedGpuRegion::ScopedGpuRegion(const std::string& name, cudaStream_t stream) : name_(name), stream_(stream) {
    GPUProfiler::instance().startRegion(name_, stream_);
}

ScopedGpuRegion::~ScopedGpuRegion() {
    GPUProfiler::instance().endRegion(name_, stream_);
}

} // namespace webaster::gpu
