#include "device_manager.h"

#include "error_handler.h"

#include <sstream>
#include <stdexcept>

namespace webaster::gpu {

DeviceManager::DeviceManager() {
    refreshList();
}

DeviceManager& DeviceManager::instance() {
    static DeviceManager mgr;
    return mgr;
}

void DeviceManager::refreshList() {
    devices_.clear();
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        return;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    for (int i = 0; i < count; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        DeviceInfo info;
        info.id = i;
        info.name = prop.name;
        info.major = prop.major;
        info.minor = prop.minor;
        info.totalMemory = static_cast<std::size_t>(prop.totalGlobalMem);
        std::size_t freeB = 0;
        std::size_t totalB = 0;
        CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
        info.freeMemory = freeB;
        devices_.push_back(std::move(info));
    }
    CUDA_CHECK(cudaSetDevice(prev));
}

int DeviceManager::detectDevices() {
    refreshList();
    return static_cast<int>(devices_.size());
}

void DeviceManager::selectDevice(int id) {
    if (id < 0 || id >= static_cast<int>(devices_.size())) {
        throw std::out_of_range("DeviceManager::selectDevice invalid id");
    }
    CUDA_CHECK(cudaSetDevice(id));
    active_ = id;
}

DeviceInfo DeviceManager::getDeviceInfo(int id) const {
    if (devices_.empty()) {
        return DeviceInfo{};
    }
    int use = (id < 0) ? active_ : id;
    if (use < 0 || use >= static_cast<int>(devices_.size())) {
        throw std::out_of_range("DeviceManager::getDeviceInfo");
    }
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    CUDA_CHECK(cudaSetDevice(use));
    std::size_t freeB = 0;
    std::size_t totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    DeviceInfo info = devices_[static_cast<std::size_t>(use)];
    info.freeMemory = freeB;
    info.totalMemory = totalB;
    CUDA_CHECK(cudaSetDevice(prev));
    return info;
}

} // namespace webaster::gpu
