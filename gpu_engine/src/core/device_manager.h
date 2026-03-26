#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <vector>

namespace webaster::gpu {

struct DeviceInfo {
    int id{-1};
    std::string name;
    int major{0};
    int minor{0};
    std::size_t totalMemory{0};
    std::size_t freeMemory{0};
};

class DeviceManager {
public:
    static DeviceManager& instance();

    int detectDevices();
    void selectDevice(int id);
    DeviceInfo getDeviceInfo(int id = -1) const;

    int getDeviceCount() const { return static_cast<int>(devices_.size()); }
    bool isAvailable() const { return !devices_.empty(); }

    std::vector<DeviceInfo> listDevices() const { return devices_; }

    DeviceManager(const DeviceManager&) = delete;
    DeviceManager& operator=(const DeviceManager&) = delete;

private:
    DeviceManager();
    void refreshList();

    std::vector<DeviceInfo> devices_;
    int active_{0};
};

} // namespace webaster::gpu
