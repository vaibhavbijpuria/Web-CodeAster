#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace webaster::gpu {

enum class MaterialType : int { ElasticIsotropic = 0, ElasticOrthotropic = 1, ThermalIsotropic = 2 };

class MaterialManager {
public:
    MaterialManager();
    ~MaterialManager();

    MaterialManager(const MaterialManager&) = delete;
    MaterialManager& operator=(const MaterialManager&) = delete;

    MaterialManager(MaterialManager&& other) noexcept;
    MaterialManager& operator=(MaterialManager&& other) noexcept;

    void resize(std::size_t nElements);

    void setMaterialBlock(int elemBegin, int elemEnd, MaterialType type, const std::vector<float>& props);

    void copyMaterialDataToDevice(const std::vector<float>& host);

    const float* materialData() const { return mat_data_; }
    const int* materialTypes() const { return mat_types_; }
    std::size_t elementCount() const { return nElements_; }

    void getMaterialHost(int elemId, std::vector<float>& props);

private:
    void free_device();

    float* mat_data_{nullptr};
    int* mat_types_{nullptr};
    std::size_t nElements_{0};
    std::size_t propsPerElement_{0};
};

} // namespace webaster::gpu
