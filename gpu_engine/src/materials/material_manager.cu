#include "material_manager.h"

#include "../core/gpu_memory.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace webaster::gpu {

namespace {

constexpr std::size_t kPropsElasticIso = 2;
constexpr std::size_t kPropsThermalIso = 1;

} // namespace

MaterialManager::MaterialManager() = default;

MaterialManager::~MaterialManager() {
    free_device();
}

void MaterialManager::free_device() {
    device_free(mat_data_);
    device_free(mat_types_);
    mat_data_ = nullptr;
    mat_types_ = nullptr;
}

MaterialManager::MaterialManager(MaterialManager&& other) noexcept
    : mat_data_(other.mat_data_), mat_types_(other.mat_types_), nElements_(other.nElements_),
      propsPerElement_(other.propsPerElement_) {
    other.mat_data_ = nullptr;
    other.mat_types_ = nullptr;
    other.nElements_ = 0;
    other.propsPerElement_ = 0;
}

MaterialManager& MaterialManager::operator=(MaterialManager&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    free_device();
    mat_data_ = other.mat_data_;
    mat_types_ = other.mat_types_;
    nElements_ = other.nElements_;
    propsPerElement_ = other.propsPerElement_;
    other.mat_data_ = nullptr;
    other.mat_types_ = nullptr;
    other.nElements_ = 0;
    other.propsPerElement_ = 0;
    return *this;
}

void MaterialManager::resize(std::size_t nElements) {
    free_device();
    nElements_ = nElements;
    propsPerElement_ = 16;
    if (nElements_ > 0) {
        mat_types_ = static_cast<int*>(device_alloc(nElements_ * sizeof(int)));
        mat_data_ = static_cast<float*>(device_alloc(nElements_ * propsPerElement_ * sizeof(float)));
    }
}

void MaterialManager::setMaterialBlock(int elemBegin, int elemEnd, MaterialType type,
                                       const std::vector<float>& props) {
    if (elemBegin < 0 || elemEnd > static_cast<int>(nElements_) || elemBegin >= elemEnd) {
        throw std::out_of_range("MaterialManager::setMaterialBlock range");
    }
    std::vector<int> types(nElements_);
    std::vector<float> data(nElements_ * propsPerElement_, 0.f);
    if (mat_types_) {
        memcpy_d2h_sync(types.data(), mat_types_, nElements_ * sizeof(int));
    }
    if (mat_data_) {
        memcpy_d2h_sync(data.data(), mat_data_, data.size() * sizeof(float));
    }
    for (int e = elemBegin; e < elemEnd; ++e) {
        types[static_cast<std::size_t>(e)] = static_cast<int>(type);
        std::size_t base = static_cast<std::size_t>(e) * propsPerElement_;
        if (type == MaterialType::ElasticIsotropic) {
            if (props.size() < 2) {
                throw std::invalid_argument("Elastic isotropic requires E, nu");
            }
            data[base + 0] = props[0];
            data[base + 1] = props[1];
        } else if (type == MaterialType::ThermalIsotropic) {
            if (props.size() < 1) {
                throw std::invalid_argument("Thermal isotropic requires k");
            }
            data[base + 0] = props[0];
        }
    }
    memcpy_h2d_sync(mat_types_, types.data(), nElements_ * sizeof(int));
    memcpy_h2d_sync(mat_data_, data.data(), data.size() * sizeof(float));
}

void MaterialManager::copyMaterialDataToDevice(const std::vector<float>& host) {
    if (host.size() != nElements_ * propsPerElement_) {
        throw std::invalid_argument("MaterialManager::copyMaterialDataToDevice size mismatch");
    }
    memcpy_h2d_sync(mat_data_, host.data(), host.size() * sizeof(float));
}

void MaterialManager::getMaterialHost(int elemId, std::vector<float>& props) {
    if (elemId < 0 || static_cast<std::size_t>(elemId) >= nElements_) {
        throw std::out_of_range("MaterialManager::getMaterialHost");
    }
    props.resize(propsPerElement_);
    memcpy_d2h_sync(props.data(), mat_data_ + static_cast<std::size_t>(elemId) * propsPerElement_,
                    propsPerElement_ * sizeof(float));
}

} // namespace webaster::gpu
