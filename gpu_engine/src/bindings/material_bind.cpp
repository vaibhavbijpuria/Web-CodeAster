#include "../materials/material_manager.h"

#include <pybind11/pybind11.h>

namespace py = pybind11;

void register_materials(py::module_& m) {
    py::enum_<webaster::gpu::MaterialType>(m, "MaterialType")
        .value("ElasticIsotropic", webaster::gpu::MaterialType::ElasticIsotropic)
        .value("ElasticOrthotropic", webaster::gpu::MaterialType::ElasticOrthotropic)
        .value("ThermalIsotropic", webaster::gpu::MaterialType::ThermalIsotropic);

    py::class_<webaster::gpu::MaterialManager>(m, "MaterialManager")
        .def(py::init<>())
        .def("resize", &webaster::gpu::MaterialManager::resize);
}
