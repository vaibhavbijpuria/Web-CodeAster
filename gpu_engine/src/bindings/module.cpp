#include "../analysis/linear_static.h"
#include "../assembly/assembly_manager.h"
#include "../core/device_manager.h"
#include "../elements/shape_functions.h"

#include <pybind11/pybind11.h>

namespace py = pybind11;

void register_mesh(py::module_& m);
void register_materials(py::module_& m);
void register_solvers(py::module_& m);
void register_analysis(py::module_& m);
void register_results(py::module_& m);

PYBIND11_MODULE(webaster_gpu, m) {
    m.doc() = "WebAster GPU finite element engine — extended CUDA solvers, analysis drivers, and mesh tools";

    py::enum_<webaster::gpu::ElementType>(m, "ElementType")
        .value("UNKNOWN", webaster::gpu::ElementType::UNKNOWN)
        .value("SEG2", webaster::gpu::ElementType::SEG2)
        .value("SEG3", webaster::gpu::ElementType::SEG3)
        .value("TRIA3", webaster::gpu::ElementType::TRIA3)
        .value("TRIA6", webaster::gpu::ElementType::TRIA6)
        .value("QUAD4", webaster::gpu::ElementType::QUAD4)
        .value("QUAD8", webaster::gpu::ElementType::QUAD8)
        .value("QUAD9", webaster::gpu::ElementType::QUAD9)
        .value("TETRA4", webaster::gpu::ElementType::TETRA4)
        .value("TETRA10", webaster::gpu::ElementType::TETRA10)
        .value("HEXA8", webaster::gpu::ElementType::HEXA8)
        .value("HEXA20", webaster::gpu::ElementType::HEXA20)
        .value("PENTA6", webaster::gpu::ElementType::PENTA6)
        .value("PENTA15", webaster::gpu::ElementType::PENTA15)
        .value("PYRA5", webaster::gpu::ElementType::PYRA5)
        .value("PYRA13", webaster::gpu::ElementType::PYRA13)
        .export_values();

    py::enum_<webaster::gpu::AnalysisType>(m, "AnalysisType")
        .value("STATIC_3D", webaster::gpu::AnalysisType::STATIC_3D)
        .value("STATIC_2D_PLANE_STRESS", webaster::gpu::AnalysisType::STATIC_2D_PLANE_STRESS)
        .value("STATIC_2D_PLANE_STRAIN", webaster::gpu::AnalysisType::STATIC_2D_PLANE_STRAIN)
        .value("THERMAL", webaster::gpu::AnalysisType::THERMAL)
        .value("MODAL", webaster::gpu::AnalysisType::MODAL)
        .export_values();

    py::enum_<webaster::gpu::SolverType>(m, "SolverType")
        .value("CG", webaster::gpu::SolverType::CG)
        .value("PCG_JACOBI", webaster::gpu::SolverType::PCG_JACOBI)
        .value("PCG_ILU", webaster::gpu::SolverType::PCG_ILU)
        .value("PCG_SSOR", webaster::gpu::SolverType::PCG_SSOR)
        .value("GMRES", webaster::gpu::SolverType::GMRES)
        .export_values();

    py::enum_<webaster::gpu::BCMethod>(m, "BCMethod")
        .value("PENALTY", webaster::gpu::BCMethod::PENALTY)
        .value("ELIMINATION", webaster::gpu::BCMethod::ELIMINATION)
        .export_values();

    py::enum_<webaster::gpu::BoundaryCondition::Type>(m, "BCType")
        .value("FIXED", webaster::gpu::BoundaryCondition::FIXED)
        .value("DISPLACEMENT", webaster::gpu::BoundaryCondition::DISPLACEMENT)
        .value("SYMMETRY_X", webaster::gpu::BoundaryCondition::SYMMETRY_X)
        .value("SYMMETRY_Y", webaster::gpu::BoundaryCondition::SYMMETRY_Y)
        .value("SYMMETRY_Z", webaster::gpu::BoundaryCondition::SYMMETRY_Z)
        .value("TEMPERATURE", webaster::gpu::BoundaryCondition::TEMPERATURE)
        .export_values();

    py::enum_<webaster::gpu::LoadCondition::Type>(m, "LoadType")
        .value("NODAL_FORCE", webaster::gpu::LoadCondition::NODAL_FORCE)
        .value("BODY_FORCE", webaster::gpu::LoadCondition::BODY_FORCE)
        .value("SURFACE_PRESSURE", webaster::gpu::LoadCondition::SURFACE_PRESSURE)
        .value("GRAVITY", webaster::gpu::LoadCondition::GRAVITY)
        .value("THERMAL_LOAD", webaster::gpu::LoadCondition::THERMAL_LOAD)
        .export_values();

    py::class_<webaster::gpu::DeviceManager>(m, "DeviceManager")
        .def_static("instance", &webaster::gpu::DeviceManager::instance, py::return_value_policy::reference)
        .def("detect_devices", &webaster::gpu::DeviceManager::detectDevices)
        .def("select_device", &webaster::gpu::DeviceManager::selectDevice)
        .def("get_device_info", &webaster::gpu::DeviceManager::getDeviceInfo, py::arg("id") = -1)
        .def("get_device_count", &webaster::gpu::DeviceManager::getDeviceCount)
        .def("is_available", &webaster::gpu::DeviceManager::isAvailable)
        .def("list_devices", &webaster::gpu::DeviceManager::listDevices);

    py::class_<webaster::gpu::DeviceInfo>(m, "DeviceInfo")
        .def_readonly("id", &webaster::gpu::DeviceInfo::id)
        .def_readonly("name", &webaster::gpu::DeviceInfo::name)
        .def_readonly("major", &webaster::gpu::DeviceInfo::major)
        .def_readonly("minor", &webaster::gpu::DeviceInfo::minor)
        .def_readonly("totalMemory", &webaster::gpu::DeviceInfo::totalMemory)
        .def_readonly("freeMemory", &webaster::gpu::DeviceInfo::freeMemory);

    register_mesh(m);
    register_materials(m);
    register_solvers(m);
    register_analysis(m);
    register_results(m);
}
