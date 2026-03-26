#include "../analysis/linear_static.h"
#include "../analysis/modal.h"
#include "../analysis/nonlinear_static.h"
#include "../analysis/thermal_steady.h"
#include "../core/dense_vector.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void register_results(py::module_& m) {
    py::class_<webaster::gpu::DenseVector>(m, "DenseVector")
        .def(py::init<>())
        .def(py::init<std::size_t>())
        .def("size", &webaster::gpu::DenseVector::size)
        .def("to_numpy", &webaster::gpu::DenseVector::to_numpy)
        .def_static("from_numpy", &webaster::gpu::DenseVector::from_numpy);

    py::class_<webaster::gpu::LinearStaticResult>(m, "LinearStaticResult")
        .def_readonly("displacement", &webaster::gpu::LinearStaticResult::displacement)
        .def_readonly("stress", &webaster::gpu::LinearStaticResult::stress)
        .def_readonly("strain", &webaster::gpu::LinearStaticResult::strain)
        .def_readonly("vonMises", &webaster::gpu::LinearStaticResult::vonMises)
        .def_readonly("solverIterations", &webaster::gpu::LinearStaticResult::solverIterations)
        .def_readonly("solverResidual", &webaster::gpu::LinearStaticResult::solverResidual)
        .def_readonly("assemblyTime_ms", &webaster::gpu::LinearStaticResult::assemblyTime_ms)
        .def_readonly("solveTime_ms", &webaster::gpu::LinearStaticResult::solveTime_ms)
        .def_readonly("postProcessTime_ms", &webaster::gpu::LinearStaticResult::postProcessTime_ms);

    py::class_<webaster::gpu::ThermalSteadyResult>(m, "ThermalSteadyResult")
        .def_readonly("temperature", &webaster::gpu::ThermalSteadyResult::temperature)
        .def_readonly("heatFlux", &webaster::gpu::ThermalSteadyResult::heatFlux)
        .def_readonly("solverIterations", &webaster::gpu::ThermalSteadyResult::solverIterations)
        .def_readonly("solverResidual", &webaster::gpu::ThermalSteadyResult::solverResidual)
        .def_readonly("assemblyTime_ms", &webaster::gpu::ThermalSteadyResult::assemblyTime_ms)
        .def_readonly("solveTime_ms", &webaster::gpu::ThermalSteadyResult::solveTime_ms);

    py::class_<webaster::gpu::ModalResult>(m, "ModalResult")
        .def_readonly("eigenvalues", &webaster::gpu::ModalResult::eigenvalues)
        .def_readonly("eigenvectors", &webaster::gpu::ModalResult::eigenvectors)
        .def_readonly("massParticipation", &webaster::gpu::ModalResult::massParticipation)
        .def_readonly("iterationsUsed", &webaster::gpu::ModalResult::iterationsUsed);

    py::class_<webaster::gpu::NonlinearStaticAnalysis::StepResult>(m, "NonlinearStepResult")
        .def_readonly("displacement", &webaster::gpu::NonlinearStaticAnalysis::StepResult::displacement)
        .def_readonly("loadFactor", &webaster::gpu::NonlinearStaticAnalysis::StepResult::loadFactor)
        .def_readonly("newtonIterations", &webaster::gpu::NonlinearStaticAnalysis::StepResult::newtonIterations)
        .def_readonly("residualNorm", &webaster::gpu::NonlinearStaticAnalysis::StepResult::residualNorm)
        .def_readonly("converged", &webaster::gpu::NonlinearStaticAnalysis::StepResult::converged);

    py::class_<webaster::gpu::NonlinearStaticResult>(m, "NonlinearStaticResult")
        .def_readonly("steps", &webaster::gpu::NonlinearStaticResult::steps)
        .def_readonly("finalDisplacement", &webaster::gpu::NonlinearStaticResult::finalDisplacement)
        .def_readonly("finalStress", &webaster::gpu::NonlinearStaticResult::finalStress)
        .def_readonly("totalTime_ms", &webaster::gpu::NonlinearStaticResult::totalTime_ms);
}
