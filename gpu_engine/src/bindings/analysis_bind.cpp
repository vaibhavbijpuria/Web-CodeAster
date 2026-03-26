#include "../analysis/buckling.h"
#include "../analysis/dynamic_explicit.h"
#include "../analysis/harmonic_response.h"
#include "../analysis/linear_static.h"
#include "../analysis/modal.h"
#include "../analysis/nonlinear_static.h"
#include "../analysis/thermal_steady.h"
#include "../analysis/thermal_transient.h"
#include "../analysis/thermo_mechanical.h"
#include "../assembly/assembly_manager.h"
#include "../core/dense_vector.h"
#include "../mesh/gpu_mesh.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void register_analysis(py::module_& m) {
    py::enum_<webaster::gpu::HarmonicResponseMethod>(m, "HarmonicResponseMethod")
        .value("DIRECT", webaster::gpu::HarmonicResponseMethod::DIRECT)
        .value("MODAL_SUPERPOSITION", webaster::gpu::HarmonicResponseMethod::MODAL_SUPERPOSITION)
        .export_values();

    py::enum_<webaster::gpu::ThermalTimeStepMode>(m, "ThermalTimeStepMode")
        .value("FIXED", webaster::gpu::ThermalTimeStepMode::FIXED)
        .value("ADAPTIVE_BASIC", webaster::gpu::ThermalTimeStepMode::ADAPTIVE_BASIC)
        .export_values();

    py::class_<webaster::gpu::LinearStaticAnalysis>(m, "LinearStaticAnalysis")
        .def(py::init<>())
        .def("set_solver_type", &webaster::gpu::LinearStaticAnalysis::setSolverType)
        .def("set_tolerance", &webaster::gpu::LinearStaticAnalysis::setTolerance)
        .def("set_max_iterations", &webaster::gpu::LinearStaticAnalysis::setMaxIterations)
        .def("set_analysis_type", &webaster::gpu::LinearStaticAnalysis::setAnalysisType)
        .def(
            "solve",
            [](webaster::gpu::LinearStaticAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials,
               const std::vector<webaster::gpu::BoundaryCondition>& bcs,
               const std::vector<webaster::gpu::LoadCondition>& loads) {
                auto r = self.solve(mesh, materials, bcs, loads);
                py::dict out;
                out["displacement"] = r.displacement.to_numpy();
                out["stress"] = py::array(py::cast(r.stress));
                out["strain"] = py::array(py::cast(r.strain));
                out["vonMises"] = py::array(py::cast(r.vonMises));
                out["solverIterations"] = r.solverIterations;
                out["solverResidual"] = r.solverResidual;
                out["assemblyTime_ms"] = r.assemblyTime_ms;
                out["solveTime_ms"] = r.solveTime_ms;
                out["postProcessTime_ms"] = r.postProcessTime_ms;
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("bcs"), py::arg("loads"));

    py::class_<webaster::gpu::ThermalSteadyAnalysis>(m, "ThermalSteadyAnalysis")
        .def(py::init<>())
        .def("set_tolerance", &webaster::gpu::ThermalSteadyAnalysis::setTolerance)
        .def("set_max_iterations", &webaster::gpu::ThermalSteadyAnalysis::setMaxIterations)
        .def(
            "solve",
            [](webaster::gpu::ThermalSteadyAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials,
               const std::vector<webaster::gpu::BoundaryCondition>& bcs,
               const std::vector<webaster::gpu::LoadCondition>& loads) {
                auto r = self.solve(mesh, materials, bcs, loads);
                py::dict out;
                out["temperature"] = r.temperature.to_numpy();
                out["heatFlux"] = py::array(py::cast(r.heatFlux));
                out["solverIterations"] = r.solverIterations;
                out["solverResidual"] = r.solverResidual;
                out["assemblyTime_ms"] = r.assemblyTime_ms;
                out["solveTime_ms"] = r.solveTime_ms;
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("bcs"), py::arg("loads"));

    py::class_<webaster::gpu::ThermalTransientAnalysis>(m, "ThermalTransientAnalysis")
        .def(py::init<>())
        .def("set_tolerance", &webaster::gpu::ThermalTransientAnalysis::setTolerance)
        .def("set_max_iterations", &webaster::gpu::ThermalTransientAnalysis::setMaxIterations)
        .def("set_fixed_time_step", &webaster::gpu::ThermalTransientAnalysis::setFixedTimeStep)
        .def("set_time_step_mode", &webaster::gpu::ThermalTransientAnalysis::setTimeStepMode)
        .def("set_nonlinear_enabled", &webaster::gpu::ThermalTransientAnalysis::setNonlinearEnabled)
        .def(
            "solve",
            [](webaster::gpu::ThermalTransientAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials,
               const std::vector<webaster::gpu::BoundaryCondition>& bcs,
               const std::vector<webaster::gpu::LoadCondition>& loads, float tEnd) {
                auto r = self.solve(mesh, materials, bcs, loads, tEnd);
                py::dict out;
                out["finalTemperature"] = r.finalTemperature.to_numpy();
                out["totalLinearSolves"] = r.totalLinearSolves;
                out["totalNonlinearIterations"] = r.totalNonlinearIterations;
                out["assemblyTime_ms"] = r.assemblyTime_ms;
                out["solveTime_ms"] = r.solveTime_ms;
                out["convergedNonlinear"] = r.convergedNonlinear;
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("bcs"), py::arg("loads"), py::arg("t_end"));

    py::class_<webaster::gpu::ModalAnalysis>(m, "ModalAnalysis")
        .def(py::init<>())
        .def("set_tolerance", &webaster::gpu::ModalAnalysis::setTolerance)
        .def("set_max_iterations", &webaster::gpu::ModalAnalysis::setMaxIterations)
        .def("set_shift", &webaster::gpu::ModalAnalysis::setShift)
        .def(
            "solve",
            [](webaster::gpu::ModalAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials, int numModes) {
                auto r = self.solve(mesh, materials, numModes);
                py::dict out;
                out["eigenvalues"] = py::array(py::cast(r.eigenvalues));
                out["massParticipation"] = py::array(py::cast(r.massParticipation));
                out["iterationsUsed"] = r.iterationsUsed;
                py::list modes;
                for (auto& ev : r.eigenvectors) {
                    modes.append(ev.to_numpy());
                }
                out["mode_shapes"] = modes;
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("num_modes"));

    py::class_<webaster::gpu::NonlinearStaticAnalysis>(m, "NonlinearStaticAnalysis")
        .def(py::init<>())
        .def(
            "solve",
            [](webaster::gpu::NonlinearStaticAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials,
               const std::vector<webaster::gpu::BoundaryCondition>& bcs,
               const std::vector<webaster::gpu::LoadCondition>& loads) {
                auto r = self.solve(mesh, materials, bcs, loads);
                py::dict out;
                out["finalDisplacement"] = r.finalDisplacement.to_numpy();
                out["finalStress"] = py::array(py::cast(r.finalStress));
                out["totalTime_ms"] = r.totalTime_ms;
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("bcs"), py::arg("loads"));

    py::class_<webaster::gpu::DynamicExplicitAnalysis>(m, "DynamicExplicitAnalysis")
        .def(py::init<>())
        .def("set_config", &webaster::gpu::DynamicExplicitAnalysis::setConfig)
        .def(
            "solve",
            [](webaster::gpu::DynamicExplicitAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials,
               const std::vector<webaster::gpu::BoundaryCondition>& bcs,
               const std::vector<webaster::gpu::LoadCondition>& loads) {
                auto r = self.solve(mesh, materials, bcs, loads);
                py::dict out;
                out["criticalTimeStep"] = r.criticalTimeStep;
                out["usedTimeStep"] = r.usedTimeStep;
                out["stepsTaken"] = r.stepsTaken;
                out["totalWallTime_ms"] = r.totalWallTime_ms;
                py::list hist;
                for (auto& d : r.displacementHistory) {
                    hist.append(d.to_numpy());
                }
                out["displacementHistory"] = hist;
                out["timeStamps"] = py::array(py::cast(r.timeStamps));
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("bcs"), py::arg("loads"));

    py::class_<webaster::gpu::BucklingAnalysis>(m, "BucklingAnalysis")
        .def(py::init<>())
        .def("set_tolerance", &webaster::gpu::BucklingAnalysis::setTolerance)
        .def("set_max_iterations", &webaster::gpu::BucklingAnalysis::setMaxIterations)
        .def("set_shift", &webaster::gpu::BucklingAnalysis::setShift)
        .def(
            "solve",
            [](webaster::gpu::BucklingAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials,
               const std::vector<std::vector<float>>& stress) {
                auto r = self.solve(mesh, materials, stress);
                py::dict out;
                out["loadFactors"] = py::array(py::cast(r.loadFactors));
                out["residualNorm"] = r.residualNorm;
                out["iterationsUsed"] = r.iterationsUsed;
                py::list modes;
                for (auto& ev : r.modeShapes) {
                    modes.append(ev.to_numpy());
                }
                out["mode_shapes"] = modes;
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("element_stress_voigt"));

    py::class_<webaster::gpu::HarmonicResponseAnalysis>(m, "HarmonicResponseAnalysis")
        .def(py::init<>())
        .def("set_method", &webaster::gpu::HarmonicResponseAnalysis::setMethod)
        .def("set_rayleigh_damping", &webaster::gpu::HarmonicResponseAnalysis::setRayleighDamping)
        .def("set_frequency_sweep", &webaster::gpu::HarmonicResponseAnalysis::setFrequencySweep)
        .def(
            "solve",
            [](webaster::gpu::HarmonicResponseAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials,
               const std::vector<webaster::gpu::BoundaryCondition>& bcs,
               const std::vector<webaster::gpu::LoadCondition>& loads) {
                auto r = self.solve(mesh, materials, bcs, loads);
                py::dict out;
                out["frequenciesHz"] = py::array(py::cast(r.frequenciesHz));
                out["assemblyTime_ms"] = r.assemblyTime_ms;
                out["solveTime_ms"] = r.solveTime_ms;
                py::list samples;
                for (auto& s : r.samples) {
                    py::dict sd;
                    sd["frequencyHz"] = s.frequencyHz;
                    sd["magnitude"] = py::array(py::cast(s.magnitude));
                    sd["phaseRad"] = py::array(py::cast(s.phaseRad));
                    samples.append(sd);
                }
                out["samples"] = samples;
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("bcs"), py::arg("loads"));

    py::class_<webaster::gpu::ThermoMechanicalAnalysis>(m, "ThermoMechanicalAnalysis")
        .def(py::init<>())
        .def("set_thermal_tolerance", &webaster::gpu::ThermoMechanicalAnalysis::setThermalTolerance)
        .def("set_mechanical_tolerance", &webaster::gpu::ThermoMechanicalAnalysis::setMechanicalTolerance)
        .def("set_iterative_coupling", &webaster::gpu::ThermoMechanicalAnalysis::setIterativeCoupling)
        .def(
            "solve",
            [](webaster::gpu::ThermoMechanicalAnalysis& self, const webaster::gpu::GPUMesh& mesh,
               const webaster::gpu::MaterialManager& materials,
               const std::vector<webaster::gpu::BoundaryCondition>& thermal_bcs,
               const std::vector<webaster::gpu::BoundaryCondition>& mech_bcs,
               const std::vector<webaster::gpu::LoadCondition>& heat_loads,
               const std::vector<webaster::gpu::LoadCondition>& mech_loads) {
                auto r = self.solve(mesh, materials, thermal_bcs, mech_bcs, heat_loads, mech_loads);
                py::dict out;
                out["temperature"] = r.temperature.to_numpy();
                out["displacement"] = r.displacement.to_numpy();
                out["vonMises"] = py::array(py::cast(r.vonMises));
                out["thermalIterations"] = r.thermalIterations;
                out["mechanicalIterations"] = r.mechanicalIterations;
                out["staggerIterations"] = r.staggerIterations;
                out["thermalTime_ms"] = r.thermalTime_ms;
                out["mechanicalTime_ms"] = r.mechanicalTime_ms;
                out["converged"] = r.converged;
                return out;
            },
            py::arg("mesh"), py::arg("materials"), py::arg("thermal_bcs"), py::arg("mechanical_bcs"),
            py::arg("heat_loads"), py::arg("mech_loads"));

    py::class_<webaster::gpu::BoundaryCondition>(m, "BoundaryCondition")
        .def(py::init<>())
        .def_readwrite("type", &webaster::gpu::BoundaryCondition::type)
        .def_readwrite("nodeIds", &webaster::gpu::BoundaryCondition::nodeIds)
        .def_property(
            "values",
            [](const webaster::gpu::BoundaryCondition& bc) {
                return py::array_t<float>(6, const_cast<float*>(bc.values));
            },
            [](webaster::gpu::BoundaryCondition& bc, py::array_t<float> arr) {
                auto buf = arr.request();
                if (buf.size != 6) {
                    throw std::invalid_argument("BoundaryCondition.values expects length 6");
                }
                std::memcpy(bc.values, buf.ptr, 6 * sizeof(float));
            })
        .def_property(
            "dofMask",
            [](const webaster::gpu::BoundaryCondition& bc) {
                std::vector<bool> m(6);
                for (int i = 0; i < 6; ++i) {
                    m[static_cast<std::size_t>(i)] = bc.dofMask[i];
                }
                return m;
            },
            [](webaster::gpu::BoundaryCondition& bc, const std::vector<bool>& m) {
                for (int i = 0; i < 6; ++i) {
                    bc.dofMask[i] = m[static_cast<std::size_t>(i)];
                }
            });

    py::class_<webaster::gpu::LoadCondition>(m, "LoadCondition")
        .def(py::init<>())
        .def_readwrite("type", &webaster::gpu::LoadCondition::type)
        .def_readwrite("nodeIds", &webaster::gpu::LoadCondition::nodeIds)
        .def_readwrite("elementIds", &webaster::gpu::LoadCondition::elementIds)
        .def_readwrite("values", &webaster::gpu::LoadCondition::values)
        .def_property(
            "direction",
            [](const webaster::gpu::LoadCondition& lc) {
                return py::array_t<float>(3, const_cast<float*>(lc.direction));
            },
            [](webaster::gpu::LoadCondition& lc, py::array_t<float> arr) {
                auto buf = arr.request();
                if (buf.size != 3) {
                    throw std::invalid_argument("LoadCondition.direction expects length 3");
                }
                std::memcpy(lc.direction, buf.ptr, 3 * sizeof(float));
            });

    py::class_<webaster::gpu::AssemblyManager>(m, "AssemblyManager")
        .def(py::init<>())
        .def("assemble_stiffness_matrix", &webaster::gpu::AssemblyManager::assembleStiffnessMatrix)
        .def("assemble_load_vector", &webaster::gpu::AssemblyManager::assembleLoadVector)
        .def("apply_boundary_conditions", &webaster::gpu::AssemblyManager::applyBoundaryConditions,
             py::arg("K"), py::arg("F"), py::arg("bcs"), py::arg("method") = webaster::gpu::BCMethod::PENALTY)
        .def("get_total_dofs", &webaster::gpu::AssemblyManager::getTotalDOFs)
        .def("get_dofs_per_node", &webaster::gpu::AssemblyManager::getDofsPerNode);
}
