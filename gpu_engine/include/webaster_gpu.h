/**
 * WebAster GPU — public umbrella header for the CUDA finite element engine.
 * Requires `src/` on the include path (see CMakeLists.txt).
 */

#pragma once

#include "core/error_handler.h"
#include "core/gpu_memory.h"
#include "core/sparse_matrix.h"
#include "core/dense_vector.h"
#include "core/device_manager.h"
#include "core/timer.h"

#include "mesh/gpu_mesh.h"
#include "mesh/mesh_topology.h"
#include "mesh/mesh_coloring.h"
#include "mesh/mesh_quality.h"

#include "elements/shape_functions.h"
#include "elements/gauss_quadrature.h"
#include "elements/jacobian.h"
#include "elements/strain_displacement.h"

#include "materials/elastic.h"
#include "materials/plasticity.h"
#include "materials/thermal.h"
#include "materials/hyperelastic.h"
#include "materials/material_manager.h"

#include "assembly/assembly_manager.h"

#include "solvers/convergence_monitor.h"

#include "analysis/linear_static.h"
#include "analysis/thermal_steady.h"
#include "analysis/thermal_transient.h"
#include "analysis/modal.h"
#include "analysis/nonlinear_static.h"
#include "analysis/dynamic_explicit.h"
#include "analysis/buckling.h"
#include "analysis/harmonic_response.h"
#include "analysis/thermo_mechanical.h"

#include "core/complex_vector.h"
#include "core/block_matrix.h"
#include "core/parallel_utils.h"

#include "mesh/mesh_generator.h"
#include "mesh/mesh_refinement.h"

#include "solvers/direct_solver.h"
#include "solvers/multigrid_precond.h"

namespace webaster::gpu {
inline namespace v1 {}
} // namespace webaster::gpu
