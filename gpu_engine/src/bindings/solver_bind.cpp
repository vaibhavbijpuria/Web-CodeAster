#include "../core/dense_vector.h"
#include "../core/sparse_matrix.h"
#include "../solvers/cg_solver.h"
#include "../solvers/convergence_monitor.h"
#include "../solvers/direct_solver.h"
#include "../solvers/gmres_solver.h"
#include "../solvers/jacobi_precond.h"
#include "../solvers/multigrid_precond.h"
#include "../solvers/pcg_solver.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstring>

namespace py = pybind11;

void register_solvers(py::module_& m) {
    py::class_<webaster::gpu::ConvergenceMonitor>(m, "ConvergenceMonitor")
        .def(py::init<>())
        .def("reset", &webaster::gpu::ConvergenceMonitor::reset)
        .def("record", &webaster::gpu::ConvergenceMonitor::record);

    py::class_<webaster::gpu::CGSolver>(m, "CGSolver")
        .def(py::init<float, int>(), py::arg("tolerance") = 1e-6f, py::arg("max_iterations") = 5000)
        .def(
            "solve",
            [](webaster::gpu::CGSolver& self, const webaster::gpu::CSRMatrix& K, const webaster::gpu::DenseVector& b,
               webaster::gpu::DenseVector& x) { return self.solve(K, b, x); },
            py::arg("K"), py::arg("b"), py::arg("x"));

    py::class_<webaster::gpu::PCGSolver>(m, "PCGSolver")
        .def(py::init<float, int>(), py::arg("tolerance") = 1e-6f, py::arg("max_iterations") = 5000)
        .def(
            "solve",
            [](webaster::gpu::PCGSolver& self, webaster::gpu::CSRMatrix& K, webaster::gpu::DenseVector& b,
               webaster::gpu::DenseVector& x, webaster::gpu::JacobiPreconditioner& prec) {
                return self.solve(K, b, x, prec);
            },
            py::arg("K"), py::arg("b"), py::arg("x"), py::arg("preconditioner"));

    py::class_<webaster::gpu::GMRESSolver>(m, "GMRESSolver")
        .def(py::init<float, int, int>(), py::arg("tolerance") = 1e-6f, py::arg("max_iterations") = 5000,
             py::arg("restart") = 30)
        .def(
            "solve",
            [](webaster::gpu::GMRESSolver& self, webaster::gpu::CSRMatrix& K, webaster::gpu::DenseVector& b,
               webaster::gpu::DenseVector& x, webaster::gpu::JacobiPreconditioner* prec) {
                return self.solve(K, b, x, prec);
            },
            py::arg("K"), py::arg("b"), py::arg("x"), py::arg("preconditioner") = nullptr);

    py::class_<webaster::gpu::JacobiPreconditioner>(m, "JacobiPreconditioner")
        .def(py::init<>())
        .def("setup", &webaster::gpu::JacobiPreconditioner::setup);

    py::class_<webaster::gpu::DirectSolver>(m, "DirectSolver")
        .def(py::init<>())
        .def(
            "solve_lu",
            [](webaster::gpu::DirectSolver& self, py::array_t<float> A, py::array_t<float> b) {
                auto ba = A.request();
                auto bb = b.request();
                if (ba.ndim != 2 || ba.shape[0] != ba.shape[1]) {
                    throw std::invalid_argument("A must be square 2D matrix");
                }
                int n = static_cast<int>(ba.shape[0]);
                std::vector<float> Am(static_cast<std::size_t>(n * n));
                std::vector<float> bm(static_cast<std::size_t>(n));
                std::memcpy(Am.data(), ba.ptr, Am.size() * sizeof(float));
                std::memcpy(bm.data(), bb.ptr, bm.size() * sizeof(float));
                std::vector<float> x;
                bool ok = self.solveLu(Am, static_cast<std::size_t>(n), bm, x);
                return py::make_tuple(ok, py::array_t<float>(static_cast<py::ssize_t>(x.size()), x.data()));
            },
            py::arg("A"), py::arg("b"))
        .def(
            "solve_cholesky",
            [](webaster::gpu::DirectSolver& self, py::array_t<float> A, py::array_t<float> b) {
                auto ba = A.request();
                auto bb = b.request();
                int n = static_cast<int>(ba.shape[0]);
                std::vector<float> Am(static_cast<std::size_t>(n * n));
                std::vector<float> bm(static_cast<std::size_t>(n));
                std::memcpy(Am.data(), ba.ptr, Am.size() * sizeof(float));
                std::memcpy(bm.data(), bb.ptr, bm.size() * sizeof(float));
                std::vector<float> x;
                bool ok = self.solveCholesky(Am, static_cast<std::size_t>(n), bm, x);
                return py::make_tuple(ok, py::array_t<float>(static_cast<py::ssize_t>(x.size()), x.data()));
            },
            py::arg("A"), py::arg("b"));

    py::class_<webaster::gpu::AMGPreconditioner>(m, "AMGPreconditioner")
        .def(py::init<>())
        .def("set_levels", &webaster::gpu::AMGPreconditioner::setLevels)
        .def("set_pre_smooth_iterations", &webaster::gpu::AMGPreconditioner::setPreSmoothIterations)
        .def("set_post_smooth_iterations", &webaster::gpu::AMGPreconditioner::setPostSmoothIterations)
        .def("set_coarsest_direct_solve", &webaster::gpu::AMGPreconditioner::setCoarsestDirectSolve)
        .def("setup", &webaster::gpu::AMGPreconditioner::setup)
        .def(
            "apply",
            [](webaster::gpu::AMGPreconditioner& self, const webaster::gpu::DenseVector& r,
               webaster::gpu::DenseVector& z) { self.apply(r, z); },
            py::arg("r"), py::arg("z"));

    py::class_<webaster::gpu::CSRMatrix>(m, "CSRMatrix")
        .def(py::init<>())
        .def_static(
            "from_numpy",
            [](py::array_t<int> row_ptr, py::array_t<int> col_idx, py::array_t<float> values, std::size_t nrows,
               std::size_t ncols) {
                return webaster::gpu::CSRMatrix::from_numpy(row_ptr, col_idx, values, nrows, ncols);
            },
            py::arg("row_ptr"), py::arg("col_idx"), py::arg("values"), py::arg("nrows"), py::arg("ncols"))
        .def("rows", &webaster::gpu::CSRMatrix::rows)
        .def("cols", &webaster::gpu::CSRMatrix::cols)
        .def("nnz", &webaster::gpu::CSRMatrix::nnz);
}
