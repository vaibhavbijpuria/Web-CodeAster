#include "../core/gpu_memory.h"
#include "../mesh/gpu_mesh.h"
#include "../mesh/mesh_coloring.h"
#include "../mesh/mesh_generator.h"
#include "../mesh/mesh_quality.h"
#include "../mesh/mesh_refinement.h"
#include "../mesh/mesh_topology.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void register_mesh(py::module_& m) {
    py::class_<webaster::gpu::GPUMesh>(m, "GPUMesh", py::module_local())
        .def(py::init<>())
        .def(py::init([](py::array_t<float> coords, py::array_t<int> connectivity, py::array_t<int> offsets,
                         py::array_t<int> types) {
            return webaster::gpu::GPUMesh::fromNumpy(coords, connectivity, offsets, types);
        }))
        .def("get_node_count", &webaster::gpu::GPUMesh::getNodeCount)
        .def("get_element_count", &webaster::gpu::GPUMesh::getElementCount)
        .def(
            "get_node_coords_numpy",
            [](const webaster::gpu::GPUMesh& mesh) {
                std::vector<float> h(static_cast<std::size_t>(mesh.getNodeCount()) * 3);
                if (!h.empty()) {
                    webaster::gpu::memcpy_d2h_sync(h.data(), mesh.getNodeCoords(), h.size() * sizeof(float));
                }
                return py::array_t<float>(py::array::ShapeContainer{static_cast<py::ssize_t>(mesh.getNodeCount()), 3},
                                          h.data());
            })
        .def(
            "get_connectivity_numpy",
            [](const webaster::gpu::GPUMesh& mesh) {
                std::vector<int> off(static_cast<std::size_t>(mesh.getElementCount()) + 1);
                if (!off.empty()) {
                    webaster::gpu::memcpy_d2h_sync(off.data(), mesh.getElementOffsets(), off.size() * sizeof(int));
                }
                std::vector<int> conn;
                if (mesh.getElementCount() > 0) {
                    conn.resize(static_cast<std::size_t>(off[off.size() - 1]));
                    webaster::gpu::memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(),
                                                   conn.size() * sizeof(int));
                }
                return py::make_tuple(py::array_t<int>(static_cast<py::ssize_t>(conn.size()), conn.data()),
                                      py::array_t<int>(static_cast<py::ssize_t>(off.size()), off.data()));
            })
        .def(
            "get_element_types_numpy",
            [](const webaster::gpu::GPUMesh& mesh) {
                std::vector<int> t(static_cast<std::size_t>(mesh.getElementCount()));
                if (!t.empty()) {
                    webaster::gpu::memcpy_d2h_sync(t.data(), mesh.getElementTypes(), t.size() * sizeof(int));
                }
                return py::array_t<int>(static_cast<py::ssize_t>(t.size()), t.data());
            })
        .def("get_bounding_box", [](const webaster::gpu::GPUMesh& mesh) {
            float xmin, ymin, zmin, xmax, ymax, zmax;
            mesh.getBoundingBox(xmin, ymin, zmin, xmax, ymax, zmax);
            py::list box;
            box.append(xmin);
            box.append(ymin);
            box.append(zmin);
            box.append(xmax);
            box.append(ymax);
            box.append(zmax);
            return box;
        });

    py::class_<webaster::gpu::MeshTopology>(m, "MeshTopology")
        .def(py::init<>())
        .def("build_from_mesh", &webaster::gpu::MeshTopology::buildFromMesh);

    py::class_<webaster::gpu::MeshColoring>(m, "MeshColoring")
        .def(py::init<>())
        .def("color_mesh", &webaster::gpu::MeshColoring::colorMesh);

    py::class_<webaster::gpu::MeshQuality>(m, "MeshQuality")
        .def(py::init<>())
        .def("evaluate", &webaster::gpu::MeshQuality::evaluate);

    py::class_<webaster::gpu::MeshGenerator>(m, "MeshGenerator")
        .def(py::init<>())
        .def("generate_box", &webaster::gpu::MeshGenerator::generateBox)
        .def("generate_cylinder", &webaster::gpu::MeshGenerator::generateCylinder)
        .def("generate_sphere", &webaster::gpu::MeshGenerator::generateSphere)
        .def("generate_plate", &webaster::gpu::MeshGenerator::generatePlate)
        .def("generate_beam", &webaster::gpu::MeshGenerator::generateBeam)
        .def("generate_pipe_section", &webaster::gpu::MeshGenerator::generatePipeSection);

    py::class_<webaster::gpu::MeshRefinement>(m, "MeshRefinement")
        .def(py::init<>())
        .def("uniform_refine", &webaster::gpu::MeshRefinement::uniformRefine)
        .def("adaptive_refine", &webaster::gpu::MeshRefinement::adaptiveRefine);
}
