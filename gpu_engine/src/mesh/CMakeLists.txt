target_sources(webaster_gpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/gpu_mesh.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/mesh_topology.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/mesh_coloring.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/mesh_quality.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/mesh_generator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mesh_refinement.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mesh_partitioning.cpp"
)
