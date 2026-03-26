target_sources(webaster_gpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/mesh_bind.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/material_bind.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/solver_bind.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/analysis_bind.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/result_bind.cpp"
)
