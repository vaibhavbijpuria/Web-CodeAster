target_sources(webaster_gpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/element_assembly.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/global_assembly.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/bc_application.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/load_assembly.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/assembly_manager.cpp"
)
