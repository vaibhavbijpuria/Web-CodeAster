target_sources(webaster_gpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/gpu_memory.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/sparse_matrix.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/dense_vector.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/complex_vector.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/block_matrix.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/parallel_utils.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/device_manager.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/timer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/profiler.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/config.cpp"
)
