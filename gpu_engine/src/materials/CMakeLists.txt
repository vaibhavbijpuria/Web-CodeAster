target_sources(webaster_gpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/elastic.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/plasticity.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/thermal.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/hyperelastic.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/material_manager.cu"
)
