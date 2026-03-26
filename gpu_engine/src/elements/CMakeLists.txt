target_sources(webaster_gpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/shape_functions.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/jacobian.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/strain_displacement.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/stiffness_kernel.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/mass_kernel.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/thermal_kernel.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/load_kernel.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/shell_element.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/beam_element.cu"
)
