target_sources(webaster_gpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/linear_static.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/thermal_steady.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/thermal_transient.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/modal.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/nonlinear_static.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/dynamic_explicit.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/buckling.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/harmonic_response.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/thermo_mechanical.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fatigue.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/creep.cpp"
)
