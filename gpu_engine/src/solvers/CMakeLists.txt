target_sources(webaster_gpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cg_solver.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/pcg_solver.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/jacobi_precond.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ilu_precond.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/gmres_solver.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/direct_solver.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/multigrid_precond.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/convergence_monitor.cpp"
)
