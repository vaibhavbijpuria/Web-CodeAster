#pragma once

#include <string>

namespace webaster::gpu {

enum class SolverBackend { CG, PCG, GMRES, DIRECT };
enum class PreconditionerType { NONE, JACOBI, ILU, SSOR };
enum class LogLevel { Silent, Error, Warn, Info, Debug };

class EngineConfig {
public:
    static EngineConfig& instance();

    EngineConfig(const EngineConfig&) = delete;
    EngineConfig& operator=(const EngineConfig&) = delete;

    bool loadFromJsonFile(const std::string& path);
    void loadFromEnvironment();

    void setCudaDeviceId(int id) { cuda_device_id_ = id; }
    int cudaDeviceId() const { return cuda_device_id_; }

    void setMemoryPoolSizeBytes(std::size_t n) { memory_pool_size_ = n; }
    std::size_t memoryPoolSizeBytes() const { return memory_pool_size_; }

    void setDefaultSolver(SolverBackend s) { default_solver_ = s; }
    SolverBackend defaultSolver() const { return default_solver_; }

    void setDefaultPreconditioner(PreconditionerType p) { default_preconditioner_ = p; }
    PreconditionerType defaultPreconditioner() const { return default_preconditioner_; }

    void setTolerance(double t) { tolerance_ = t; }
    double tolerance() const { return tolerance_; }

    void setMaxIterations(int n) { max_iterations_ = n; }
    int maxIterations() const { return max_iterations_; }

    void setNumThreads(int n) { num_threads_ = n; }
    int numThreads() const { return num_threads_; }

    void setVerbose(bool v) { verbose_ = v; }
    bool verbose() const { return verbose_; }

    void setLogLevel(LogLevel l) { log_level_ = l; }
    LogLevel logLevel() const { return log_level_; }

    bool validate(std::string& err) const;
    std::string summary() const;

private:
    EngineConfig();

    int cuda_device_id_{0};
    std::size_t memory_pool_size_{256u * 1024u * 1024u};
    SolverBackend default_solver_{SolverBackend::PCG};
    PreconditionerType default_preconditioner_{PreconditionerType::JACOBI};
    double tolerance_{1e-6};
    int max_iterations_{5000};
    int num_threads_{0};
    bool verbose_{false};
    LogLevel log_level_{LogLevel::Info};
};

} // namespace webaster::gpu
