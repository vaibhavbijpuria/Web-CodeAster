#include "config.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace webaster::gpu {

namespace {

bool parseJsonInt(const std::string& text, const std::string& key, int& out) {
    std::string pat = "\"" + key + "\"";
    auto p = text.find(pat);
    if (p == std::string::npos) {
        return false;
    }
    auto colon = text.find(':', p + pat.size());
    if (colon == std::string::npos) {
        return false;
    }
    std::size_t i = colon + 1;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) {
        ++i;
    }
    out = std::atoi(text.c_str() + i);
    return true;
}

bool parseJsonSize(const std::string& text, const std::string& key, std::size_t& out) {
    int v = 0;
    if (!parseJsonInt(text, key, v)) {
        return false;
    }
    out = static_cast<std::size_t>(v > 0 ? v : 0);
    return true;
}

bool parseJsonDouble(const std::string& text, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    auto p = text.find(pat);
    if (p == std::string::npos) {
        return false;
    }
    auto colon = text.find(':', p + pat.size());
    if (colon == std::string::npos) {
        return false;
    }
    std::size_t i = colon + 1;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) {
        ++i;
    }
    out = std::strtod(text.c_str() + i, nullptr);
    return true;
}

bool parseJsonBool(const std::string& text, const std::string& key, bool& out) {
    std::string pat = "\"" + key + "\"";
    auto p = text.find(pat);
    if (p == std::string::npos) {
        return false;
    }
    auto colon = text.find(':', p + pat.size());
    if (colon == std::string::npos) {
        return false;
    }
    auto q = text.find("true", colon);
    if (q != std::string::npos && q < colon + 24) {
        out = true;
        return true;
    }
    auto r = text.find("false", colon);
    if (r != std::string::npos && r < colon + 24) {
        out = false;
        return true;
    }
    return false;
}

bool parseJsonStringVal(const std::string& text, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    auto p = text.find(pat);
    if (p == std::string::npos) {
        return false;
    }
    auto colon = text.find(':', p + pat.size());
    if (colon == std::string::npos) {
        return false;
    }
    auto q1 = text.find('"', colon + 1);
    if (q1 == std::string::npos) {
        return false;
    }
    auto q2 = text.find('"', q1 + 1);
    if (q2 == std::string::npos) {
        return false;
    }
    out = text.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

int envInt(const char* name, int def) {
    const char* v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::atoi(v);
}

std::size_t envSize(const char* name, std::size_t def) {
    const char* v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return static_cast<std::size_t>(std::atoll(v));
}

} // namespace

EngineConfig::EngineConfig() = default;

EngineConfig& EngineConfig::instance() {
    static EngineConfig c;
    return c;
}

bool EngineConfig::loadFromJsonFile(const std::string& path) {
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    int tmpi = 0;
    if (parseJsonInt(text, "cuda_device_id", tmpi)) {
        cuda_device_id_ = tmpi;
    }
    std::size_t tmpsz = memory_pool_size_;
    if (parseJsonSize(text, "memory_pool_size", tmpsz)) {
        memory_pool_size_ = tmpsz;
    }
    double tmpd = tolerance_;
    if (parseJsonDouble(text, "tolerance", tmpd)) {
        tolerance_ = tmpd;
    }
    if (parseJsonInt(text, "max_iterations", tmpi)) {
        max_iterations_ = tmpi;
    }
    if (parseJsonInt(text, "num_threads", tmpi)) {
        num_threads_ = tmpi;
    }
    bool tmpb = verbose_;
    if (parseJsonBool(text, "verbose", tmpb)) {
        verbose_ = tmpb;
    }
    std::string solver;
    if (parseJsonStringVal(text, "default_solver", solver)) {
        if (solver == "cg") {
            default_solver_ = SolverBackend::CG;
        } else if (solver == "pcg") {
            default_solver_ = SolverBackend::PCG;
        } else if (solver == "gmres") {
            default_solver_ = SolverBackend::GMRES;
        } else if (solver == "direct") {
            default_solver_ = SolverBackend::DIRECT;
        }
    }
    std::string prec;
    if (parseJsonStringVal(text, "default_preconditioner", prec)) {
        if (prec == "none") {
            default_preconditioner_ = PreconditionerType::NONE;
        } else if (prec == "jacobi") {
            default_preconditioner_ = PreconditionerType::JACOBI;
        } else if (prec == "ilu") {
            default_preconditioner_ = PreconditionerType::ILU;
        } else if (prec == "ssor") {
            default_preconditioner_ = PreconditionerType::SSOR;
        }
    }
    std::string lvl;
    if (parseJsonStringVal(text, "log_level", lvl)) {
        if (lvl == "silent") {
            log_level_ = LogLevel::Silent;
        } else if (lvl == "error") {
            log_level_ = LogLevel::Error;
        } else if (lvl == "warn") {
            log_level_ = LogLevel::Warn;
        } else if (lvl == "info") {
            log_level_ = LogLevel::Info;
        } else if (lvl == "debug") {
            log_level_ = LogLevel::Debug;
        }
    }
    return true;
}

void EngineConfig::loadFromEnvironment() {
    cuda_device_id_ = envInt("WEBASTER_GPU_CUDA_DEVICE_ID", cuda_device_id_);
    memory_pool_size_ = envSize("WEBASTER_GPU_MEMORY_POOL_SIZE", memory_pool_size_);
    max_iterations_ = envInt("WEBASTER_GPU_MAX_ITER", max_iterations_);
    num_threads_ = envInt("WEBASTER_GPU_NUM_THREADS", num_threads_);
    const char* v = std::getenv("WEBASTER_GPU_VERBOSE");
    if (v && v[0] == '1') {
        verbose_ = true;
    }
}

bool EngineConfig::validate(std::string& err) const {
    err.clear();
    if (cuda_device_id_ < 0) {
        err = "cuda_device_id must be non-negative";
        return false;
    }
    if (!(tolerance_ > 0.0)) {
        err = "tolerance must be positive";
        return false;
    }
    if (max_iterations_ < 1) {
        err = "max_iterations must be >= 1";
        return false;
    }
    return true;
}

std::string EngineConfig::summary() const {
    std::ostringstream os;
    os << "EngineConfig:\n";
    os << "  cuda_device_id: " << cuda_device_id_ << "\n";
    os << "  memory_pool_size: " << memory_pool_size_ << " bytes\n";
    os << "  tolerance: " << tolerance_ << "\n";
    os << "  max_iterations: " << max_iterations_ << "\n";
    os << "  num_threads: " << num_threads_ << "\n";
    os << "  verbose: " << (verbose_ ? "true" : "false") << "\n";
    return os.str();
}

} // namespace webaster::gpu
