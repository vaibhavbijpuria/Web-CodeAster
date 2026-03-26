#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace webaster::gpu {

/**
 * Tracks residual norms across Krylov iterations, detects stagnation, and
 * supports optional progress callbacks and export for plotting.
 */
class ConvergenceMonitor {
public:
    using Callback = std::function<void(int iter, float residual)>;

    ConvergenceMonitor();
    ~ConvergenceMonitor() = default;

    ConvergenceMonitor(const ConvergenceMonitor&) = default;
    ConvergenceMonitor& operator=(const ConvergenceMonitor&) = default;
    ConvergenceMonitor(ConvergenceMonitor&&) noexcept = default;
    ConvergenceMonitor& operator=(ConvergenceMonitor&&) noexcept = default;

    void reset();
    void record(int iteration, float residual);
    bool stagnated(float relTol = 1e-3f) const;

    void setProgressCallback(Callback cb) { callback_ = std::move(cb); }

    const std::vector<float>& history() const { return residuals_; }
    const std::vector<double>& timePerIterationMs() const { return timePerIterMs_; }

    void markIterationStart();
    void markIterationEnd();

    void setStagnationWindow(int window) { stagnationWindow_ = window; }

    float lastResidual() const;
    std::string summary() const;
    std::vector<float> exportResidualHistory() const;

private:
    std::vector<float> residuals_;
    std::vector<double> timePerIterMs_;
    Callback callback_;
    int stagnationWindow_{5};
    int64_t lastStartNs_{0};
};

} // namespace webaster::gpu
