#include "convergence_monitor.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace webaster::gpu {

namespace {

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

} // namespace

ConvergenceMonitor::ConvergenceMonitor() {
    reset();
}

void ConvergenceMonitor::reset() {
    residuals_.clear();
    timePerIterMs_.clear();
    lastStartNs_ = 0;
}

void ConvergenceMonitor::record(int iteration, float residual) {
    if (iteration < 0) {
        throw std::invalid_argument("ConvergenceMonitor::record: negative iteration");
    }
    if (static_cast<int>(residuals_.size()) <= iteration) {
        residuals_.resize(static_cast<std::size_t>(iteration) + 1, 0.f);
    }
    residuals_[static_cast<std::size_t>(iteration)] = residual;
    if (callback_) {
        callback_(iteration, residual);
    }
}

bool ConvergenceMonitor::stagnated(float relTol) const {
    if (residuals_.size() < static_cast<std::size_t>(stagnationWindow_) + 1) {
        return false;
    }
    std::size_t n = residuals_.size();
    float r0 = residuals_.front();
    if (r0 <= 0.f) {
        return false;
    }
    float rNew = residuals_[n - 1];
    float rOld = residuals_[n - 1 - static_cast<std::size_t>(stagnationWindow_)];
    if (rOld <= 0.f) {
        return false;
    }
    float imp = (rOld - rNew) / rOld;
    return imp < relTol;
}

void ConvergenceMonitor::markIterationStart() {
    lastStartNs_ = nowNs();
}

void ConvergenceMonitor::markIterationEnd() {
    int64_t t = nowNs();
    double ms = static_cast<double>(t - lastStartNs_) / 1e6;
    timePerIterMs_.push_back(ms);
}

float ConvergenceMonitor::lastResidual() const {
    if (residuals_.empty()) {
        return std::numeric_limits<float>::infinity();
    }
    return residuals_.back();
}

std::string ConvergenceMonitor::summary() const {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(6);
    if (residuals_.empty()) {
        oss << "ConvergenceMonitor: no iterations recorded.";
        return oss.str();
    }
    int iters = static_cast<int>(residuals_.size());
    float fin = residuals_.back();
    oss << "iterations=" << iters << " final_residual=" << fin;
    if (!timePerIterMs_.empty()) {
        double sum = 0.;
        for (double t : timePerIterMs_) {
            sum += t;
        }
        double avg = sum / static_cast<double>(timePerIterMs_.size());
        oss << " avg_ms_per_iter=" << avg;
    }
    return oss.str();
}

std::vector<float> ConvergenceMonitor::exportResidualHistory() const {
    return residuals_;
}

} // namespace webaster::gpu
