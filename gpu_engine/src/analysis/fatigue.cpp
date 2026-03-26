#include "fatigue.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace webaster::gpu {

namespace {

constexpr double kPi = 3.14159265358979323846;

bool isExtremum(double prev, double cur, double next) {
    return (cur > prev && cur > next) || (cur < prev && cur < next);
}

double clampPositive(double x) {
    if (!(x > 0.0) || !std::isfinite(x)) {
        return std::numeric_limits<double>::infinity();
    }
    return x;
}

double newtonSolve(std::function<double(double)> f, std::function<double(double)> fp, double x0, int maxIt = 40) {
    double x = x0;
    for (int i = 0; i < maxIt; ++i) {
        double fv = f(x);
        if (std::abs(fv) < 1e-10 * (1.0 + std::abs(x))) {
            return x;
        }
        double dfv = fp(x);
        if (std::abs(dfv) < 1e-30) {
            break;
        }
        double nx = x - fv / dfv;
        if (!std::isfinite(nx)) {
            break;
        }
        if (std::abs(nx - x) < 1e-12 * (1.0 + std::abs(x))) {
            return nx;
        }
        x = nx;
    }
    return x;
}

} // namespace

void FatigueAnalysis::loadSNCurve(const std::vector<SNPoint>& ascending_stress) {
    sn_curve_ = ascending_stress;
    std::sort(sn_curve_.begin(), sn_curve_.end(),
              [](const SNPoint& a, const SNPoint& b) { return a.stress_amplitude < b.stress_amplitude; });
    for (std::size_t i = 1; i < sn_curve_.size(); ++i) {
        if (sn_curve_[i].stress_amplitude <= sn_curve_[i - 1].stress_amplitude + 1e-30) {
            throw std::invalid_argument("S-N curve stress amplitudes must be strictly increasing");
        }
        if (!(sn_curve_[i].cycles > 0.0) || !(sn_curve_[i - 1].cycles > 0.0)) {
            throw std::invalid_argument("S-N curve cycles must be positive");
        }
    }
}

double FatigueAnalysis::interpolateLogLog(double S, const std::vector<SNPoint>& curve) const {
    if (curve.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    if (!(S > 0.0) || !std::isfinite(S)) {
        return std::numeric_limits<double>::infinity();
    }
    if (S <= curve.front().stress_amplitude) {
        const auto& p0 = curve.front();
        if (curve.size() == 1) {
            return p0.cycles;
        }
        const auto& p1 = curve[1];
        double ls = std::log(S);
        double ls0 = std::log(p0.stress_amplitude);
        double ls1 = std::log(p1.stress_amplitude);
        double ln0 = std::log(p0.cycles);
        double ln1 = std::log(p1.cycles);
        double t = (ls - ls0) / (ls1 - ls0);
        return std::exp(ln0 + t * (ln1 - ln0));
    }
    if (S >= curve.back().stress_amplitude) {
        const auto& p1 = curve.back();
        if (curve.size() == 1) {
            return p1.cycles;
        }
        const auto& p0 = curve[curve.size() - 2];
        double ls = std::log(S);
        double ls0 = std::log(p0.stress_amplitude);
        double ls1 = std::log(p1.stress_amplitude);
        double ln0 = std::log(p0.cycles);
        double ln1 = std::log(p1.cycles);
        double t = (ls - ls0) / (ls1 - ls0);
        return std::exp(ln0 + t * (ln1 - ln0));
    }
    for (std::size_t i = 0; i + 1 < curve.size(); ++i) {
        const auto& a = curve[i];
        const auto& b = curve[i + 1];
        if (S >= a.stress_amplitude && S <= b.stress_amplitude) {
            double ls = std::log(S);
            double lsa = std::log(a.stress_amplitude);
            double lsb = std::log(b.stress_amplitude);
            double lna = std::log(a.cycles);
            double lnb = std::log(b.cycles);
            double t = (ls - lsa) / (lsb - lsa);
            return std::exp(lna + t * (lnb - lna));
        }
    }
    return std::numeric_limits<double>::infinity();
}

double FatigueAnalysis::snCyclesForAmplitude(double stress_amp) const {
    return interpolateLogLog(stress_amp, sn_curve_);
}

double FatigueAnalysis::minerDamageFromCycles(const std::vector<RainflowCycle>& cycles) const {
    if (sn_curve_.empty()) {
        return 0.0;
    }
    double D = 0.0;
    for (const auto& c : cycles) {
        double Sa = c.amplitude;
        if (!(Sa > 0.0)) {
            continue;
        }
        double Sm = c.mean;
        double Sa_eff = applyMeanStressToAmplitude(Sa, Sm, mean_corr_);
        double Ni = snCyclesForAmplitude(Sa_eff);
        if (std::isfinite(Ni) && Ni > 0.0) {
            D += c.count / Ni;
        }
    }
    return D;
}

std::vector<double> FatigueAnalysis::extractStressExtrema(const std::vector<double>& history) {
    if (history.empty()) {
        return {};
    }
    if (history.size() == 1) {
        return history;
    }
    std::vector<double> ext;
    ext.reserve(history.size());
    ext.push_back(history.front());
    for (std::size_t i = 1; i + 1 < history.size(); ++i) {
        if (isExtremum(history[i - 1], history[i], history[i + 1])) {
            ext.push_back(history[i]);
        }
    }
    ext.push_back(history.back());
    std::vector<double> dedup;
    dedup.reserve(ext.size());
    const double tol = 1e-12;
    for (double v : ext) {
        if (dedup.empty() || std::abs(v - dedup.back()) > tol * (1.0 + std::abs(v))) {
            dedup.push_back(v);
        }
    }
    return dedup;
}

std::vector<RainflowCycle> FatigueAnalysis::rainflowCount(const std::vector<double>& stress_history) {
    std::vector<double> ext = extractStressExtrema(stress_history);
    if (ext.size() < 2) {
        return {};
    }
    std::vector<double> Y;
    Y.reserve(ext.size() + 4);
    std::vector<RainflowCycle> out;
    auto extract_cycle = [&](double y1, double y2) {
        RainflowCycle rc;
        rc.range = std::abs(y1 - y2);
        rc.amplitude = 0.5 * rc.range;
        rc.mean = 0.5 * (y1 + y2);
        rc.count = 1.0;
        out.push_back(rc);
    };
    for (double yi : ext) {
        Y.push_back(yi);
        while (Y.size() >= 3) {
            std::size_t n = Y.size();
            double y1 = Y[n - 3];
            double y2 = Y[n - 2];
            double y3 = Y[n - 1];
            if (std::abs(y1 - y2) <= std::abs(y2 - y3)) {
                extract_cycle(y1, y2);
                Y[n - 3] = y3;
                Y.pop_back();
                Y.pop_back();
            } else {
                break;
            }
        }
    }
    while (Y.size() >= 2) {
        std::size_t n = Y.size();
        extract_cycle(Y[n - 2], Y[n - 1]);
        Y.pop_back();
    }
    return out;
}

double FatigueAnalysis::coffinMansonResidual(double N, double eps_a, double E, double sigma_fp, double b, double efp,
                                             double c) {
    double twoN = 2.0 * N;
    if (!(twoN > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    double term_elas = (sigma_fp / E) * std::pow(twoN, b);
    double term_plas = efp * std::pow(twoN, c);
    return term_elas + term_plas - eps_a;
}

double FatigueAnalysis::strainLifeCycles(double eps_a, double mean_stress) const {
    if (!(eps_a > 0.0) || !std::isfinite(eps_a)) {
        return std::numeric_limits<double>::infinity();
    }
    double E = youngs_modulus_;
    double sigma_fp = sigma_f_prime_;
    double b = b_cm_;
    double efp = eps_f_prime_;
    double c = c_cm_;
    double sigma_a_elastic = E * eps_a;
    double sigma_a_eq = applyMeanStressToAmplitude(sigma_a_elastic, mean_stress, mean_corr_);
    double eps_eff = sigma_a_eq / E;
    auto f = [&](double N) { return coffinMansonResidual(N, eps_eff, E, sigma_fp, b, efp, c); };
    auto fp = [&](double N) {
        double twoN = 2.0 * N;
        if (!(twoN > 0.0)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double d_elas = (sigma_fp / E) * b * std::pow(twoN, b - 1.0) * 2.0;
        double d_plas = efp * c * std::pow(twoN, c - 1.0) * 2.0;
        return d_elas + d_plas;
    };
    double N0 = 1e4;
    double N = newtonSolve(f, fp, N0);
    if (!(N > 0.0) || !std::isfinite(N)) {
        N = 1e6;
        for (int k = 0; k < 60; ++k) {
            double fv = f(N);
            if (std::abs(fv) < 1e-9) {
                break;
            }
            double d = fp(N);
            if (!(std::abs(d) > 1e-40)) {
                break;
            }
            N -= fv / d;
            N = std::max(N, 1.0);
        }
    }
    return clampPositive(N);
}

double FatigueAnalysis::neuberAdjustedStrainAmplitude(double eps_nominal, double E, double Kt) const {
    if (!(Kt > 0.0) || !(E > 0.0)) {
        return eps_nominal;
    }
    double S_nom = E * eps_nominal;
    double rhs = Kt * Kt * S_nom * eps_nominal;
    if (!(rhs > 0.0)) {
        return eps_nominal;
    }
    return std::sqrt(rhs / E);
}

double FatigueAnalysis::applyMeanStressToAmplitude(double Sa, double Sm, MeanStressCorrection method) const {
    if (method == MeanStressCorrection::None) {
        return Sa;
    }
    double Su = ultimate_strength_;
    double Sy = yield_strength_;
    if (!(Sa > 0.0)) {
        return Sa;
    }
    switch (method) {
    case MeanStressCorrection::Goodman:
        if (!(Su > 1e-12)) {
            return Sa;
        }
        return Sa / (1.0 - Sm / Su);
    case MeanStressCorrection::Soderberg:
        if (!(Sy > 1e-12)) {
            return Sa;
        }
        return Sa / (1.0 - Sm / Sy);
    case MeanStressCorrection::Gerber:
        if (!(Su > 1e-12)) {
            return Sa;
        }
        return Sa / (1.0 - (Sm / Su) * (Sm / Su));
    default:
        return Sa;
    }
}

double FatigueAnalysis::vonMisesRange(double dsxx, double dsyy, double dszz, double dsxy, double dsyz, double dszx) {
    double d1 = dsxx - dsyy;
    double d2 = dsyy - dszz;
    double d3 = dszz - dsxx;
    return std::sqrt(0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * (dsxy * dsxy + dsyz * dsyz + dszx * dszx));
}

double FatigueAnalysis::criticalPlaneDamageIndex(double dsxx, double dsyy, double dsxy, int plane_samples) const {
    if (plane_samples < 8) {
        plane_samples = 8;
    }
    double best = 0.0;
    for (int k = 0; k < plane_samples; ++k) {
        double theta = (kPi * k) / static_cast<double>(plane_samples);
        double sn = 0.5 * (dsxx + dsyy) + 0.5 * (dsxx - dsyy) * std::cos(2.0 * theta) + dsxy * std::sin(2.0 * theta);
        double tau = -0.5 * (dsxx - dsyy) * std::sin(2.0 * theta) + dsxy * std::cos(2.0 * theta);
        double dmg = std::abs(tau) + 0.3 * std::max(0.0, sn);
        if (dmg > best) {
            best = dmg;
        }
    }
    return best;
}

double FatigueAnalysis::criticalPlaneAngleRad(double dsxx, double dsyy, double dsxy, int plane_samples) const {
    if (plane_samples < 8) {
        plane_samples = 8;
    }
    double best = 0.0;
    double best_ang = 0.0;
    for (int k = 0; k < plane_samples; ++k) {
        double theta = (kPi * k) / static_cast<double>(plane_samples);
        double sn = 0.5 * (dsxx + dsyy) + 0.5 * (dsxx - dsyy) * std::cos(2.0 * theta) + dsxy * std::sin(2.0 * theta);
        double tau = -0.5 * (dsxx - dsyy) * std::sin(2.0 * theta) + dsxy * std::cos(2.0 * theta);
        double dmg = std::abs(tau) + 0.3 * std::max(0.0, sn);
        if (dmg > best) {
            best = dmg;
            best_ang = theta;
        }
    }
    return best_ang;
}

FatigueSummary FatigueAnalysis::evaluateSNPerElement(const std::vector<std::vector<double>>& stress_histories_per_element) const {
    FatigueSummary s;
    s.per_element.reserve(stress_histories_per_element.size());
    for (std::size_t e = 0; e < stress_histories_per_element.size(); ++e) {
        auto cycles = rainflowCount(stress_histories_per_element[e]);
        double D = minerDamageFromCycles(cycles);
        FatigueElementResult r;
        r.element_id = e;
        r.damage = D;
        r.life_cycles = (D > 1e-300) ? (1.0 / D) : std::numeric_limits<double>::infinity();
        r.critical_plane_angle_rad = 0.0;
        s.per_element.push_back(r);
    }
    return mergeWithCriticalLocations(s);
}

FatigueSummary FatigueAnalysis::evaluateENPerElement(const std::vector<std::vector<double>>& strain_histories_per_element,
                                                     const std::vector<std::vector<double>>& mean_stress_per_element) const {
    FatigueSummary s;
    s.per_element.reserve(strain_histories_per_element.size());
    for (std::size_t e = 0; e < strain_histories_per_element.size(); ++e) {
        auto ext = extractStressExtrema(strain_histories_per_element[e]);
        std::vector<RainflowCycle> cycles;
        if (ext.size() >= 2) {
            std::vector<double> pseudo = ext;
            cycles = rainflowCount(pseudo);
        }
        double D = 0.0;
        for (const auto& c : cycles) {
            double eps_a = c.amplitude;
            double Kt = neuber_Kt_;
            double eps_eff = (Kt != 1.0) ? neuberAdjustedStrainAmplitude(eps_a, youngs_modulus_, Kt) : eps_a;
            double Sm = 0.0;
            if (e < mean_stress_per_element.size() && !mean_stress_per_element[e].empty()) {
                double sum = 0.0;
                for (double v : mean_stress_per_element[e]) {
                    sum += v;
                }
                Sm = sum / static_cast<double>(mean_stress_per_element[e].size());
            }
            double Ni = strainLifeCycles(eps_eff, Sm);
            if (std::isfinite(Ni) && Ni > 0.0) {
                D += c.count / Ni;
            }
        }
        FatigueElementResult r;
        r.element_id = e;
        r.damage = D;
        r.life_cycles = (D > 1e-300) ? (1.0 / D) : std::numeric_limits<double>::infinity();
        s.per_element.push_back(r);
    }
    return mergeWithCriticalLocations(s);
}

FatigueSummary FatigueAnalysis::evaluateMultiaxialSN(
    const std::vector<std::vector<double>>& dsxx, const std::vector<std::vector<double>>& dsyy,
    const std::vector<std::vector<double>>& dszz, const std::vector<std::vector<double>>& dsxy,
    const std::vector<std::vector<double>>& dsyz, const std::vector<std::vector<double>>& dszx) const {
    const std::size_t n = dsxx.size();
    FatigueSummary s;
    s.per_element.reserve(n);
    for (std::size_t e = 0; e < n; ++e) {
        const std::size_t steps = dsxx[e].size();
        std::vector<double> vm;
        vm.reserve(steps);
        for (std::size_t t = 0; t < steps; ++t) {
            double a = t < dsxx[e].size() ? dsxx[e][t] : 0.0;
            double b = t < dsyy[e].size() ? dsyy[e][t] : 0.0;
            double c = t < dszz[e].size() ? dszz[e][t] : 0.0;
            double xy = t < dsxy[e].size() ? dsxy[e][t] : 0.0;
            double yz = t < dsyz[e].size() ? dsyz[e][t] : 0.0;
            double zx = t < dszx[e].size() ? dszx[e][t] : 0.0;
            vm.push_back(vonMisesRange(a, b, c, xy, yz, zx));
        }
        auto cycles = rainflowCount(vm);
        double D = minerDamageFromCycles(cycles);
        double crit_ang = 0.0;
        if (steps > 0 && !dsxx[e].empty()) {
            auto minmax_comp = [&](const std::vector<double>& v) {
                if (v.empty()) {
                    return std::pair<double, double>{0.0, 0.0};
                }
                double mn = v[0];
                double mx = v[0];
                for (double x : v) {
                    mn = std::min(mn, x);
                    mx = std::max(mx, x);
                }
                return std::pair<double, double>{mn, mx};
            };
            auto rxx = minmax_comp(dsxx[e]);
            auto ryy = minmax_comp(dsyy[e]);
            auto rzz = minmax_comp(dszz[e]);
            auto rxy = minmax_comp(dsxy[e]);
            auto ryz = minmax_comp(dsyz[e]);
            auto rzx = minmax_comp(dszx[e]);
            double dxx = rxx.second - rxx.first;
            double dyy = ryy.second - ryy.first;
            double dxy = rxy.second - rxy.first;
            (void)rzz;
            (void)ryz;
            (void)rzx;
            crit_ang = criticalPlaneAngleRad(dxx, dyy, dxy, 180);
        }
        FatigueElementResult r;
        r.element_id = e;
        r.damage = D;
        r.life_cycles = (D > 1e-300) ? (1.0 / D) : std::numeric_limits<double>::infinity();
        r.critical_plane_angle_rad = crit_ang;
        s.per_element.push_back(r);
    }
    return mergeWithCriticalLocations(s);
}

FatigueSummary FatigueAnalysis::mergeWithCriticalLocations(const FatigueSummary& s) {
    FatigueSummary out = s;
    out.max_damage = 0.0;
    out.min_life_cycles = std::numeric_limits<double>::infinity();
    out.critical_element_id = 0;
    for (const auto& r : out.per_element) {
        if (r.damage > out.max_damage) {
            out.max_damage = r.damage;
            out.critical_element_id = r.element_id;
        }
        if (r.life_cycles < out.min_life_cycles) {
            out.min_life_cycles = r.life_cycles;
        }
    }
    return out;
}

} // namespace webaster::gpu
