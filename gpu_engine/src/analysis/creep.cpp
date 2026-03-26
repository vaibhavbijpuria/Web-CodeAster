#include "creep.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace webaster::gpu {

namespace {

double arrheniusFactor(double Q, double R, double T) {
    if (!(T > 0.0) || !std::isfinite(T)) {
        return 0.0;
    }
    if (Q == 0.0) {
        return 1.0;
    }
    return std::exp(-Q / (R * T));
}

double clampSigma(double s) {
    const double smax = 1e12;
    if (!std::isfinite(s)) {
        return 0.0;
    }
    if (s > smax) {
        return smax;
    }
    if (s < -smax) {
        return -smax;
    }
    return s;
}

double timeHardeningStrainRate(double sigma, double t, const CreepMaterialParams& mat, double T) {
    sigma = clampSigma(sigma);
    if (!(t > 0.0)) {
        return 0.0;
    }
    double af = arrheniusFactor(mat.Q, mat.R, T);
    double s = std::abs(sigma);
    if (!(s > 0.0)) {
        return 0.0;
    }
    double val = mat.A * std::pow(s, mat.n) * mat.m * std::pow(t, mat.m - 1.0) * af;
    return val * (sigma >= 0.0 ? 1.0 : -1.0);
}

} // namespace

double CreepAnalysis::nortonStrainRate(double sigma, const CreepMaterialParams& mat, double T) {
    sigma = clampSigma(sigma);
    double af = arrheniusFactor(mat.Q, mat.R, T);
    double s = std::abs(sigma);
    if (!(s > 0.0)) {
        return 0.0;
    }
    return mat.A * std::pow(s, mat.n) * af * (sigma >= 0.0 ? 1.0 : -1.0);
}

double CreepAnalysis::timeHardeningCreepStrain(double sigma, const CreepMaterialParams& mat, double T, double t) {
    sigma = clampSigma(sigma);
    if (!(t >= 0.0)) {
        return 0.0;
    }
    double af = arrheniusFactor(mat.Q, mat.R, T);
    double s = std::abs(sigma);
    if (!(s > 0.0)) {
        return 0.0;
    }
    double val = mat.A * std::pow(s, mat.n) * std::pow(std::max(t, 0.0), mat.m) * af;
    return val * (sigma >= 0.0 ? 1.0 : -1.0);
}

double CreepAnalysis::strainHardeningStrainRate(double sigma, double eps_c, const CreepMaterialParams& mat, double T) {
    sigma = clampSigma(sigma);
    double af = arrheniusFactor(mat.Q, mat.R, T);
    double s = std::abs(sigma);
    double e = std::abs(eps_c);
    if (!(s > 0.0)) {
        return 0.0;
    }
    double rate = mat.A * std::pow(s, mat.n) * std::pow(std::max(e, 1e-30), mat.m) * af;
    double sign_eps = (eps_c >= 0.0) ? 1.0 : -1.0;
    double sign_sig = (sigma >= 0.0) ? 1.0 : -1.0;
    return rate * sign_sig * sign_eps;
}

CreepMaterialParams CreepAnalysis::temperatureScaledParams(const CreepMaterialParams& base, double T_ref, double T,
                                                           double Q_activation) {
    CreepMaterialParams out = base;
    if (!(T > 0.0) || !(T_ref > 0.0) || Q_activation == 0.0) {
        return out;
    }
    double ratio = std::exp(-Q_activation / base.R * (1.0 / T - 1.0 / T_ref));
    out.A *= ratio;
    return out;
}

double CreepAnalysis::implicitSolveSigma(double eps_total, double eps_c_old, double dt, double T, double sigma_guess) const {
    double E = youngs_modulus_;
    if (!(E > 0.0) || !(dt > 0.0)) {
        return sigma_guess;
    }
    const CreepMaterialParams& mat = mat_;
    double t_new = dt;
    double sigma = clampSigma(sigma_guess);
    for (int it = 0; it < 40; ++it) {
        double eps_el = sigma / E;
        double eps_c_pred = eps_total - eps_el;
        double g = 0.0;
        double dg_dsigma = 0.0;
        if (law_ == CreepLaw::Norton) {
            g = nortonStrainRate(sigma, mat, T);
            double s = std::abs(sigma);
            double af = arrheniusFactor(mat.Q, mat.R, T);
            if (s > 1e-30) {
                dg_dsigma = mat.A * mat.n * std::pow(s, mat.n - 1.0) * af * (sigma >= 0.0 ? 1.0 : -1.0);
            }
        } else if (law_ == CreepLaw::TimeHardening) {
            g = timeHardeningStrainRate(sigma, t_new, mat, T);
            double s = std::abs(sigma);
            double af = arrheniusFactor(mat.Q, mat.R, T);
            if (s > 1e-30 && t_new > 0.0) {
                dg_dsigma = mat.A * mat.n * std::pow(s, mat.n - 1.0) * mat.m * std::pow(t_new, mat.m - 1.0) * af *
                            (sigma >= 0.0 ? 1.0 : -1.0);
            }
        } else {
            double eps_c_im = eps_c_old + implicit_theta_ * (eps_c_pred - eps_c_old);
            g = strainHardeningStrainRate(sigma, eps_c_im, mat, T);
            double s = std::abs(sigma);
            double e = std::abs(eps_c_im);
            double af = arrheniusFactor(mat.Q, mat.R, T);
            if (s > 1e-30) {
                dg_dsigma = mat.A * mat.n * std::pow(s, mat.n - 1.0) * std::pow(std::max(e, 1e-30), mat.m) * af;
                if (sigma < 0.0) {
                    dg_dsigma = -std::abs(dg_dsigma);
                }
            }
        }
        double R = eps_c_pred - eps_c_old - dt * g;
        double d_eps_c_pred_d_sigma = -1.0 / E;
        double dR_dsigma = d_eps_c_pred_d_sigma - dt * dg_dsigma;
        if (std::abs(dR_dsigma) < 1e-30) {
            break;
        }
        double ds = -R / dR_dsigma;
        sigma += ds;
        sigma = clampSigma(sigma);
        if (std::abs(R) < 1e-10 * (1.0 + std::abs(eps_c_pred))) {
            break;
        }
        if (std::abs(ds) < 1e-12 * (1.0 + std::abs(sigma))) {
            break;
        }
    }
    return sigma;
}

CreepStepResult CreepAnalysis::integrateConstantStress(double sigma0, double T, const std::vector<double>& time_points,
                                                       std::size_t n_elements) const {
    if (time_points.empty()) {
        throw std::invalid_argument("time_points must be non-empty");
    }
    CreepStepResult out;
    out.time = time_points.back();
    out.state.resize(n_elements);
    double t_prev = time_points.front();
    std::vector<double> eps_c(n_elements, 0.0);
    for (std::size_t e = 0; e < n_elements; ++e) {
        out.state[e].id = e;
        out.state[e].temperature = T;
        out.state[e].stress = sigma0;
    }
    for (std::size_t k = 1; k < time_points.size(); ++k) {
        double t = time_points[k];
        double dt = t - t_prev;
        if (!(dt >= 0.0)) {
            throw std::invalid_argument("time_points must be non-decreasing");
        }
        for (std::size_t e = 0; e < n_elements; ++e) {
            if (law_ == CreepLaw::Norton) {
                double r0 = nortonStrainRate(sigma0, mat_, T);
                double sigma_star = sigma0;
                double r1 = nortonStrainRate(sigma_star, mat_, T);
                eps_c[e] += dt * (implicit_theta_ * r1 + (1.0 - implicit_theta_) * r0);
            } else if (law_ == CreepLaw::TimeHardening) {
                eps_c[e] = timeHardeningCreepStrain(sigma0, mat_, T, t);
            } else {
                double rate_old = strainHardeningStrainRate(sigma0, eps_c[e], mat_, T);
                double eps_trial = eps_c[e] + dt * rate_old;
                double rate_new = strainHardeningStrainRate(sigma0, eps_trial, mat_, T);
                eps_c[e] += dt * (implicit_theta_ * rate_new + (1.0 - implicit_theta_) * rate_old);
            }
            out.state[e].creep_strain = eps_c[e];
        }
        t_prev = t;
    }
    if (law_ == CreepLaw::TimeHardening) {
        double t_end = time_points.back();
        for (std::size_t e = 0; e < n_elements; ++e) {
            eps_c[e] = timeHardeningCreepStrain(sigma0, mat_, T, t_end);
            out.state[e].creep_strain = eps_c[e];
        }
    }
    for (std::size_t e = 0; e < n_elements; ++e) {
        out.max_creep_strain = std::max(out.max_creep_strain, std::abs(out.state[e].creep_strain));
        out.max_stress = std::max(out.max_stress, std::abs(out.state[e].stress));
    }
    return out;
}

CreepStepResult CreepAnalysis::stressRelaxationConstantStrain(double eps_total, double T,
                                                              const std::vector<double>& time_points,
                                                              std::size_t n_elements) const {
    if (!(youngs_modulus_ > 0.0)) {
        throw std::invalid_argument("Young's modulus must be positive");
    }
    CreepStepResult out;
    out.state.resize(n_elements);
    double E = youngs_modulus_;
    std::vector<double> eps_c(n_elements, 0.0);
    double t_prev = time_points.front();
    for (std::size_t e = 0; e < n_elements; ++e) {
        out.state[e].id = e;
        out.state[e].temperature = T;
        out.state[e].stress = E * (eps_total - eps_c[e]);
    }
    for (std::size_t k = 1; k < time_points.size(); ++k) {
        double t = time_points[k];
        double dt = t - t_prev;
        if (!(dt >= 0.0)) {
            throw std::invalid_argument("time_points must be non-decreasing");
        }
        for (std::size_t e = 0; e < n_elements; ++e) {
            double sig = out.state[e].stress;
            auto residual = [&](double s) {
                double eps_el = s / E;
                double eps_c_new = eps_total - eps_el;
                double g = 0.0;
                if (law_ == CreepLaw::Norton) {
                    g = nortonStrainRate(s, mat_, T);
                } else if (law_ == CreepLaw::TimeHardening) {
                    g = timeHardeningStrainRate(s, t, mat_, T);
                } else {
                    g = strainHardeningStrainRate(s, eps_c[e], mat_, T);
                }
                return eps_c_new - eps_c[e] - dt * g;
            };
            auto resDeriv = [&](double s) {
                double d_eps_c_d_sig = -1.0 / E;
                double dg_ds = 0.0;
                double sabs = std::abs(s);
                double af = arrheniusFactor(mat_.Q, mat_.R, T);
                if (law_ == CreepLaw::Norton && sabs > 1e-30) {
                    dg_ds = mat_.A * mat_.n * std::pow(sabs, mat_.n - 1.0) * af * (s >= 0.0 ? 1.0 : -1.0);
                } else if (law_ == CreepLaw::TimeHardening && sabs > 1e-30 && t > 0.0) {
                    dg_ds = mat_.A * mat_.n * std::pow(sabs, mat_.n - 1.0) * mat_.m * std::pow(t, mat_.m - 1.0) * af *
                            (s >= 0.0 ? 1.0 : -1.0);
                } else if (law_ == CreepLaw::StrainHardening && sabs > 1e-30) {
                    double eabs = std::abs(eps_c[e]);
                    dg_ds = mat_.A * mat_.n * std::pow(sabs, mat_.n - 1.0) * std::pow(std::max(eabs, 1e-30), mat_.m) * af;
                    if (s < 0.0) {
                        dg_ds = -std::abs(dg_ds);
                    }
                }
                return d_eps_c_d_sig - dt * dg_ds;
            };
            for (int it = 0; it < 40; ++it) {
                double R = residual(sig);
                if (std::abs(R) < 1e-10) {
                    break;
                }
                double dR = resDeriv(sig);
                if (std::abs(dR) < 1e-30) {
                    break;
                }
                sig -= R / dR;
                sig = clampSigma(sig);
            }
            double eps_el_f = sig / E;
            eps_c[e] = eps_total - eps_el_f;
            out.state[e].stress = sig;
            out.state[e].creep_strain = eps_c[e];
        }
        t_prev = t;
    }
    for (std::size_t e = 0; e < n_elements; ++e) {
        out.max_creep_strain = std::max(out.max_creep_strain, std::abs(out.state[e].creep_strain));
        out.max_stress = std::max(out.max_stress, std::abs(out.state[e].stress));
    }
    out.time = time_points.back();
    return out;
}

CreepStepResult CreepAnalysis::coupledElasticCreepExplicit(const std::vector<double>& elastic_strain_history,
                                                           const std::vector<double>& temperatures,
                                                           const std::vector<double>& time_points) const {
    if (elastic_strain_history.size() != temperatures.size() || elastic_strain_history.size() != time_points.size()) {
        throw std::invalid_argument("coupledElasticCreepExplicit: vector sizes must match");
    }
    CreepStepResult out;
    std::size_t n = elastic_strain_history.size();
    out.state.resize(n);
    double eps_c = 0.0;
    double E = youngs_modulus_;
    for (std::size_t i = 0; i < n; ++i) {
        double T = temperatures[i];
        double eps_el_cmd = elastic_strain_history[i];
        double sigma = E * (eps_el_cmd - eps_c);
        double rate = 0.0;
        if (law_ == CreepLaw::Norton) {
            rate = nortonStrainRate(sigma, mat_, T);
        } else if (law_ == CreepLaw::TimeHardening) {
            double t = std::max(time_points[i], 1e-30);
            rate = timeHardeningStrainRate(sigma, t, mat_, T);
        } else {
            rate = strainHardeningStrainRate(sigma, eps_c, mat_, T);
        }
        double dt = 0.0;
        if (i > 0) {
            dt = time_points[i] - time_points[i - 1];
        }
        eps_c += rate * std::max(dt, 0.0);
        out.state[i].id = i;
        out.state[i].creep_strain = eps_c;
        out.state[i].stress = E * (eps_el_cmd - eps_c);
        out.state[i].temperature = T;
        out.max_creep_strain = std::max(out.max_creep_strain, std::abs(eps_c));
        out.max_stress = std::max(out.max_stress, std::abs(out.state[i].stress));
    }
    if (!time_points.empty()) {
        out.time = time_points.back();
    }
    return out;
}

CreepStepResult CreepAnalysis::coupledElasticCreepImplicit(const std::vector<double>& total_strain_targets,
                                                           const std::vector<double>& temperatures,
                                                           const std::vector<double>& time_points) const {
    if (total_strain_targets.size() != temperatures.size() || total_strain_targets.size() != time_points.size()) {
        throw std::invalid_argument("coupledElasticCreepImplicit: vector sizes must match");
    }
    CreepStepResult out;
    std::size_t n = total_strain_targets.size();
    out.state.resize(n);
    double eps_c = 0.0;
    double sigma = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double T = temperatures[i];
        double eps_tot = total_strain_targets[i];
        double dt = 0.0;
        if (i > 0) {
            dt = time_points[i] - time_points[i - 1];
        }
        if (dt > 0.0) {
            sigma = implicitSolveSigma(eps_tot, eps_c, dt, T, sigma);
            double E = youngs_modulus_;
            double eps_el = sigma / E;
            eps_c = eps_tot - eps_el;
        } else {
            sigma = youngs_modulus_ * (eps_tot - eps_c);
        }
        out.state[i].id = i;
        out.state[i].creep_strain = eps_c;
        out.state[i].stress = sigma;
        out.state[i].temperature = T;
        out.max_creep_strain = std::max(out.max_creep_strain, std::abs(eps_c));
        out.max_stress = std::max(out.max_stress, std::abs(sigma));
    }
    if (!time_points.empty()) {
        out.time = time_points.back();
    }
    return out;
}

} // namespace webaster::gpu
