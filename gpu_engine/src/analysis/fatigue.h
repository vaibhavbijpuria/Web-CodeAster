#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace webaster::gpu {

enum class MeanStressCorrection { None, Goodman, Soderberg, Gerber };

struct SNPoint {
    double stress_amplitude{0.0};
    double cycles{0.0};
};

struct RainflowCycle {
    double range{0.0};
    double amplitude{0.0};
    double mean{0.0};
    double count{1.0};
};

struct FatigueElementResult {
    std::size_t element_id{0};
    double life_cycles{0.0};
    double damage{0.0};
    double critical_plane_angle_rad{0.0};
};

struct FatigueSummary {
    std::vector<FatigueElementResult> per_element;
    std::size_t critical_element_id{0};
    double min_life_cycles{0.0};
    double max_damage{0.0};
};

class FatigueAnalysis {
public:
    FatigueAnalysis() = default;

    void setYoungsModulus(double E) { youngs_modulus_ = E; }
    void setUltimateStrength(double uts) { ultimate_strength_ = uts; }
    void setYieldStrength(double ys) { yield_strength_ = ys; }

    void loadSNCurve(const std::vector<SNPoint>& ascending_stress);

    void setCoffinMansonParams(double sigma_f_prime, double b, double eps_f_prime, double c) {
        sigma_f_prime_ = sigma_f_prime;
        b_cm_ = b;
        eps_f_prime_ = eps_f_prime;
        c_cm_ = c;
    }

    void setNeuberKt(double Kt) { neuber_Kt_ = Kt; }

    void setMeanStressCorrection(MeanStressCorrection m) { mean_corr_ = m; }

    double snCyclesForAmplitude(double stress_amp) const;

    double minerDamageFromCycles(const std::vector<RainflowCycle>& cycles) const;

    static std::vector<double> extractStressExtrema(const std::vector<double>& history);

    static std::vector<RainflowCycle> rainflowCount(const std::vector<double>& stress_history);

    double strainLifeCycles(double eps_a, double mean_stress = 0.0) const;

    double neuberAdjustedStrainAmplitude(double eps_nominal, double E, double Kt) const;

    double applyMeanStressToAmplitude(double Sa, double Sm, MeanStressCorrection method) const;

    static double vonMisesRange(double dsxx, double dsyy, double dszz, double dsxy, double dsyz, double dszx);

    double criticalPlaneDamageIndex(double dsxx, double dsyy, double dsxy, int plane_samples = 180) const;

    double criticalPlaneAngleRad(double dsxx, double dsyy, double dsxy, int plane_samples = 180) const;

    FatigueSummary evaluateSNPerElement(const std::vector<std::vector<double>>& stress_histories_per_element) const;

    FatigueSummary evaluateENPerElement(const std::vector<std::vector<double>>& strain_histories_per_element,
                                        const std::vector<std::vector<double>>& mean_stress_per_element = {}) const;

    FatigueSummary evaluateMultiaxialSN(
        const std::vector<std::vector<double>>& dsxx, const std::vector<std::vector<double>>& dsyy,
        const std::vector<std::vector<double>>& dszz, const std::vector<std::vector<double>>& dsxy,
        const std::vector<std::vector<double>>& dsyz, const std::vector<std::vector<double>>& dszx) const;

    static FatigueSummary mergeWithCriticalLocations(const FatigueSummary& s);

private:
    double interpolateLogLog(double S, const std::vector<SNPoint>& curve) const;
    static double coffinMansonResidual(double N, double eps_a, double E, double sigma_fp, double b, double efp, double c);

    std::vector<SNPoint> sn_curve_;
    double youngs_modulus_{200e9};
    double ultimate_strength_{450e6};
    double yield_strength_{350e6};
    double sigma_f_prime_{900e6};
    double b_cm_{-0.12};
    double eps_f_prime_{0.35};
    double c_cm_{-0.60};
    double neuber_Kt_{1.0};
    MeanStressCorrection mean_corr_{MeanStressCorrection::Goodman};
};

} // namespace webaster::gpu
