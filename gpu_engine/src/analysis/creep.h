#pragma once

#include <cstddef>
#include <vector>

namespace webaster::gpu {

enum class CreepLaw { Norton, TimeHardening, StrainHardening };

struct CreepMaterialParams {
    double A{1e-20};
    double n{3.0};
    double m{0.25};
    double Q{0.0};
    double R{8.314462618};
};

struct CreepElementState {
    std::size_t id{0};
    double creep_strain{0.0};
    double stress{0.0};
    double temperature{293.15};
};

struct CreepStepResult {
    double time{0.0};
    std::vector<CreepElementState> state;
    double max_creep_strain{0.0};
    double max_stress{0.0};
};

class CreepAnalysis {
public:
    CreepAnalysis() = default;

    void setLaw(CreepLaw law) { law_ = law; }
    void setMaterial(const CreepMaterialParams& p) { mat_ = p; }
    void setYoungsModulus(double E) { youngs_modulus_ = E; }
    void setImplicitTheta(double theta) { implicit_theta_ = theta; }

    static double nortonStrainRate(double sigma, const CreepMaterialParams& mat, double T);

    static double timeHardeningCreepStrain(double sigma, const CreepMaterialParams& mat, double T, double t);

    static double strainHardeningStrainRate(double sigma, double eps_c, const CreepMaterialParams& mat, double T);

    CreepStepResult integrateConstantStress(double sigma0, double T, const std::vector<double>& time_points,
                                            std::size_t n_elements) const;

    CreepStepResult stressRelaxationConstantStrain(double eps_total, double T, const std::vector<double>& time_points,
                                                   std::size_t n_elements) const;

    CreepStepResult coupledElasticCreepExplicit(const std::vector<double>& elastic_strain_history,
                                                const std::vector<double>& temperatures,
                                                const std::vector<double>& time_points) const;

    CreepStepResult coupledElasticCreepImplicit(const std::vector<double>& total_strain_targets,
                                                const std::vector<double>& temperatures,
                                                const std::vector<double>& time_points) const;

    static CreepMaterialParams temperatureScaledParams(const CreepMaterialParams& base, double T_ref, double T,
                                                       double Q_activation);

private:
    double implicitSolveSigma(double eps_total, double eps_c_old, double dt, double T, double sigma_guess) const;

    CreepLaw law_{CreepLaw::Norton};
    CreepMaterialParams mat_{};
    double youngs_modulus_{200e9};
    double implicit_theta_{1.0};
};

} // namespace webaster::gpu
