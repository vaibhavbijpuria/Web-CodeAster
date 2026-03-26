#include "thermal_transient.h"

#include "../core/gpu_memory.h"
#include "../core/timer.h"
#include "../solvers/jacobi_precond.h"
#include "../solvers/pcg_solver.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace webaster::gpu {

namespace {

float host_element_volume_estimate(const std::vector<float>& coords, const std::vector<int>& conn, int t0, int nn) {
    if (nn < 4) {
        float xmin = 1e30f, xmax = -1e30f, ymin = 1e30f, ymax = -1e30f, zmin = 1e30f, zmax = -1e30f;
        for (int a = 0; a < nn; ++a) {
            int nid = conn[static_cast<std::size_t>(t0 + a)];
            float x = coords[static_cast<std::size_t>(nid) * 3 + 0];
            float y = coords[static_cast<std::size_t>(nid) * 3 + 1];
            float z = coords[static_cast<std::size_t>(nid) * 3 + 2];
            xmin = std::min(xmin, x);
            xmax = std::max(xmax, x);
            ymin = std::min(ymin, y);
            ymax = std::max(ymax, y);
            zmin = std::min(zmin, z);
            zmax = std::max(zmax, z);
        }
        float vx = std::max(1e-12f, xmax - xmin);
        float vy = std::max(1e-12f, ymax - ymin);
        float vz = std::max(1e-12f, zmax - zmin);
        return vx * vy * vz;
    }
    float xmin = 1e30f, xmax = -1e30f, ymin = 1e30f, ymax = -1e30f, zmin = 1e30f, zmax = -1e30f;
    for (int a = 0; a < nn; ++a) {
        int nid = conn[static_cast<std::size_t>(t0 + a)];
        float x = coords[static_cast<std::size_t>(nid) * 3 + 0];
        float y = coords[static_cast<std::size_t>(nid) * 3 + 1];
        float z = coords[static_cast<std::size_t>(nid) * 3 + 2];
        xmin = std::min(xmin, x);
        xmax = std::max(xmax, x);
        ymin = std::min(ymin, y);
        ymax = std::max(ymax, y);
        zmin = std::min(zmin, z);
        zmax = std::max(zmax, z);
    }
    float vx = std::max(1e-12f, xmax - xmin);
    float vy = std::max(1e-12f, ymax - ymin);
    float vz = std::max(1e-12f, zmax - zmin);
    return vx * vy * vz;
}

void host_add_diag_to_csr(CSRMatrix& K, const std::vector<float>& add) {
    const int n = static_cast<int>(K.rows());
    if (static_cast<int>(add.size()) != n) {
        throw std::invalid_argument("thermal_transient: diagonal add size mismatch");
    }
    std::vector<int> rp(static_cast<std::size_t>(n + 1));
    std::vector<int> ci(K.nnz());
    std::vector<float> va(K.nnz());
    memcpy_d2h_sync(rp.data(), K.rowPtr(), rp.size() * sizeof(int));
    if (K.nnz() > 0) {
        memcpy_d2h_sync(ci.data(), K.colIdx(), ci.size() * sizeof(int));
        memcpy_d2h_sync(va.data(), K.values(), va.size() * sizeof(float));
    }
    for (int r = 0; r < n; ++r) {
        int s = rp[static_cast<std::size_t>(r)];
        int e = rp[static_cast<std::size_t>(r + 1)];
        for (int k = s; k < e; ++k) {
            if (ci[static_cast<std::size_t>(k)] == r) {
                va[static_cast<std::size_t>(k)] += add[static_cast<std::size_t>(r)];
                break;
            }
        }
    }
    if (K.nnz() > 0) {
        memcpy_h2d_sync(K.values(), va.data(), va.size() * sizeof(float));
    }
}

} // namespace

ThermalTransientAnalysis::ThermalTransientAnalysis() = default;

float ThermalTransientAnalysis::thermalConductivityAt(int elemId, float avgT,
                                                      const std::vector<float>& matHost) const {
    (void)avgT;
    std::size_t base = static_cast<std::size_t>(elemId) * 16;
    float k0 = matHost[base + 0];
    if (nonlinearThermal_) {
        float dk = matHost[base + 3];
        float tref = matHost[base + 4];
        return std::max(1e-12f, k0 + dk * (avgT - tref));
    }
    return std::max(1e-12f, k0);
}

void ThermalTransientAnalysis::assembleLumpedThermalCapacity(const GPUMesh& mesh,
                                                           const MaterialManager& materials,
                                                           std::vector<float>& capacityPerNode) const {
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    const int nEl = static_cast<int>(mesh.getElementCount());
    capacityPerNode.assign(static_cast<std::size_t>(nNodes), 0.f);

    std::vector<float> coords(static_cast<std::size_t>(nNodes) * 3);
    memcpy_d2h_sync(coords.data(), mesh.getNodeCoords(), coords.size() * sizeof(float));

    std::vector<int> offsets(static_cast<std::size_t>(nEl) + 1);
    std::vector<int> conn;
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nEl)]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }

    std::vector<float> mat(static_cast<std::size_t>(materials.elementCount()) * 16, 0.f);
    if (materials.elementCount() > 0) {
        memcpy_d2h_sync(mat.data(), materials.materialData(), mat.size() * sizeof(float));
    }

    for (int e = 0; e < nEl; ++e) {
        int t0 = offsets[static_cast<std::size_t>(e)];
        int t1 = offsets[static_cast<std::size_t>(e + 1)];
        int nn = t1 - t0;
        float vol = host_element_volume_estimate(coords, conn, t0, nn);
        float rho = mat[static_cast<std::size_t>(e) * 16 + 1];
        float cp = mat[static_cast<std::size_t>(e) * 16 + 2];
        if (rho <= 0.f) {
            rho = 2700.f;
        }
        if (cp <= 0.f) {
            cp = 900.f;
        }
        float cElem = rho * cp * vol;
        float per = cElem / std::max(1, nn);
        for (int a = 0; a < nn; ++a) {
            int nid = conn[static_cast<std::size_t>(t0 + a)];
            capacityPerNode[static_cast<std::size_t>(nid)] += per;
        }
    }
}

CSRMatrix ThermalTransientAnalysis::buildEffectiveStiffness(const GPUMesh& mesh,
                                                          const MaterialManager& materials,
                                                          const std::vector<float>& capacityPerNode,
                                                          float invDt,
                                                          float referenceTemperature) const {
    (void)invDt;
    AssemblyManager asmgr;
    CSRMatrix Kbase = asmgr.assembleStiffnessMatrix(mesh, materials, AnalysisType::THERMAL);
    if (nonlinearThermal_) {
        std::vector<float> mat(static_cast<std::size_t>(materials.elementCount()) * 16, 0.f);
        if (materials.elementCount() > 0) {
            memcpy_d2h_sync(mat.data(), materials.materialData(), mat.size() * sizeof(float));
        }
        const int ne = static_cast<int>(materials.elementCount());
        float sumScale = 0.f;
        int cnt = 0;
        for (int e = 0; e < ne; ++e) {
            float k0 = mat[static_cast<std::size_t>(e) * 16 + 0];
            float kEff = thermalConductivityAt(e, referenceTemperature, mat);
            float scale = kEff / std::max(1e-30f, k0);
            sumScale += scale;
            cnt++;
        }
        float avgScale = (cnt > 0) ? (sumScale / static_cast<float>(cnt)) : 1.f;
        if (Kbase.nnz() > 0) {
            std::vector<float> va(Kbase.nnz());
            memcpy_d2h_sync(va.data(), Kbase.values(), va.size() * sizeof(float));
            for (float& v : va) {
                v *= avgScale;
            }
            memcpy_h2d_sync(Kbase.values(), va.data(), va.size() * sizeof(float));
        }
    }
    CSRMatrix K = Kbase;
    std::vector<float> diagAdd(capacityPerNode.size());
    for (std::size_t i = 0; i < capacityPerNode.size(); ++i) {
        diagAdd[i] = capacityPerNode[i] * invDt;
    }
    host_add_diag_to_csr(K, diagAdd);
    return K;
}

void ThermalTransientAnalysis::addDiagonalContribution(CSRMatrix& K,
                                                       const std::vector<float>& diagAddHost) const {
    host_add_diag_to_csr(K, diagAddHost);
}

void ThermalTransientAnalysis::computeRhsWithCapacity(const DenseVector& Q,
                                                    const std::vector<float>& capacityPerNode, float invDt,
                                                    const DenseVector& Tn, DenseVector& rhs) const {
    if (Q.size() != Tn.size() || rhs.size() != Q.size()) {
        throw std::invalid_argument("computeRhsWithCapacity: size mismatch");
    }
    std::vector<float> qh(Q.size());
    std::vector<float> th(Tn.size());
    memcpy_d2h_sync(qh.data(), Q.data(), qh.size() * sizeof(float));
    memcpy_d2h_sync(th.data(), Tn.data(), th.size() * sizeof(float));
    std::vector<float> rh(rhs.size());
    for (std::size_t i = 0; i < rh.size(); ++i) {
        float c = capacityPerNode[i];
        rh[i] = qh[i] + c * invDt * th[i];
    }
    memcpy_h2d_sync(rhs.data(), rh.data(), rh.size() * sizeof(float));
}

float ThermalTransientAnalysis::hostL2Delta(const DenseVector& a, const DenseVector& b) const {
    std::vector<float> ah(a.size()), bh(b.size());
    memcpy_d2h_sync(ah.data(), a.data(), ah.size() * sizeof(float));
    memcpy_d2h_sync(bh.data(), b.data(), bh.size() * sizeof(float));
    float s = 0.f;
    for (std::size_t i = 0; i < ah.size(); ++i) {
        float d = ah[i] - bh[i];
        s += d * d;
    }
    return std::sqrt(s);
}

bool ThermalTransientAnalysis::shouldRecordSample(float tPrev, float tCurr,
                                                std::size_t& outputIndex) const {
    if (outputTimes_.empty() || outputIndex >= outputTimes_.size()) {
        return false;
    }
    float tgt = outputTimes_[outputIndex];
    if (tPrev < tgt && tCurr + 1e-8f >= tgt) {
        return true;
    }
    return false;
}

ThermalTransientAnalysis::TransientThermalResult
ThermalTransientAnalysis::solve(const GPUMesh& mesh, const MaterialManager& materials,
                                const std::vector<BoundaryCondition>& bcs,
                                const std::vector<LoadCondition>& heatLoads, float tEnd) {
    TransientThermalResult out{};
    if (tEnd <= 0.f) {
        return out;
    }

    GPUTimer tAsm;
    tAsm.start();

    std::vector<float> capacityPerNode;
    assembleLumpedThermalCapacity(mesh, materials, capacityPerNode);

    AssemblyManager asmgrLoads;
    DenseVector Q0 = asmgrLoads.assembleLoadVector(mesh, heatLoads, materials, AnalysisType::THERMAL);

    tAsm.stop();
    out.assemblyTime_ms = tAsm.elapsed_ms();

    const int n = static_cast<int>(mesh.getNodeCount());
    DenseVector Tn(static_cast<std::size_t>(n));
    Tn.fill(0.f);

    float t = 0.f;
    float dt = fixedDt_;
    if (stepMode_ == ThermalTimeStepMode::ADAPTIVE_BASIC) {
        dt = std::min(dtMax_, std::max(dtMin_, fixedDt_));
    }

    std::size_t outIdx = 0;
    GPUTimer tSol;
    tSol.start();

    int totalSolves = 0;
    int totalNonlinear = 0;

    while (t + 1e-20f < tEnd) {
        float tNext = std::min(tEnd, t + dt);
        float actualDt = tNext - t;
        float invDt = 1.f / actualDt;

        bool stepOk = true;
        for (int nl = 0; nl < (nonlinearThermal_ ? maxNonlinearIter_ : 1); ++nl) {
            std::vector<float> tHost(static_cast<std::size_t>(n));
            memcpy_d2h_sync(tHost.data(), Tn.data(), tHost.size() * sizeof(float));
            float tAvg = 0.f;
            for (float v : tHost) {
                tAvg += v;
            }
            tAvg /= static_cast<float>(std::max(1, n));

            CSRMatrix Keff = buildEffectiveStiffness(mesh, materials, capacityPerNode, invDt, tAvg);
            DenseVector Q = Q0;
            AssemblyManager asmBC;
            asmBC.applyBoundaryConditions(Keff, Q, bcs, BCMethod::PENALTY);

            DenseVector rhs(Q.size());
            computeRhsWithCapacity(Q, capacityPerNode, invDt, Tn, rhs);

            DenseVector Tnp1(rhs.size());
            Tnp1.fill(0.f);
            JacobiPreconditioner prec;
            prec.setup(Keff);
            PCGSolver pcg(tolerance_, maxIter_);
            auto sr = pcg.solve(Keff, rhs, Tnp1, prec);
            totalSolves++;
            if (nonlinearThermal_) {
                float delta = hostL2Delta(Tnp1, Tn);
                Tn = std::move(Tnp1);
                totalNonlinear++;
                if (delta < nonlinearTol_) {
                    stepOk = true;
                    break;
                }
                if (nl == maxNonlinearIter_ - 1) {
                    stepOk = (delta < nonlinearTol_ * 10.f);
                }
            } else {
                Tn = std::move(Tnp1);
                (void)sr;
                break;
            }
        }

        if (!stepOk) {
            out.convergedNonlinear = false;
        }

        float tPrev = t;
        t = tNext;

        while (shouldRecordSample(tPrev, t, outIdx)) {
            TimePointSample s;
            s.time = outputTimes_[outIdx];
            s.temperature = DenseVector(Tn.size());
            memcpy_h2d_sync(s.temperature.data(), Tn.data(), Tn.size() * sizeof(float));
            out.samples.push_back(std::move(s));
            outIdx++;
        }

        if (stepMode_ == ThermalTimeStepMode::ADAPTIVE_BASIC) {
            float rateEst = 0.f;
            std::vector<float> th(static_cast<std::size_t>(n));
            memcpy_d2h_sync(th.data(), Tn.data(), th.size() * sizeof(float));
            for (float v : th) {
                rateEst = std::max(rateEst, std::abs(v));
            }
            float scale = 1.f;
            if (rateEst > 1.f) {
                scale = 0.85f;
            } else if (rateEst < 0.25f) {
                scale = adaptiveGrowth_;
            }
            float newDt = dt * scale;
            newDt = std::min(dtMax_, std::max(dtMin_, newDt));
            dt = newDt;
        }
    }

    tSol.stop();
    out.solveTime_ms = tSol.elapsed_ms();
    out.finalTemperature = std::move(Tn);
    out.totalLinearSolves = totalSolves;
    out.totalNonlinearIterations = totalNonlinear;

    return out;
}

} // namespace webaster::gpu
