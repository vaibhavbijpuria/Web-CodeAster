#include "dynamic_explicit.h"

#include "../core/gpu_memory.h"
#include "../core/timer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace webaster::gpu {

namespace {

float host_element_extent(const std::vector<float>& coords, const std::vector<int>& conn, int t0, int nn) {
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
    return std::cbrt(vx * vy * vz);
}

} // namespace

DynamicExplicitAnalysis::DynamicExplicitAnalysis() = default;

void DynamicExplicitAnalysis::assembleLumpedMassDiagonal(const GPUMesh& mesh, const MaterialManager& materials,
                                                         DenseVector& lumped) const {
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    const int nEl = static_cast<int>(mesh.getElementCount());
    lumped = DenseVector(static_cast<std::size_t>(nNodes) * 3);
    lumped.fill(0.f);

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
        float rho = mat[static_cast<std::size_t>(e) * 16 + 2];
        if (rho <= 0.f) {
            rho = 7850.f;
        }
        rho *= cfg_.densityScale;
        int t0 = offsets[static_cast<std::size_t>(e)];
        int t1 = offsets[static_cast<std::size_t>(e + 1)];
        int nn = t1 - t0;
        float h = host_element_extent(coords, conn, t0, nn);
        float vol = h * h * h;
        float m = rho * vol / std::max(1, nn);
        for (int a = 0; a < nn; ++a) {
            int nid = conn[static_cast<std::size_t>(t0 + a)];
            for (int c = 0; c < 3; ++c) {
                int d = nid * 3 + c;
                float v = 0.f;
                memcpy_d2h_sync(&v, lumped.data() + d, sizeof(float));
                v += m;
                memcpy_h2d_sync(lumped.data() + d, &v, sizeof(float));
            }
        }
    }
}

float DynamicExplicitAnalysis::estimateMinElementLength(const GPUMesh& mesh) const {
    const int nEl = static_cast<int>(mesh.getElementCount());
    if (nEl <= 0) {
        return 1e-3f;
    }
    std::vector<float> coords(static_cast<std::size_t>(mesh.getNodeCount()) * 3);
    memcpy_d2h_sync(coords.data(), mesh.getNodeCoords(), coords.size() * sizeof(float));

    std::vector<int> offsets(static_cast<std::size_t>(nEl) + 1);
    std::vector<int> conn;
    memcpy_d2h_sync(offsets.data(), mesh.getElementOffsets(), offsets.size() * sizeof(int));
    conn.resize(static_cast<std::size_t>(offsets[static_cast<std::size_t>(nEl)]));
    if (!conn.empty()) {
        memcpy_d2h_sync(conn.data(), mesh.getElementConnectivity(), conn.size() * sizeof(int));
    }

    float hmin = 1e30f;
    for (int e = 0; e < nEl; ++e) {
        int t0 = offsets[static_cast<std::size_t>(e)];
        int t1 = offsets[static_cast<std::size_t>(e + 1)];
        int nn = t1 - t0;
        float h = host_element_extent(coords, conn, t0, nn);
        hmin = std::min(hmin, h);
    }
    return std::max(1e-12f, hmin);
}

float DynamicExplicitAnalysis::estimateWaveSpeed(const MaterialManager& materials) const {
    if (materials.elementCount() == 0) {
        return 5000.f;
    }
    std::vector<float> mat(static_cast<std::size_t>(materials.elementCount()) * 16);
    memcpy_d2h_sync(mat.data(), materials.materialData(), mat.size() * sizeof(float));
    float E = mat[0];
    float nu = mat[1];
    float rho = mat[2];
    if (rho <= 0.f) {
        rho = 7850.f;
    }
    float mu = E / (2.f * (1.f + nu));
    float lambda = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
    float c = std::sqrt(std::max(1e-6f, (lambda + 2.f * mu) / rho));
    return c;
}

float DynamicExplicitAnalysis::computeCriticalTimeStep(float Lmin, float cWave) const {
    float dt = cfg_.safetyFactor * (Lmin / std::max(1e-12f, cWave));
    return dt;
}

void DynamicExplicitAnalysis::applyPenaltyBCsToVectors(const std::vector<BoundaryCondition>& bcs,
                                                       const DenseVector& u, DenseVector& maskPinned,
                                                       std::vector<int>& hostDofs) const {
    (void)u;
    hostDofs.clear();
    maskPinned = DenseVector(u.size());
    maskPinned.fill(1.f);
    for (const auto& bc : bcs) {
        for (int nid : bc.nodeIds) {
            for (int d = 0; d < 6; ++d) {
                if (bc.dofMask[d]) {
                    int gd = nid * 3 + d;
                    if (gd >= 0 && static_cast<std::size_t>(gd) < u.size()) {
                        float z = 0.f;
                        memcpy_h2d_sync(maskPinned.data() + gd, &z, sizeof(float));
                        hostDofs.push_back(gd);
                    }
                }
            }
        }
    }
}

void DynamicExplicitAnalysis::computeInternalForce(const CSRMatrix& K, const DenseVector& u,
                                                   DenseVector& fInt) const {
    fInt = DenseVector(u.size());
    fInt.fill(0.f);
    K.spmv(u, fInt, 1.f, 0.f);
    fInt.scale(-1.f);
}

void DynamicExplicitAnalysis::addRayleighDamping(const CSRMatrix& K, const DenseVector& Mdiag,
                                                 const DenseVector& u, const DenseVector& v,
                                                 DenseVector& fDamp) const {
    DenseVector ku(u.size());
    ku.fill(0.f);
    K.spmv(u, ku, 1.f, 0.f);
    std::vector<float> mh(Mdiag.size());
    std::vector<float> vh(v.size());
    memcpy_d2h_sync(mh.data(), Mdiag.data(), mh.size() * sizeof(float));
    memcpy_d2h_sync(vh.data(), v.data(), vh.size() * sizeof(float));
    std::vector<float> mv(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        mv[i] = mh[i] * vh[i];
    }
    DenseVector Mv(v.size());
    memcpy_h2d_sync(Mv.data(), mv.data(), mv.size() * sizeof(float));
    DenseVector tmp = ku;
    tmp.scale(cfg_.rayleighBeta);
    fDamp += tmp;
    Mv.scale(cfg_.rayleighAlpha);
    fDamp += Mv;
}

void DynamicExplicitAnalysis::addArtificialViscosity(const GPUMesh& mesh, const DenseVector& uPrev,
                                                     const DenseVector& uCurr, DenseVector& fAux) const {
    (void)mesh;
    if (cfg_.artificialViscosity <= 0.f) {
        return;
    }
    std::vector<float> up(uPrev.size());
    std::vector<float> uc(uCurr.size());
    memcpy_d2h_sync(up.data(), uPrev.data(), up.size() * sizeof(float));
    memcpy_d2h_sync(uc.data(), uCurr.data(), uc.size() * sizeof(float));
    std::vector<float> fh(fAux.size());
    memcpy_d2h_sync(fh.data(), fAux.data(), fh.size() * sizeof(float));
    for (std::size_t i = 0; i < up.size(); ++i) {
        float rate = uc[i] - up[i];
        fh[i] -= cfg_.artificialViscosity * rate;
    }
    memcpy_h2d_sync(fAux.data(), fh.data(), fh.size() * sizeof(float));
}

void DynamicExplicitAnalysis::contactPenalties(const GPUMesh& mesh, const DenseVector& u,
                                               DenseVector& fContact) const {
    if (!cfg_.enableContact) {
        return;
    }
    const int nNodes = static_cast<int>(mesh.getNodeCount());
    std::vector<float> coords(static_cast<std::size_t>(nNodes) * 3);
    memcpy_d2h_sync(coords.data(), mesh.getNodeCoords(), coords.size() * sizeof(float));
    std::vector<float> uh(u.size());
    memcpy_d2h_sync(uh.data(), u.data(), uh.size() * sizeof(float));
    std::vector<float> fc(fContact.size());
    memcpy_d2h_sync(fc.data(), fContact.data(), fc.size() * sizeof(float));

    for (int i = 0; i < nNodes; ++i) {
        for (int j = i + 1; j < nNodes; ++j) {
            float dx = coords[static_cast<std::size_t>(j) * 3 + 0] - coords[static_cast<std::size_t>(i) * 3 + 0] +
                       (uh[static_cast<std::size_t>(j) * 3 + 0] - uh[static_cast<std::size_t>(i) * 3 + 0]);
            float dy = coords[static_cast<std::size_t>(j) * 3 + 1] - coords[static_cast<std::size_t>(i) * 3 + 1] +
                       (uh[static_cast<std::size_t>(j) * 3 + 1] - uh[static_cast<std::size_t>(i) * 3 + 1]);
            float dz = coords[static_cast<std::size_t>(j) * 3 + 2] - coords[static_cast<std::size_t>(i) * 3 + 2] +
                       (uh[static_cast<std::size_t>(j) * 3 + 2] - uh[static_cast<std::size_t>(i) * 3 + 2]);
            float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            float pen = cfg_.contactPenalty;
            float gap = cfg_.contactGap;
            if (dist < gap) {
                float nx = dx / (dist + 1e-20f);
                float ny = dy / (dist + 1e-20f);
                float nz = dz / (dist + 1e-20f);
                float fmag = pen * (gap - dist);
                for (int c = 0; c < 3; ++c) {
                    float ex = (c == 0) ? nx : ((c == 1) ? ny : nz);
                    fc[static_cast<std::size_t>(i) * 3 + c] -= fmag * ex;
                    fc[static_cast<std::size_t>(j) * 3 + c] += fmag * ex;
                }
            }
        }
    }
    memcpy_h2d_sync(fContact.data(), fc.data(), fc.size() * sizeof(float));
}

DynamicExplicitEnergy DynamicExplicitAnalysis::computeEnergy(const CSRMatrix& K, const DenseVector& Mdiag,
                                                             const DenseVector& u, const DenseVector& v,
                                                             const DenseVector& fExt) const {
    DynamicExplicitEnergy e{};
    std::vector<float> uh(u.size());
    std::vector<float> vh(v.size());
    std::vector<float> mh(Mdiag.size());
    memcpy_d2h_sync(uh.data(), u.data(), uh.size() * sizeof(float));
    memcpy_d2h_sync(vh.data(), v.data(), vh.size() * sizeof(float));
    memcpy_d2h_sync(mh.data(), Mdiag.data(), mh.size() * sizeof(float));
    for (std::size_t i = 0; i < uh.size(); ++i) {
        e.kinetic += 0.5f * mh[i] * vh[i] * vh[i];
    }
    DenseVector Ku(u.size());
    Ku.fill(0.f);
    K.spmv(u, Ku, 1.f, 0.f);
    std::vector<float> kuh(Ku.size());
    memcpy_d2h_sync(kuh.data(), Ku.data(), kuh.size() * sizeof(float));
    for (std::size_t i = 0; i < uh.size(); ++i) {
        e.potential += 0.5f * uh[i] * kuh[i];
    }
    std::vector<float> fh(fExt.size());
    memcpy_d2h_sync(fh.data(), fExt.data(), fExt.size() * sizeof(float));
    for (std::size_t i = 0; i < uh.size(); ++i) {
        e.externalWork += fh[i] * uh[i];
    }
    return e;
}

DynamicExplicitAnalysis::ExplicitResult
DynamicExplicitAnalysis::solve(const GPUMesh& mesh, const MaterialManager& materials,
                               const std::vector<BoundaryCondition>& bcs, const std::vector<LoadCondition>& loads) {
    ExplicitResult out{};
    GPUTimer wall;
    wall.start();

    AssemblyManager asmgr;
    CSRMatrix K = asmgr.assembleStiffnessMatrix(mesh, materials, AnalysisType::STATIC_3D);
    DenseVector F = asmgr.assembleLoadVector(mesh, loads, materials, AnalysisType::STATIC_3D);

    DenseVector Mdiag;
    assembleLumpedMassDiagonal(mesh, materials, Mdiag);

    float Lmin = estimateMinElementLength(mesh);
    float c = estimateWaveSpeed(materials);
    float dtCrit = computeCriticalTimeStep(Lmin, c);
    out.criticalTimeStep = dtCrit;
    float dt = cfg_.useAutomaticTimeStep ? dtCrit : cfg_.userTimeStep;
    dt = std::max(1e-20f, dt);
    out.usedTimeStep = dt;

    const int ndof = static_cast<int>(F.size());
    DenseVector u(static_cast<std::size_t>(ndof));
    DenseVector uPrev(static_cast<std::size_t>(ndof));
    DenseVector v(static_cast<std::size_t>(ndof));
    u.fill(0.f);
    uPrev.fill(0.f);
    v.fill(0.f);

    DenseVector maskPinned;
    std::vector<int> pinnedDofs;
    applyPenaltyBCsToVectors(bcs, u, maskPinned, pinnedDofs);

    float t = 0.f;
    int step = 0;
    while (t < cfg_.totalTime && step < cfg_.maxSteps) {
        DenseVector fExt = F;
        DenseVector fInt(ndof);
        computeInternalForce(K, u, fInt);
        DenseVector fDamp(ndof);
        fDamp.fill(0.f);
        addRayleighDamping(K, Mdiag, u, v, fDamp);
        DenseVector fTot = fExt;
        fTot += fInt;
        fTot += fDamp;
        addArtificialViscosity(mesh, uPrev, u, fTot);
        contactPenalties(mesh, u, fTot);

        std::vector<float> rhs(ndof);
        std::vector<float> invM(ndof);
        memcpy_d2h_sync(rhs.data(), fTot.data(), rhs.size() * sizeof(float));
        memcpy_d2h_sync(invM.data(), Mdiag.data(), invM.size() * sizeof(float));
        for (int i = 0; i < ndof; ++i) {
            float m = invM[static_cast<std::size_t>(i)];
            rhs[static_cast<std::size_t>(i)] = (m > 1e-30f) ? (rhs[static_cast<std::size_t>(i)] / m) : 0.f;
        }

        DenseVector acc(ndof);
        memcpy_h2d_sync(acc.data(), rhs.data(), rhs.size() * sizeof(float));

        DenseVector uNext(ndof);
        std::vector<float> un(ndof);
        std::vector<float> upr(ndof);
        std::vector<float> ac(ndof);
        memcpy_d2h_sync(un.data(), u.data(), un.size() * sizeof(float));
        memcpy_d2h_sync(upr.data(), uPrev.data(), upr.size() * sizeof(float));
        memcpy_d2h_sync(ac.data(), acc.data(), ac.size() * sizeof(float));
        for (int i = 0; i < ndof; ++i) {
            un[static_cast<std::size_t>(i)] =
                2.f * un[static_cast<std::size_t>(i)] - upr[static_cast<std::size_t>(i)] +
                dt * dt * ac[static_cast<std::size_t>(i)];
        }
        memcpy_h2d_sync(uNext.data(), un.data(), un.size() * sizeof(float));

        for (int d : pinnedDofs) {
            if (d >= 0 && d < ndof) {
                float z = 0.f;
                memcpy_h2d_sync(uNext.data() + d, &z, sizeof(float));
            }
        }

        uPrev = u;
        u = uNext;
        std::vector<float> vh(ndof);
        memcpy_d2h_sync(vh.data(), u.data(), vh.size() * sizeof(float));
        std::vector<float> upvh(ndof);
        memcpy_d2h_sync(upvh.data(), uPrev.data(), upvh.size() * sizeof(float));
        for (int i = 0; i < ndof; ++i) {
            vh[static_cast<std::size_t>(i)] =
                (vh[static_cast<std::size_t>(i)] - upvh[static_cast<std::size_t>(i)]) / dt;
        }
        memcpy_h2d_sync(v.data(), vh.data(), vh.size() * sizeof(float));

        t += dt;
        step++;
        if (step % 50 == 0) {
            out.timeStamps.push_back(t);
            DenseVector snap(u.size());
            memcpy_h2d_sync(snap.data(), u.data(), u.size() * sizeof(float));
            out.displacementHistory.push_back(std::move(snap));
            out.energyHistory.push_back(computeEnergy(K, Mdiag, u, v, F));
        }
    }

    out.stepsTaken = step;
    wall.stop();
    out.totalWallTime_ms = wall.elapsed_ms();
    return out;
}

} // namespace webaster::gpu
