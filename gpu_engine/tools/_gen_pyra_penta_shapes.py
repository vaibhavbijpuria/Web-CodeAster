"""Offline helper: print CUDA-friendly monomial coefficients for PYRA13 / PENTA15 (optional)."""
import numpy as np

# Reference pyramid nodes (xi, eta, zeta) with base zeta=0, apex zeta=1, base xi,eta in [-1,1]
# Ordering: 4 base corners CCW, 4 base mids, 4 side mids, apex (matches serendipity Q1 base + Q2 edges)
corners = [(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)]
base_e = [(0,-1,0),(1,0,0),(0,1,0),(-1,0,0)]
side_e = [(-1,-1,0.5),(1,-1,0.5),(1,1,0.5),(-1,1,0.5)]
apex = (0,0,1)
nodes = corners + base_e + side_e + [apex]

# Monomial basis for total degree <=2 in (xi,eta,zeta) with rational pyramid: include terms
# through degree 2 plus zeta^2 terms — 13 monomials for quadratic pyramid in practice uses
# {1, xi, eta, zeta, xi^2, xi eta, eta^2, xi zeta, eta zeta, zeta^2, xi^2 zeta, eta^2 zeta, xi eta zeta}
# (13 terms) — may be ill-conditioned; we verify rank.

def eval_mono(xi, eta, z):
    return np.array([
        1, xi, eta, z, xi*xi, xi*eta, eta*eta, xi*z, eta*z, z*z,
        xi*xi*z, eta*eta*z, xi*eta*z
    ], dtype=np.float64)

M = np.stack([eval_mono(*n) for n in nodes], axis=1)  # 13x13
print('cond', np.linalg.cond(M))
C = np.linalg.inv(M)
np.set_printoptions(precision=16, suppress=True)
print('inv(M) first row', C[0])
