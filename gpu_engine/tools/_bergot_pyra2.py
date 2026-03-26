"""Compute 13x13 matrix mapping Bergot basis values to nodal Lagrange PYRA13 (order 2)."""
import numpy as np

def legendre_f(nmax, x):
    P = np.zeros(nmax + 1)
    P[0] = 1.0
    if nmax >= 1:
        P[1] = x
    for n in range(1, nmax):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
    return P


def jacobi_f(nmax, a, b, x):
    # Jacobi P_n^(a,b)(x) recurrence
    P = np.zeros(nmax + 1)
    if nmax < 0:
        return P
    apb = a + b
    P[0] = 1.0
    if nmax == 0:
        return P
    P[1] = 0.5 * ((a - b) + (apb + 2) * x)
    for n in range(1, nmax):
        an = 2 * (n + 1) * (n + apb + 1) * (2 * n + apb)
        a1 = (2 * n + apb + 1) * ((2 * n + apb) * (2 * n + apb + 2) * x + (a * a - b * b))
        a2 = 2 * (n + a) * (n + b) * (2 * n + apb + 2)
        P[n + 1] = (a1 * P[n] - a2 * P[n - 1]) / an
    return P


def bergot_f_order2(u, v, w):
    """Bergot basis order 2 on Gmsh unit pyramid (u,v,w)."""
    order = 2
    uhat = 0.0 if w == 1.0 else u / (1.0 - w)
    vhat = 0.0 if w == 1.0 else v / (1.0 - w)
    what = 2.0 * w - 1.0
    uF = legendre_f(order, uhat)
    vF = legendre_f(order, vhat)
    wFcts = []
    for mIJ in range(order + 1):
        kMax = order - mIJ
        wf = jacobi_f(kMax, 2.0 * mIJ + 2.0, 0.0, what)
        wFcts.append(wf)
    val = []
    for i in range(order + 1):
        for j in range(order + 1):
            if i <= order and j <= order and (i + j <= order + 1 or i + j == order + 2 and (i == 1 or j == 1)):
                pass
    # full incomplete=false validIJ
    def valid_ij(i, j):
        return i <= order and j <= order

    index = 0
    out = []
    for i in range(order + 1):
        for j in range(order + 1):
            if not valid_ij(i, j):
                continue
            mIJ = max(i, j)
            fact = (1.0 - w) ** mIJ
            wf = wFcts[mIJ]
            for k in range(order - mIJ + 1):
                out.append(uF[i] * vF[j] * wf[k] * fact)
                index += 1
    return np.array(out)


# Gmsh nodal pyramid order2 points in (u,v,w) — from nodalBasis convention
nodes_uvw = np.array([
    [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
    [0, -1, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0],
    [-1, -1, 0.5], [1, -1, 0.5], [1, 1, 0.5], [-1, 1, 0.5],
    [0, 0, 1],
], dtype=np.float64)

B = []
for p in nodes_uvw:
    B.append(bergot_f_order2(p[0], p[1], p[2]))
B = np.stack(B, axis=1)  # 13 x 13?
print('B shape', B.shape)
print('cond', np.linalg.cond(B))
