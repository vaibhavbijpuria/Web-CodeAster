"""Stress and strain tensor utilities for finite-element post-processing.

Provides Voigt notation conversions, invariant-based scalar measures (von Mises,
Tresca, hydrostatic pressure), principal stress extraction, and elementary
constitutive helpers used by the Web Code_Aster API and export pipelines.

Conventions
-----------
* Voigt order for stress/strain: ``[11, 22, 33, 12, 13, 23]`` (engineering shear
  components ``gamma_ij = 2 * eps_ij`` for strain when noted in docstrings).
* Symmetric tensors are represented as length-6 vectors compatible with Code_Aster
  field ordering where applicable.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.floating[Any]]


def voigt_to_tensor(voigt: FloatArray) -> NDArray[np.float64]:
    """Map 6-vector Voigt form to a symmetric 3x3 tensor."""
    v = np.asarray(voigt, dtype=np.float64)
    if v.shape[-1] != 6:
        raise ValueError("Last dimension of voigt must be 6")
    s11, s22, s33, s12, s13, s23 = np.split(v, 6, axis=-1)
    row0 = np.concatenate([s11, s12, s13], axis=-1)
    row1 = np.concatenate([s12, s22, s23], axis=-1)
    row2 = np.concatenate([s13, s23, s33], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def tensor_to_voigt(tensor: NDArray[np.float64]) -> NDArray[np.float64]:
    """Symmetric 3x3 tensor to Voigt vector (last two dims must be 3x3)."""
    t = np.asarray(tensor, dtype=np.float64)
    if t.shape[-2:] != (3, 3):
        raise ValueError("tensor last dimensions must be (3, 3)")
    s11 = t[..., 0, 0]
    s22 = t[..., 1, 1]
    s33 = t[..., 2, 2]
    s12 = t[..., 0, 1]
    s13 = t[..., 0, 2]
    s23 = t[..., 1, 2]
    return np.stack([s11, s22, s33, s12, s13, s23], axis=-1)


def von_mises_from_voigt(voigt: FloatArray) -> NDArray[np.float64]:
    """von Mises equivalent stress for a symmetric stress Voigt vector."""
    t = voigt_to_tensor(voigt)
    dev = deviatoric_tensor(t)
    j2 = 0.5 * np.sum(dev * dev, axis=(-2, -1))
    return np.sqrt(3.0 * np.maximum(j2, 0.0))


def deviatoric_tensor(tensor: NDArray[np.float64]) -> NDArray[np.float64]:
    """Deviatoric part of symmetric tensor (3x3, last two dims)."""
    tr = np.trace(tensor, axis1=-2, axis2=-1)[..., np.newaxis, np.newaxis]
    hydro = tr / 3.0 * np.eye(3, dtype=np.float64)
    return tensor - hydro


def hydrostatic_pressure(voigt: FloatArray) -> NDArray[np.float64]:
    """Mean normal stress: ``(s11+s22+s33)/3`` (sign convention: tension positive)."""
    v = np.asarray(voigt, dtype=np.float64)
    s11, s22, s33 = v[..., 0], v[..., 1], v[..., 2]
    return (s11 + s22 + s33) / 3.0


def deviatoric_stress(voigt: FloatArray) -> NDArray[np.float64]:
    """Return Voigt deviatoric stress."""
    t = voigt_to_tensor(voigt)
    dev = deviatoric_tensor(t)
    return tensor_to_voigt(dev)


def principal_stresses(voigt: FloatArray) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Eigenvalues (descending) and eigenvector matrices for principal stresses."""
    t = voigt_to_tensor(voigt)
    evals, evecs = np.linalg.eigh(t)
    order = np.argsort(evals, axis=-1)[..., ::-1]
    sigma = np.take_along_axis(evals, order, axis=-1)
    new_evecs = np.take_along_axis(evecs, order[..., np.newaxis, :], axis=-1)
    return sigma, new_evecs


def tresca_stress(voigt: FloatArray) -> NDArray[np.float64]:
    """Tresca equivalent: ``sigma_1 - sigma_3`` with ``sigma_1 >= sigma_2 >= sigma_3``."""
    sigma, _ = principal_stresses(voigt)
    return sigma[..., 0] - sigma[..., 2]


def max_shear_stress(voigt: FloatArray) -> NDArray[np.float64]:
    """Maximum in-plane shear: half of Tresca."""
    return 0.5 * tresca_stress(voigt)


def stress_invariants(voigt: FloatArray) -> dict[str, NDArray[np.float64]]:
    """Return ``I1``, ``I2``, ``I3``, ``J2``, ``J3`` for the stress tensor."""
    t = voigt_to_tensor(voigt)
    dev = deviatoric_tensor(t)
    I1 = np.trace(t, axis1=-2, axis2=-1)
    I2 = (
        0.5
        * (
            np.trace(t, axis1=-2, axis2=-1) ** 2
            - np.trace(t @ t, axis1=-2, axis2=-1)
        )
    )
    I3 = np.linalg.det(t)
    J2 = 0.5 * np.sum(dev * dev, axis=(-2, -1))
    J3 = np.linalg.det(dev)
    return {"I1": I1, "I2": I2, "I3": I3, "J2": J2, "J3": J3}


def stress_triaxiality(voigt: FloatArray, *, eps: float = 1e-30) -> NDArray[np.float64]:
    """Ratio ``p / q`` with ``p = mean stress`` and ``q`` von Mises."""
    t = voigt_to_tensor(voigt)
    p = np.trace(t, axis1=-2, axis2=-1) / 3.0
    q = von_mises_from_voigt(voigt)
    return p / np.maximum(q, eps)


def lode_angle(voigt: FloatArray, *, eps: float = 1e-30) -> NDArray[np.float64]:
    """Lode angle ``theta`` (radians) from deviatoric invariants."""
    inv = stress_invariants(voigt)
    J2 = np.maximum(inv["J2"], eps)
    J3 = inv["J3"]
    return np.arcsin(np.clip(1.5 * np.sqrt(3.0) * J3 / (J2**1.5 + eps), -1.0, 1.0))


def strain_from_displacement(
    displacement: NDArray[np.float64],
    dNdx: NDArray[np.float64],
    elements: NDArray[np.integer[Any]],
) -> NDArray[np.float64]:
    """Compute small-strain tensor at Gauss points from nodal displacements."""
    u = np.asarray(displacement, dtype=np.float64)
    el = np.asarray(elements, dtype=np.int64)
    n_elem, n_loc = el.shape
    n_gauss = dNdx.shape[0]
    out = np.zeros((n_elem, n_gauss, 3, 3), dtype=np.float64)
    for e in range(n_elem):
        idx = el[e]
        ue = u[idx]
        for g in range(n_gauss):
            grad_u = np.einsum("li,lj->ij", dNdx[g], ue)
            eps = 0.5 * (grad_u + grad_u.T)
            out[e, g] = eps
    return out


def stress_from_strain(
    strain_voigt: FloatArray,
    young: float,
    nu: float,
) -> NDArray[np.float64]:
    """Isotropic linear elastic stress from strain Voigt (engineering shear)."""
    lam = young * nu / max((1.0 + nu) * (1.0 - 2.0 * nu), 1e-30)
    mu = young / (2.0 * (1.0 + nu))
    e = np.asarray(strain_voigt, dtype=np.float64)
    exx, eyy, ezz, gxy, gxz, gyz = (
        e[..., 0],
        e[..., 1],
        e[..., 2],
        e[..., 3],
        e[..., 4],
        e[..., 5],
    )
    exy = 0.5 * gxy
    exz = 0.5 * gxz
    eyz = 0.5 * gyz
    tr = exx + eyy + ezz
    sxx = lam * tr + 2.0 * mu * exx
    syy = lam * tr + 2.0 * mu * eyy
    szz = lam * tr + 2.0 * mu * ezz
    sxy = 2.0 * mu * exy
    sxz = 2.0 * mu * exz
    syz = 2.0 * mu * eyz
    return np.stack([sxx, syy, szz, sxy, sxz, syz], axis=-1)


def equivalent_plastic_strain(
    plastic_strain_history: NDArray[np.float64],
    *,
    axis: int = -1,
) -> NDArray[np.float64]:
    """Scalar equivalent plastic strain from an incremental history tensor (Voigt rows)."""
    h = np.asarray(plastic_strain_history, dtype=np.float64)
    if h.ndim < 2:
        raise ValueError("plastic_strain_history must be at least 2D (time, 6)")
    inc = np.diff(h, axis=axis)
    eq = np.sqrt(2.0 / 3.0) * np.linalg.norm(inc, axis=-1)
    return np.sum(eq, axis=-1)


__all__ = [
    "voigt_to_tensor",
    "tensor_to_voigt",
    "von_mises_from_voigt",
    "principal_stresses",
    "hydrostatic_pressure",
    "deviatoric_stress",
    "tresca_stress",
    "max_shear_stress",
    "stress_invariants",
    "strain_from_displacement",
    "stress_from_strain",
    "equivalent_plastic_strain",
    "stress_triaxiality",
    "lode_angle",
]
