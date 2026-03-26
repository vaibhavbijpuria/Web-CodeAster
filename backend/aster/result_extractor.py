"""Extract and post-process Code_Aster result fields from MED (HDF5) files."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from aster.med_reader import MedReader, MedReaderError

logger = logging.getLogger(__name__)


@dataclass
class FieldMetadata:
    """Numerical summary and descriptive metadata for a result field."""

    name: str
    shape: tuple[int, ...]
    min: float | None
    max: float | None
    mean: float | None
    units: str | None = None
    location: str | None = None


def _stats(arr: np.ndarray) -> tuple[float | None, float | None, float | None]:
    if arr.size == 0:
        return None, None, None
    a = np.asarray(arr, dtype=np.float64)
    return float(np.min(a)), float(np.max(a)), float(np.mean(a))


def _as_tensor6(s: np.ndarray) -> np.ndarray:
    """Ensure stress/strain stored as (..., 6) Voigt [s11,s22,s33,s12,s13,s23]."""
    x = np.asarray(s, dtype=np.float64)
    if x.ndim == 1 and x.size == 6:
        return x.reshape(1, 6)
    if x.shape[-1] == 6:
        return x
    if x.shape[-1] == 4:
        # Sometimes plane strain order
        out = np.zeros(x.shape[:-1] + (6,), dtype=np.float64)
        out[..., 0] = x[..., 0]
        out[..., 1] = x[..., 1]
        out[..., 2] = x[..., 2]
        out[..., 3] = x[..., 3]
        return out
    raise ValueError(f"Cannot map stress tensor of shape {x.shape} to 6 components")


def von_mises_from_voigt(s6: np.ndarray) -> np.ndarray:
    """Von Mises stress from Voigt vector (6 components)."""
    s = _as_tensor6(s6)
    s11, s22, s33 = s[..., 0], s[..., 1], s[..., 2]
    s12, s13, s23 = s[..., 3], s[..., 4], s[..., 5]
    return np.sqrt(
        0.5
        * (
            (s11 - s22) ** 2
            + (s22 - s33) ** 2
            + (s33 - s11) ** 2
            + 6.0 * (s12**2 + s23**2 + s13**2)
        )
    )


def principal_stresses_from_voigt(s6: np.ndarray) -> np.ndarray:
    """Principal stresses (eigenvalues) for symmetric tensor in Voigt form."""
    s = _as_tensor6(s6)
    n = s.shape[0]
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        t = np.array(
            [
                [s[i, 0], s[i, 3], s[i, 4]],
                [s[i, 3], s[i, 1], s[i, 5]],
                [s[i, 4], s[i, 5], s[i, 2]],
            ],
            dtype=np.float64,
        )
        w = np.linalg.eigvalsh(t)
        out[i] = w[::-1]
    return out


def hydrostatic_pressure(s6: np.ndarray) -> np.ndarray:
    s = _as_tensor6(s6)
    return (s[..., 0] + s[..., 1] + s[..., 2]) / 3.0


def deviatoric_stress(s6: np.ndarray) -> np.ndarray:
    s = _as_tensor6(s6)
    p = hydrostatic_pressure(s6)
    d = s.copy()
    for k in range(3):
        d[..., k] -= p
    return d


def equivalent_plastic_strain(eps_p: np.ndarray) -> np.ndarray:
    """Scalar equivalent plastic strain from tensor or scalar."""
    e = np.asarray(eps_p, dtype=np.float64)
    if e.ndim == 1:
        return np.abs(e)
    # Fallback: von Mises equivalent strain
    if e.shape[-1] == 6:
        return von_mises_from_voigt(e) / (np.sqrt(3.0) + 1e-30)
    return np.linalg.norm(e.reshape(e.shape[0], -1), axis=1)


def displacement_magnitude(u: np.ndarray) -> np.ndarray:
    v = np.asarray(u, dtype=np.float64)
    if v.ndim == 1:
        return np.sqrt(np.sum(v**2))
    return np.sqrt(np.sum(v**2, axis=-1))


def strain_energy_density(sigma: np.ndarray, strain: np.ndarray) -> np.ndarray:
    """0.5 * sigma:epsilon for Voigt vectors (6)."""
    s = _as_tensor6(sigma)
    e = _as_tensor6(strain)
    prod = s * e
    return 0.5 * np.sum(prod, axis=-1)


class ResultExtractor:
    """Extract Code_Aster fields (DEPL, SIGM, EPSI, ...) from MED result files."""

    KNOWN_FIELDS: tuple[str, ...] = (
        "DEPL",
        "SIGM_NOEU",
        "SIGM_ELNO",
        "EPSI",
        "TEMP",
        "VARI",
        "REAC_NODA",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._reader = MedReader(self.path)

    def get_available_fields(self) -> list[str]:
        """List dataset/field names present in the MED file."""
        names: set[str] = set()
        try:
            names.update(self._reader.list_fields())
        except Exception as exc:
            logger.debug("MedReader list_fields fallback: %s", exc)
        with h5py.File(self.path, "r") as f:

            def visit(name: str, obj: h5py.Dataset | h5py.Group) -> None:
                if isinstance(obj, h5py.Dataset):
                    leaf = name.split("/")[-1]
                    if re.match(r"^[A-Z0-9_]{2,}$", leaf):
                        names.add(leaf)

            f.visititems(visit)
        return sorted(names)

    def get_timesteps(self) -> list[tuple[int, float | None]]:
        """Return enumerated (index, time) pairs."""
        return self._reader.list_timesteps()

    def get_mode_info(self) -> dict[str, Any]:
        """Best-effort modal metadata (frequency / mode index)."""
        info: dict[str, Any] = {"modes": []}
        with h5py.File(self.path, "r") as f:
            for root in ("/CHA", "/RESULTS"):
                grp = f.get(root)
                if not isinstance(grp, h5py.Group):
                    continue
                for fname, obj in grp.items():
                    if not isinstance(obj, h5py.Group):
                        continue
                    for k in obj.keys():
                        if re.match(r"^M\d+$", k, re.I):
                            info["modes"].append(
                                {"field": fname, "group": k, "path": f"{root}/{fname}/{k}"}
                            )
        return info

    def get_field(
        self,
        name: str,
        *,
        time_index: int = 0,
        mode_index: int | None = None,
    ) -> tuple[np.ndarray, FieldMetadata]:
        """Load raw field array and metadata."""
        try:
            fd = self._reader.read_field(
                name, time_index=time_index, mode_index=mode_index
            )
        except MedReaderError:
            # Try uppercase variants
            alt = name.upper()
            fd = self._reader.read_field(
                alt, time_index=time_index, mode_index=mode_index
            )
        arr = np.asarray(fd.values, dtype=np.float64)
        mn, mx, mean = _stats(arr)
        meta = FieldMetadata(
            name=name,
            shape=tuple(int(x) for x in arr.shape),
            min=mn,
            max=mx,
            mean=mean,
            units=None,
            location=fd.location,
        )
        return arr, meta

    def compute_derived(
        self,
        kind: str,
        *,
        stress: np.ndarray | None = None,
        strain: np.ndarray | None = None,
        displacement: np.ndarray | None = None,
        strain_plastic: np.ndarray | None = None,
    ) -> tuple[np.ndarray, FieldMetadata]:
        """Compute derived quantities from raw tensors.

        Parameters
        ----------
        kind
            One of ``von_mises``, ``principal``, ``hydrostatic``, ``deviatoric``,
            ``peeq``, ``disp_mag``, ``strain_energy``.
        """
        kind_u = kind.lower().strip()
        if kind_u == "von_mises":
            if stress is None:
                raise ValueError("stress required for von_mises")
            vm = von_mises_from_voigt(stress)
            mn, mx, mean = _stats(vm)
            return vm, FieldMetadata(
                "VON_MISES", tuple(vm.shape), mn, mx, mean, location="derived"
            )
        if kind_u == "principal":
            if stress is None:
                raise ValueError("stress required for principal")
            ps = principal_stresses_from_voigt(stress)
            mn, mx, mean = _stats(ps)
            return ps, FieldMetadata(
                "PRINCIPAL", tuple(ps.shape), mn, mx, mean, location="derived"
            )
        if kind_u == "hydrostatic":
            if stress is None:
                raise ValueError("stress required for hydrostatic")
            p = hydrostatic_pressure(stress)
            mn, mx, mean = _stats(p)
            return p, FieldMetadata(
                "HYDROSTATIC", tuple(p.shape), mn, mx, mean, location="derived"
            )
        if kind_u == "deviatoric":
            if stress is None:
                raise ValueError("stress required for deviatoric")
            d = deviatoric_stress(stress)
            mn, mx, mean = _stats(d)
            return d, FieldMetadata(
                "DEVIATORIC", tuple(d.shape), mn, mx, mean, location="derived"
            )
        if kind_u in ("peeq", "eq_plastic_strain"):
            if strain_plastic is None:
                raise ValueError("strain_plastic required")
            pe = equivalent_plastic_strain(strain_plastic)
            mn, mx, mean = _stats(pe)
            return pe, FieldMetadata(
                "PEEQ", tuple(pe.shape), mn, mx, mean, location="derived"
            )
        if kind_u in ("disp_mag", "displacement_magnitude"):
            if displacement is None:
                raise ValueError("displacement required")
            dm = displacement_magnitude(displacement)
            mn, mx, mean = _stats(dm)
            return dm, FieldMetadata(
                "DISP_MAG", tuple(dm.shape), mn, mx, mean, location="derived"
            )
        if kind_u in ("strain_energy", "strain_energy_density"):
            if stress is None or strain is None:
                raise ValueError("stress and strain required for strain energy density")
            u = strain_energy_density(stress, strain)
            mn, mx, mean = _stats(u)
            return u, FieldMetadata(
                "SED", tuple(u.shape), mn, mx, mean, location="derived"
            )
        raise ValueError(f"Unknown derived kind: {kind}")

    def extract_all(
        self,
        *,
        time_index: int = 0,
    ) -> dict[str, Any]:
        """Read all recognizable fields and attach basic metadata."""
        out: dict[str, Any] = {"path": str(self.path), "fields": {}}
        for fname in self.get_available_fields():
            try:
                arr, meta = self.get_field(fname, time_index=time_index)
                out["fields"][fname] = {
                    "shape": meta.shape,
                    "min": meta.min,
                    "max": meta.max,
                    "mean": meta.mean,
                    "location": meta.location,
                }
            except Exception as exc:
                logger.debug("Skip field %s: %s", fname, exc)
        return out


def load_stress_strain_for_cycle(
    path: str | Path,
    *,
    time_indices: list[int],
) -> list[dict[str, np.ndarray]]:
    """Load stress/strain at multiple time indices for fatigue post-processing."""
    ex = ResultExtractor(path)
    series: list[dict[str, np.ndarray]] = []
    for ti in time_indices:
        try:
            s, _ = ex.get_field("SIGM_NOEU", time_index=ti)
        except Exception:
            s = np.array([])
        try:
            e, _ = ex.get_field("EPSI", time_index=ti)
        except Exception:
            e = np.array([])
        series.append({"time_index": ti, "SIGM": s, "EPSI": e})
    return series


def summarize_field(arr: np.ndarray) -> dict[str, float | None]:
    mn, mx, mean = _stats(arr)
    return {"min": mn, "max": mx, "mean": mean}


def export_numpy_bundle(path: str | Path, out_npz: str | Path) -> Path:
    """Export all readable fields to a compressed .npz archive."""
    ex = ResultExtractor(path)
    data: dict[str, Any] = {}
    for fname in ex.get_available_fields():
        try:
            arr, _ = ex.get_field(fname)
            data[fname] = arr
        except Exception:
            continue
    out = Path(out_npz)
    np.savez_compressed(out, **data)
    return out


@dataclass
class FrequencyResult:
    """Frequency-domain summary (placeholder for harmonic analyses)."""

    frequencies_hz: np.ndarray = field(default_factory=lambda: np.array([]))
    amplitudes: np.ndarray = field(default_factory=lambda: np.array([]))


def build_frequency_snapshot(
    path: str | Path,
) -> FrequencyResult:
    """Placeholder for frequency-dependent results (modes as proxy)."""
    ex = ResultExtractor(path)
    modes = ex.get_mode_info().get("modes", [])
    n = len(modes)
    return FrequencyResult(
        frequencies_hz=np.linspace(0.0, max(1e-6, float(n)), max(1, n)),
        amplitudes=np.ones(max(1, n)),
    )


__all__ = [
    "FieldMetadata",
    "FrequencyResult",
    "ResultExtractor",
    "build_frequency_snapshot",
    "deviatoric_stress",
    "displacement_magnitude",
    "equivalent_plastic_strain",
    "export_numpy_bundle",
    "hydrostatic_pressure",
    "load_stress_strain_for_cycle",
    "principal_stresses_from_voigt",
    "strain_energy_density",
    "summarize_field",
    "von_mises_from_voigt",
]
