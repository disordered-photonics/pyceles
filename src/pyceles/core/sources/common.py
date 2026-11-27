from __future__ import annotations

import numpy as np
from scipy.special import eval_genlaguerre

from ..geometry_bounds import coincident_point_mask
from ..indexing import index_vswf, n_modes
from ..radial import passive_wavenumber
from ..svwf import iter_mode_tensors


def _real_beam_wavenumber(k: complex) -> float:
    """Require a positive lossless beam wavenumber or refractive index."""
    value = passive_wavenumber(k)
    if value.imag != 0:
        raise ValueError("This real-angle beam requires a nonabsorbing host.")
    return value.real


def _as_complex_triplet(
    name: str, values: tuple[complex, complex, complex] | np.ndarray
) -> np.ndarray:
    """Normalize one 3-component complex vector and validate finiteness."""
    arr = np.asarray(values, dtype=np.complex128).reshape(-1)
    if arr.size != 3:
        raise ValueError(
            f"`{name}` must have exactly 3 entries. Got shape {np.asarray(values).shape}."
        )
    if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
        raise ValueError(f"`{name}` must contain only finite values.")
    return arr


def _as_float_triplet(name: str, values: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Normalize one 3-component float vector and validate finiteness."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size != 3:
        raise ValueError(
            f"`{name}` must have exactly 3 entries. Got shape {np.asarray(values).shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"`{name}` must contain only finite values.")
    return arr


def _complex_triplet_tuple(
    name: str, values: tuple[complex, complex, complex] | np.ndarray
) -> tuple[complex, complex, complex]:
    """Return one validated complex triplet as immutable scalar values."""
    arr = _as_complex_triplet(name, values)
    return (complex(arr[0]), complex(arr[1]), complex(arr[2]))


def _float_triplet_tuple(
    name: str, values: tuple[float, float, float] | np.ndarray
) -> tuple[float, float, float]:
    """Return one validated float triplet as immutable scalar values."""
    arr = _as_float_triplet(name, values)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _normalize_dipole_collection_inputs(
    positions: np.ndarray,
    dipole_moments: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize dipole collection arrays."""
    pos = np.asarray(positions, dtype=float)
    mom = np.asarray(dipole_moments, dtype=np.complex128)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"`positions` must have shape (Nd, 3). Got {pos.shape}.")
    if mom.ndim != 2 or mom.shape[1] != 3:
        raise ValueError(f"`dipole_moments` must have shape (Nd, 3). Got {mom.shape}.")
    if pos.shape[0] != mom.shape[0]:
        raise ValueError(
            "`positions` and `dipole_moments` must have the same first dimension. "
            f"Got {pos.shape[0]} and {mom.shape[0]}."
        )
    if not np.all(np.isfinite(pos)):
        raise ValueError("`positions` must contain only finite values.")
    if not np.all(np.isfinite(mom.real)) or not np.all(np.isfinite(mom.imag)):
        raise ValueError("`dipole_moments` must contain only finite values.")
    return pos, mom


def _dipole_outgoing_coeffs(
    *,
    k0: float,
    k_medium: complex,
    dipole_moments: np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    """Degree-one outgoing SVWF coefficients for electric point dipoles."""
    out = np.zeros((len(dipole_moments), n_modes(1)), dtype=dtype)
    mx, my, mz = dipole_moments.T
    c_xy = 1.0 / (2.0 * np.sqrt(3.0))
    c_z = 1.0 / np.sqrt(6.0)
    pref = (1j * k_medium * (float(k0) ** 2)) / np.pi

    out[:, index_vswf(1, -1, 2, 1)] = pref * c_xy * (mx + 1j * my)
    out[:, index_vswf(1, 0, 2, 1)] = pref * c_z * mz
    out[:, index_vswf(1, 1, 2, 1)] = pref * c_xy * (mx - 1j * my)
    return out


def _dipole_expansion_coefficients(
    *,
    receiver_positions: np.ndarray,
    source_positions: np.ndarray,
    moments: np.ndarray,
    lmax: int,
    k_medium: complex,
    k0: float,
    inward: bool = True,
    dtype: np.dtype,
) -> np.ndarray:
    """Native Green addition theorem for electric dipoles, O(pairs * L**2).

    Evaluate sensitive radial factors and source sums in double precision
    before the requested coefficient storage cast. Angular duality reverses
    m without conjugating radial factors; the SVWF angular norm is pi.
    """
    pos_rcv = np.asarray(receiver_positions, dtype=float)
    pos_src = np.asarray(source_positions, dtype=float)
    moments = np.asarray(moments, dtype=np.complex128)
    # Zero emitters have no singularity or projection work.
    active = np.any(moments != 0, axis=1)
    pos_src, moments = pos_src[active], moments[active]
    ns = int(pos_rcv.shape[0])
    nm = n_modes(int(lmax))
    out = np.zeros((ns, nm), dtype=np.complex128)
    if ns == 0 or pos_src.shape[0] == 0:
        return out.astype(dtype)

    if inward and np.any(coincident_point_mask(pos_rcv, pos_src)):
        raise ValueError(
            "Outgoing source center and receiver center coincide for at least one pair. "
            "Outgoing-to-regular translation is singular at zero separation."
        )

    for position, moment in zip(pos_src, moments, strict=True):
        for start in range(0, ns, 2048):
            rows = slice(start, min(start + 2048, ns))
            for m_columns, n_columns, m, n in iter_mode_tensors(
                position - pos_rcv[rows],
                centre=np.zeros(3),
                k=k_medium,
                lmax=lmax,
                outgoing=inward,
            ):
                out[rows, m_columns] += (1j * k_medium * k0**2 / np.pi) * (m[:, ::-1] @ moment)
                out[rows, n_columns] += (1j * k_medium * k0**2 / np.pi) * (n[:, ::-1] @ moment)
    with np.errstate(over="raise", invalid="raise"):
        return out.astype(dtype)


def _validated_int(name: str, value: int | float, *, minimum: int | None = None) -> int:
    """Validate one finite integer-valued numeric parameter (optionally bounded)."""
    try:
        value_f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`{name}` must be an integer. Got {value!r}.") from exc
    if not np.isfinite(value_f) or not value_f.is_integer():
        raise ValueError(f"`{name}` must be an integer. Got {value!r}.")
    value_i = round(value_f)
    if minimum is not None and value_i < int(minimum):
        raise ValueError(f"`{name}` must be >= {int(minimum)}. Got {value_i}.")
    return value_i


def _laguerre_profile_factor(
    *,
    radial_argument: np.ndarray,
    radial_order_p: int,
    azimuthal_order_l: int,
) -> np.ndarray:
    """Return Maxwellian Laguerre-Gaussian scalar profile P_pl(x)."""
    x = np.asarray(radial_argument, dtype=float)
    p = int(radial_order_p)
    l = int(azimuthal_order_l)
    l_abs = abs(l)
    poly = np.asarray(eval_genlaguerre(p, l_abs, 2.0 * (x**2)), dtype=float)
    return np.asarray(((-1.0) ** p) * ((np.sqrt(2.0) * x) ** l_abs) * poly * np.exp(-(x**2)))
