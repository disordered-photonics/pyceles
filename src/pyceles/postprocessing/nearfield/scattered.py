from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

from pyceles._optional import import_cupy
from pyceles.core.geometry_bounds import conservative_cross_set_max_distance
from pyceles.core.indexing import n_modes
from pyceles.core.operators.radial_policy import NativeRadialInterval
from pyceles.core.radial import (
    _cast_radial_table_with_finite_guard,
    iter_hankel1_with_derivative,
    passive_wavenumber,
)
from pyceles.core.spherical import spherical_functions_trigon
from pyceles.core.svwf import build_mode_tensors, contract_modes, mode_indices_by_l, spherical_frame


@dataclass(frozen=True)
class NearFieldRadialLUT:
    """Uniform-radius outgoing values and derivatives, sampled in double precision.

    Validate physical outgoing query bounds with `validate_interval` before
    repeated lookups. The finite singular prefix is padding, not a field value.
    """

    lmax: int
    k: complex
    dr: float
    dtype: np.dtype
    ri: np.ndarray
    h: list[np.ndarray]
    dxxz: list[np.ndarray]
    minimum_hankel_radius: float
    _first_index: int
    _r_max: float
    _ri_gpu: Any
    _h_gpu: tuple[Any, ...]
    _dxxz_gpu: tuple[Any, ...]

    def __init__(
        self,
        *,
        lmax: int,
        k: complex,
        r_max: float,
        dr: float = 1.0,
        dtype: npt.DTypeLike = np.complex128,
    ):
        object.__setattr__(self, "lmax", int(lmax))
        object.__setattr__(self, "k", passive_wavenumber(k))
        if not np.isfinite(dr) or dr <= 0 or not np.isfinite(r_max) or r_max < 0:
            raise ValueError("Require finite dr > 0 and r_max >= 0")
        object.__setattr__(self, "dr", float(dr))
        object.__setattr__(self, "dtype", np.dtype(dtype))
        ri = float(dr) * np.arange(int(np.ceil(r_max / dr)) + 2, dtype=np.float64)
        x = self.k * ri
        if x.size > 1:
            x = x.copy()
            x[0] = x[1]
        h = [np.zeros_like(x, dtype=self.dtype) for _ in range(self.lmax + 1)]
        dxxz = [np.zeros_like(x, dtype=self.dtype) for _ in range(self.lmax + 1)]
        first_index = 1
        for l, (value, derivative) in enumerate(iter_hankel1_with_derivative(self.lmax, x), 1):
            h[l], h_first = _cast_radial_table_with_finite_guard(value, self.dtype)
            dxxz[l], d_first = _cast_radial_table_with_finite_guard(derivative, self.dtype)
            first_index = max(first_index, int(h_first), int(d_first))
        object.__setattr__(self, "minimum_hankel_radius", float(ri[first_index]))
        object.__setattr__(self, "_first_index", first_index)
        object.__setattr__(self, "_r_max", float(r_max))
        object.__setattr__(self, "ri", ri)
        object.__setattr__(self, "h", h)
        object.__setattr__(self, "dxxz", dxxz)
        object.__setattr__(self, "_ri_gpu", None)
        object.__setattr__(self, "_h_gpu", tuple([None] * (self.lmax + 1)))
        object.__setattr__(self, "_dxxz_gpu", tuple([None] * (self.lmax + 1)))

    def with_storage(self, dtype: npt.DTypeLike) -> NearFieldRadialLUT:
        """Prepare values and derivatives on the same grid in the requested precision."""
        if self.dtype == np.dtype(dtype):
            return self
        return NearFieldRadialLUT(
            lmax=self.lmax, k=self.k, r_max=self._r_max, dr=self.dr, dtype=dtype
        )

    def validate_interval(self, r_min: float, r_max: float) -> None:
        """Reject outgoing queries that use singular padding or exceed the table."""
        if not (
            np.isfinite(r_min)
            and np.isfinite(r_max)
            and self.minimum_hankel_radius <= r_min <= r_max <= self.ri[-1]
        ):
            raise ValueError("Outgoing query interval includes padding or exceeds the radial table")

    def interp(self, l: int, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Linearly interpolate precomputed radial kernels at requested radii."""
        r = np.asarray(r, np.float64)
        idx = np.clip((r / self.dr).astype(np.int64), 0, len(self.ri) - 2)
        t = (r - self.ri[idx]) / self.dr
        z0 = self.h[l][idx]
        z1 = self.h[l][idx + 1]
        d0 = self.dxxz[l][idx]
        d1 = self.dxxz[l][idx + 1]
        z = (1 - t) * z0 + t * z1
        d = (1 - t) * d0 + t * d1
        return z, d

    def interp_cupy(self, l: int, r) -> tuple[Any, Any]:
        """Linearly interpolate precomputed radial kernels on device.

        The LUT tables are built once on CPU because they are setup-only data.
        When a CuPy near-field path is active we upload them lazily and keep the
        device copies resident on the LUT object so repeated batches do not
        bounce radial tables through host memory.
        """
        cupy, _ = import_cupy()
        if self._ri_gpu is None:
            object.__setattr__(self, "_ri_gpu", cupy.asarray(self.ri, dtype=cupy.float64))
        h_gpu = list(self._h_gpu)
        dxxz_gpu = list(self._dxxz_gpu)
        if h_gpu[l] is None:
            h_gpu[l] = cupy.asarray(self.h[l])
            dxxz_gpu[l] = cupy.asarray(self.dxxz[l])
            object.__setattr__(self, "_h_gpu", tuple(h_gpu))
            object.__setattr__(self, "_dxxz_gpu", tuple(dxxz_gpu))

        r_arr = cupy.asarray(r, dtype=cupy.float64)
        idx = cupy.clip((r_arr / self.dr).astype(cupy.int64), 0, len(self.ri) - 2)
        t = (r_arr - self._ri_gpu[idx]) / self.dr
        z0 = h_gpu[l][idx]
        z1 = h_gpu[l][idx + 1]
        d0 = dxxz_gpu[l][idx]
        d1 = dxxz_gpu[l][idx + 1]
        z = (1 - t) * z0 + t * z1
        d = (1 - t) * d0 + t * d1
        return z, d


def _active_expansions(
    positions: np.ndarray, coeffs: np.ndarray, lmax: int, dtype: npt.DTypeLike
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize and retain nonzero outgoing expansions before sizing tables."""
    pos = np.asarray(positions, np.float64)
    c = np.asarray(coeffs, dtype=dtype).reshape(len(pos), n_modes(lmax))
    active = np.any(c != 0, axis=1)
    # A zero expansion has no singularity, field contribution or LUT query.
    return (pos, c) if np.all(active) else (pos[active], c[active])


def _field_radial_lut(
    positions: np.ndarray,
    points: np.ndarray,
    *,
    k: complex,
    lmax: int,
    resolution: float,
    dtype: npt.DTypeLike,
    lut: NearFieldRadialLUT | None,
    native_lookup: bool = False,
) -> NearFieldRadialLUT:
    """Prepare or validate the table against active physical field queries."""
    if not np.isfinite(resolution) or resolution < 0:
        raise ValueError("particle_distance_resolution must be finite and >= 0")
    upper = conservative_cross_set_max_distance(positions, points)
    if lut is None:
        lut = NearFieldRadialLUT(
            lmax=lmax,
            k=k,
            r_max=upper,
            dr=1e-2 / abs(k) if resolution == 0 else resolution,
            dtype=dtype,
        )
    elif lut.k != k or lut.lmax != lmax:
        raise ValueError("Field LUT must match k and lmax")
    else:
        lut = lut.with_storage(dtype)
    distances, _ = cKDTree(positions).query(points, k=1)
    domain = None
    if native_lookup:
        domain = NativeRadialInterval.from_grid(
            lut.ri, inverse_spacing=1 / lut.dr, first_index=lut._first_index, dtype=lut.dtype
        )
    upper_limit = lut.ri[-1] if domain is None else domain.upper
    if upper > upper_limit:
        # A supplied table can cover every actual distance even when the AABB
        # bound is larger. Resolve that case without an all-pairs allocation.
        centers, targets = (
            (positions, points) if len(positions) <= len(points) else (points, positions)
        )
        upper = max(float(np.linalg.norm(targets - center, axis=1).max()) for center in centers)
    lower = float(distances.min())
    lut.validate_interval(lower, upper)
    if domain is not None:
        domain.validate(lower, upper, context="Scattered field")
    return lut


def compute_scattered_field(
    field_points: np.ndarray,
    positions: np.ndarray,
    coeffs: np.ndarray,
    *,
    k: complex,
    lmax: int,
    n_medium: complex = 1.0 + 0j,
    particle_distance_resolution: float = 0.0,
    lut: NearFieldRadialLUT | None = None,
    active_mask: np.ndarray | None = None,
    batch_size: int = 8192,
    show_progress: bool = True,
    backend: str = "numpy",
    compute_dtype: npt.DTypeLike = np.complex128,
    accum_dtype: npt.DTypeLike = np.complex128,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the exterior scattered field from outgoing SVWF coefficients.

    Return E and Z0*H for a passive, possibly complex host wavenumber. Callers
    own exterior-domain masks; active radii must lie in the LUT's physical
    interval. Zero expansions neither constrain that interval nor have a
    singularity at their centre.

    Both returned field arrays are owned by the caller, not borrowed scratch.
    CuPy work uses the fused point-owned RawKernel; the CPU path remains the
    reference implementation. Direct CuPy calls do not fabricate progress
    subdivisions for that single fused launch; the high-level finite near-field
    workflow reports it as the `scattered` stage instead.
    """
    backend_name = str(backend).lower()
    if backend_name == "cupy":
        e, h = _compute_scattered_field_cupy(
            field_points=field_points,
            positions=positions,
            coeffs=coeffs,
            k=k,
            lmax=lmax,
            n_medium=n_medium,
            particle_distance_resolution=particle_distance_resolution,
            lut=lut,
            active_mask=active_mask,
            batch_size=batch_size,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
        )
        if h is None:
            raise RuntimeError("Magnetic-field evaluation unexpectedly returned no data.")
        return e, h
    pts = np.asarray(field_points, np.float64)
    lmax = int(lmax)
    k = passive_wavenumber(k)
    n_medium_c = complex(n_medium)
    compute_dtype = np.dtype(compute_dtype)
    accum_dtype = np.dtype(accum_dtype)

    pos, c = _active_expansions(positions, coeffs, lmax, compute_dtype)
    n_spheres = len(pos)
    e = np.zeros((pts.shape[0], 3), dtype=accum_dtype)
    h = np.zeros_like(e)
    if n_spheres == 0 or len(pts) == 0:
        return e, h

    idx_eval: np.ndarray | None = None
    if active_mask is None:
        pts_eval = pts
        e_eval = e
        h_eval = h
    else:
        mask = np.asarray(active_mask, dtype=bool).reshape(-1)
        if mask.shape[0] != pts.shape[0]:
            raise ValueError(f"`active_mask` must have length {pts.shape[0]}. Got {mask.shape[0]}.")
        idx_eval = np.flatnonzero(mask)
        if idx_eval.size == 0:
            return e, h
        pts_eval = pts[idx_eval]
        e_eval = np.zeros((pts_eval.shape[0], 3), dtype=accum_dtype)
        h_eval = np.zeros_like(e_eval)

    lut = _field_radial_lut(
        pos,
        pts_eval,
        k=k,
        lmax=lmax,
        resolution=float(particle_distance_resolution),
        dtype=compute_dtype,
        lut=lut,
    )

    mode_by_l = mode_indices_by_l(lmax)
    sphere_iter = tqdm(
        range(n_spheres),
        desc="Scattered field (spheres)",
        total=n_spheres,
        disable=not show_progress,
    )
    for j_sphere in sphere_iter:
        for s in range(0, pts_eval.shape[0], batch_size):
            e_idx = min(pts_eval.shape[0], s + batch_size)
            p = pts_eval[s:e_idx]
            rvec = p - pos[j_sphere]

            r = np.linalg.norm(rvec, axis=1)
            ct, st, phi, e_r, e_theta, e_phi = spherical_frame(
                rvec, r, xp=np, dtype=np.dtype(np.float64)
            )
            kr = k * r
            pi_all, tau_all, p_all = spherical_functions_trigon(
                ct, st, lmax, xp=np, return_plm=True
            )

            for l in range(1, lmax + 1):
                m_vals, abs_m, n1_idx, n2_idx = mode_by_l[l - 1]
                z, dxxz = lut.interp(l, r)
                m_all, n_all = build_mode_tensors(
                    l=l,
                    m_vals=m_vals,
                    abs_m=abs_m,
                    phi=phi,
                    e_r=e_r,
                    e_theta=e_theta,
                    e_phi=e_phi,
                    pi_all=pi_all,
                    tau_all=tau_all,
                    p_all=p_all,
                    z_l=z,
                    z_over_kr=z / kr,
                    dxxz_over_kr=dxxz / kr,
                    compute_dtype=compute_dtype,
                )
                a_vec = c[j_sphere, n1_idx]
                b_vec = c[j_sphere, n2_idx]
                e_eval[s:e_idx] += contract_modes(a_vec, m_all)
                e_eval[s:e_idx] += contract_modes(b_vec, n_all)
                h_eval[s:e_idx] += (-1j * n_medium_c) * contract_modes(a_vec, n_all)
                h_eval[s:e_idx] += (-1j * n_medium_c) * contract_modes(b_vec, m_all)

    if idx_eval is not None:
        e[idx_eval] = e_eval
        h[idx_eval] = h_eval
        return e, h
    return e_eval, h_eval


def _compute_scattered_field_cupy(
    *,
    field_points: np.ndarray,
    positions: np.ndarray,
    coeffs: np.ndarray,
    k: complex,
    lmax: int,
    n_medium: complex,
    particle_distance_resolution: float,
    lut: NearFieldRadialLUT | None,
    active_mask: np.ndarray | None,
    batch_size: int,
    compute_dtype: npt.DTypeLike,
    accum_dtype: npt.DTypeLike,
    compute_magnetic: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run the fused evaluator and restore the caller's active-point layout."""
    pts = np.asarray(field_points, np.float64)
    k = passive_wavenumber(k)
    compute_dtype_np = np.dtype(compute_dtype)
    accum_dtype_np = np.dtype(accum_dtype)
    pos, coeffs = _active_expansions(positions, coeffs, int(lmax), compute_dtype_np)
    if pts.shape[0] == 0 or pos.shape[0] == 0:
        empty = np.zeros((pts.shape[0], 3), dtype=accum_dtype_np)
        return empty, empty.copy() if compute_magnetic else None

    idx_eval: np.ndarray | None = None
    pts_eval = pts
    if active_mask is not None:
        mask = np.asarray(active_mask, dtype=bool).reshape(-1)
        if mask.shape[0] != pts.shape[0]:
            raise ValueError(f"`active_mask` must have length {pts.shape[0]}. Got {mask.shape[0]}.")
        # An all-active mask is the ordinary full-grid case, not a request
        # for a copied point set and a second pair of full-sized field arrays.
        if not np.all(mask):
            idx_eval = np.flatnonzero(mask)
            if idx_eval.size == 0:
                empty = np.zeros((pts.shape[0], 3), dtype=accum_dtype_np)
                return empty, empty.copy() if compute_magnetic else None
            pts_eval = pts[idx_eval]

    lut = _field_radial_lut(
        pos,
        pts_eval,
        k=k,
        lmax=int(lmax),
        resolution=float(particle_distance_resolution),
        dtype=compute_dtype_np,
        lut=lut,
        native_lookup=True,
    )

    from .scattered_cupy import compute_scattered_field_cupy_fused

    # The fused evaluator is one GPU launch over all particles and points.
    # Do not split it or manufacture a one-step progress bar: high-level
    # near-field workflows report this as one physical stage, while direct
    # low-level calls simply execute the fused launch.
    e_eval, h_eval = compute_scattered_field_cupy_fused(
        field_points=pts_eval,
        positions=pos,
        coeffs=coeffs,
        k=k,
        lmax=int(lmax),
        n_medium=complex(n_medium),
        lut=lut,
        compute_dtype=compute_dtype_np,
        accum_dtype=accum_dtype_np,
        compute_magnetic=bool(compute_magnetic),
    )
    if idx_eval is None:
        return e_eval, h_eval
    # Allocate scatter destinations only after evaluation. The unmasked
    # path above returns the evaluator's owned arrays without a placeholder.
    e = np.zeros((pts.shape[0], 3), dtype=accum_dtype_np)
    e[idx_eval] = e_eval
    if not compute_magnetic:
        return e, None
    h = np.zeros_like(e)
    if h_eval is None:
        raise RuntimeError("Fused near-field kernel did not return magnetic fields.")
    h[idx_eval] = h_eval
    return e, h


def compute_scattered_electric_field(
    field_points: np.ndarray,
    positions: np.ndarray,
    coeffs: np.ndarray,
    *,
    k: complex,
    lmax: int,
    n_medium: complex = 1.0 + 0j,
    particle_distance_resolution: float = 0.0,
    lut: NearFieldRadialLUT | None = None,
    active_mask: np.ndarray | None = None,
    batch_size: int = 8192,
    show_progress: bool = True,
    backend: str = "numpy",
    compute_dtype: npt.DTypeLike = np.complex128,
    accum_dtype: npt.DTypeLike = np.complex128,
) -> np.ndarray:
    """Evaluate only the exterior scattered electric field.

    The CuPy path omits magnetic-field arithmetic and storage inside the fused
    kernel. The NumPy path evaluates the canonical full reference and discards
    its magnetic result. As with the full fused CuPy evaluator, high-level
    progress is reported by the enclosing near-field stage bar.
    """
    if str(backend).lower() == "cupy":
        e, _ = _compute_scattered_field_cupy(
            field_points=field_points,
            positions=positions,
            coeffs=coeffs,
            k=k,
            lmax=lmax,
            n_medium=n_medium,
            particle_distance_resolution=particle_distance_resolution,
            lut=lut,
            active_mask=active_mask,
            batch_size=batch_size,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
            compute_magnetic=False,
        )
        return e
    e, _ = compute_scattered_field(
        field_points,
        positions,
        coeffs,
        k=k,
        lmax=lmax,
        n_medium=n_medium,
        particle_distance_resolution=particle_distance_resolution,
        lut=lut,
        active_mask=active_mask,
        batch_size=batch_size,
        show_progress=show_progress,
        backend=backend,
        compute_dtype=compute_dtype,
        accum_dtype=accum_dtype,
    )
    return e


__all__ = [
    "NearFieldRadialLUT",
    "compute_scattered_electric_field",
    "compute_scattered_field",
]
