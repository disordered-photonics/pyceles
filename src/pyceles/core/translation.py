"""SVWF translation operator blocks (CELES-compatible)."""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from functools import cache, cached_property
from operator import index

import numpy as np
import numpy.typing as npt
from scipy.special import spherical_jn, spherical_yn

from pyceles._arrays import expose_read_only_view

from .indexing import _translation_orders, index_vswf, iter_modes, n_modes
from .radial import _cast_radial_table_with_finite_guard, passive_wavenumber, sph_hankel1
from .spherical import legendre_normalized_trigon_scalar
from .wigner import wigner_3j


def spherical_bessel_jy(lmax: int, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return arrays j_l(z), y_l(z) for l=0..lmax.

    Parameters
    ----------
    lmax:
        Maximum order.
    z:
        Array-like argument (typically real).

    Returns
    -------
    j, y:
        Arrays of shape (lmax+1, *z.shape).
    """
    z = np.asarray(z)
    j = np.zeros((lmax + 1, *z.shape), dtype=np.complex128)
    y = np.zeros_like(j)
    for l in range(0, lmax + 1):
        j[l] = spherical_jn(l, z)
        y[l] = spherical_yn(l, z)
    return j, y


def spherical_bessel_j(lmax: int, z: np.ndarray) -> np.ndarray:
    """Return `j_l(z)` for `l=0..lmax`."""

    z = np.asarray(z)
    j = np.zeros((lmax + 1, *z.shape), dtype=np.complex128)
    for l in range(0, lmax + 1):
        j[l] = spherical_jn(l, z)
    return j


class RadialLUT:
    """Lookup table for radial spherical families through `max_degree`.

    Samples are evaluated in double precision before the storage cast.
    Outgoing Hankel samples are prepared eagerly for particle coupling.
    Regular Bessel samples are built once on first use by a regular translation.
    Validate physical outgoing query bounds once with `validate_interval`
    before repeated CPU/GPU lookups; the finite singular prefix is padding.

    Parameters
    ----------
    interpolation:
        `linear` (default) or `nearest` for host lookup. CuPy translation
        kernels require `linear`; upload rejects other policies explicitly.
    """

    def __init__(
        self,
        max_degree: int,
        k: complex,
        r_max: float,
        dr: float,
        interpolation: str = "linear",
        dtype: npt.DTypeLike = np.complex128,
    ):
        self.max_degree = index(max_degree)
        if self.max_degree < 0:
            raise ValueError("Radial degree must be nonnegative.")
        self.k = passive_wavenumber(k)
        self.dr = float(dr)
        if not np.isfinite(dr) or dr <= 0 or not np.isfinite(r_max) or r_max < 0:
            raise ValueError("Require finite dr > 0 and r_max >= 0")
        self.dtype = np.dtype(dtype)
        interp = str(interpolation).strip().lower()
        if interp not in {"linear", "nearest"}:
            raise ValueError(f"interpolation must be 'linear' or 'nearest', got {interpolation!r}.")
        self.interpolation = interp
        # Uniform radial grid up to r_max plus one guard interval so i0+1 is always valid.
        maxdist = float(r_max) + self.dr
        n_grid = int(np.ceil(maxdist / self.dr)) + 1
        self.r_grid = self.dr * np.arange(n_grid, dtype=float)
        self._inv_dr = 1.0 / self.dr
        self._last_index = self.r_grid.size - 1
        self._prepare_hankel_samples()

    def _prepare_hankel_samples(self) -> None:
        z = (self.k * self.r_grid).astype(np.complex128)
        # Avoid evaluating spherical Hankel at exactly kr=0 (singular y_l term).
        # We mirror the near-field LUT policy: replace the first sample with the
        # first positive-radius sample as finite padding, not a physical query.
        if z.size > 1:
            z = z.copy()
            z[0] = z[1]
        values = sph_hankel1(np.arange(self.max_degree + 1)[:, None], z[None, :])
        self.h, self._first_hankel_indices = _cast_radial_table_with_finite_guard(
            values, self.dtype
        )
        self.minimum_hankel_radius = float(self.r_grid[self._first_hankel_indices.max()])

    def with_storage(self, *, max_degree: int, dtype: npt.DTypeLike) -> RadialLUT:
        """Use the same radial grid with a different degree or storage precision.

        Narrowing reuses existing double-precision samples. Keep each degree's
        original guard: already padded entries cannot become physical samples.
        Widening or increasing degree reevaluates on the original grid, rather
        than promoting rounded samples or extending the requested interval.
        Regular samples remain lazy and belong to the new storage policy.
        """
        max_degree = index(max_degree)
        target = np.dtype(dtype)
        if max_degree < 0 or target not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise ValueError("Require nonnegative radial degree and complex64/complex128 storage.")
        if max_degree == self.max_degree and target == self.dtype:
            return self
        result = copy(self)
        result.max_degree = max_degree
        result.dtype = target
        result.__dict__.pop("j", None)
        if max_degree > self.max_degree or target.itemsize > self.dtype.itemsize:
            result._prepare_hankel_samples()
        else:
            n_orders = max_degree + 1
            result.h, guard = _cast_radial_table_with_finite_guard(self.h[:n_orders], target)
            result._first_hankel_indices = np.maximum(guard, self._first_hankel_indices[:n_orders])
            result.minimum_hankel_radius = float(result.r_grid[result._first_hankel_indices.max()])
        return result

    @cached_property
    def j(self) -> np.ndarray:
        """Regular samples, allocated only when that translation family is used.

        Regular waves can grow in an absorbing host even when outgoing waves
        remain representable. Their storage check belongs to regular use, not
        to preparation of an outgoing-only particle coupling table.
        """
        samples = spherical_bessel_j(self.max_degree, self.k * self.r_grid).astype(
            self.dtype, copy=False
        )
        if not np.all(np.isfinite(samples)):
            raise FloatingPointError(
                "Regular radial samples are not representable in the requested dtype"
            )
        return samples

    def validate_interval(self, r_min: float, r_max: float) -> None:
        """Reject outgoing queries that use singular padding or exceed the table.

        Regular j at the origin is valid independently of this outgoing bound.
        """
        if not (
            np.isfinite(r_min)
            and np.isfinite(r_max)
            and self.minimum_hankel_radius <= r_min <= r_max <= self.r_grid[-1]
        ):
            raise ValueError("Outgoing query interval includes padding or exceeds the radial table")

    def _lookup(self, r: float, samples: np.ndarray) -> np.ndarray:
        """Apply the same uniform-grid lookup policy to either radial family."""
        if r <= 0.0:
            return samples[:, 0]
        t = min(r * self._inv_dr, self._last_index)
        if self.interpolation == "nearest":
            i = int(np.round(t))
            i = max(0, min(i, self._last_index))
            return samples[:, i]
        i0 = int(np.floor(t))
        i0 = max(0, min(i0, self._last_index - 1))
        frac = t - i0
        return (1.0 - frac) * samples[:, i0] + frac * samples[:, i0 + 1]

    def _degree_slice(self, max_degree: int | None) -> slice:
        degree = self.max_degree if max_degree is None else index(max_degree)
        if not 0 <= degree <= self.max_degree:
            raise ValueError("Radial lookup degree is outside the prepared degree range.")
        return slice(0, degree + 1)

    def hankel_all_p(self, r: float, *, max_degree: int | None = None) -> np.ndarray:
        """Return interpolated `h_p^(1)(k r)` through the requested degree."""
        samples = self.h[self._degree_slice(max_degree)]
        return self._lookup(float(r), samples)

    def bessel_j_all_p(self, r: float, *, max_degree: int | None = None) -> np.ndarray:
        """Return interpolated `j_p(k r)` through the requested degree."""
        degrees = self._degree_slice(max_degree)
        samples = self.j[degrees]
        return self._lookup(float(r), samples)


@cache
def _mode_indices_within_larger_lmax(small_lmax: int, large_lmax: int) -> tuple[int, ...]:
    """Return CELES-order mode indices for `small_lmax` embedded in `large_lmax`."""

    small = int(small_lmax)
    large = int(large_lmax)
    if small > large:
        raise ValueError(f"small_lmax={small} cannot exceed large_lmax={large}.")
    return tuple(index_vswf(l, m, tau, large) for tau, l, m, _ in iter_modes(small))


def _translation_pair_coefficients(
    tau1: int, l1: int, m1: int, tau2: int, l2: int, m2: int
) -> Iterator[tuple[int, complex]]:
    """Canonical source/destination angular coefficients at admissible degrees."""
    phase = abs(m1 - m2) - abs(m1) - abs(m2) + l2 - l1
    sign = -1.0 if (m1 - m2) % 2 else 1.0
    pref = np.sqrt((2 * l1 + 1) * (2 * l2 + 1) / (2 * l1 * (l1 + 1) * l2 * (l2 + 1)))
    for p in _translation_orders(tau1, l1, m1, tau2, l2, m2):
        if tau1 == tau2:
            factor = (l1 * (l1 + 1) + l2 * (l2 + 1) - p * (p + 1)) * np.sqrt(2 * p + 1)
            zero_m = wigner_3j(l1, l2, p, 0, 0, 0)
        else:
            factor = np.sqrt(
                (l1 + l2 + 1 + p) * (l1 + l2 + 1 - p) * (p + l1 - l2) * (p - l1 + l2) * (2 * p + 1)
            )
            zero_m = wigner_3j(l1, l2, p - 1, 0, 0, 0)
        w = wigner_3j(l1, l2, p, m1, -m2, -m1 + m2) * zero_m
        value = (1j) ** (phase + p) * sign * pref * factor * w
        yield p, complex(value)


@cache
def _translation_ab5_table_cached(lmax_out: int, lmax_in: int, dtype_str: str) -> np.ndarray:
    """CELES-order dense angular table, indexed (destination, source, degree)."""
    shape = (n_modes(lmax_out), n_modes(lmax_in), lmax_out + lmax_in + 1)
    ab5 = np.zeros(shape, dtype=np.dtype(dtype_str))
    for tau1, l1, m1, source in iter_modes(lmax_in):
        for tau2, l2, m2, destination in iter_modes(lmax_out):
            for p, value in _translation_pair_coefficients(tau1, l1, m1, tau2, l2, m2):
                ab5[destination, source, p] = value
    return expose_read_only_view(ab5)


@cache
def _rectangular_translation_entries(lmax_out: int, lmax_in: int) -> tuple[np.ndarray, ...]:
    """Only nonzero angular entries; fixed receiving order costs O(L_in**2)."""
    rows: list[int] = []
    columns: list[int] = []
    degrees: list[int] = []
    orders: list[int] = []
    values: list[complex] = []
    for tau1, l1, m1, source in iter_modes(lmax_in):
        for tau2, l2, m2, destination in iter_modes(lmax_out):
            for p, value in _translation_pair_coefficients(tau1, l1, m1, tau2, l2, m2):
                if value == 0:
                    continue
                rows.append(destination)
                columns.append(source)
                degrees.append(p)
                orders.append(m1 - m2)
                values.append(value)
    return tuple(
        expose_read_only_view(np.asarray(entries, dtype=dtype))
        for entries, dtype in (
            (rows, np.int64),
            (columns, np.int64),
            (degrees, np.int64),
            (orders, np.int64),
            (values, np.complex128),
        )
    )


def translate_coefficients(
    coefficients: np.ndarray,
    *,
    lmax_in: int,
    lmax_out: int,
    k: complex,
    displacement: np.ndarray,
    family: str,
    dtype: npt.DTypeLike = np.complex128,
) -> np.ndarray:
    """Receive one expansion without building a square translation matrix.

    Native radial and angular samples and the contraction use double precision
    before the requested storage cast. This is especially useful for local
    field/gradient reception, whose output order is fixed at one or two.
    """
    if min(lmax_in, lmax_out) < 1:
        raise ValueError("Translation orders must be positive")
    values = np.asarray(coefficients, dtype=np.complex128)
    if values.shape != (n_modes(lmax_in),):
        raise ValueError("coefficients must contain the specified input order")
    regular = family in {"interior", "regular_to_regular"}
    if not regular and family != "outgoing_to_regular":
        raise ValueError("Unknown translation family")
    result = np.zeros(n_modes(lmax_out), dtype=np.complex128)
    wave_number = passive_wavenumber(k)
    vector = np.asarray(displacement, dtype=float).reshape(3)
    radius = float(np.linalg.norm(vector))
    if radius == 0:
        if not regular:
            raise ValueError("Outgoing reception is singular at the expansion origin")
        for tau, degree, m, _ in iter_modes(min(lmax_out, lmax_in)):
            result[index_vswf(degree, m, tau, lmax_out)] = values[
                index_vswf(degree, m, tau, lmax_in)
            ]
        return np.asarray(result, dtype=dtype)
    maximum = lmax_in + lmax_out
    radial = _translation_radial_values(
        maximum,
        wave_number,
        radius,
        out_dtype=np.dtype(np.complex128),
        regular=regular,
        radial_lut=None,
    )
    cosine = vector[2] / radius
    sine = np.hypot(vector[0], vector[1]) / radius
    plm = legendre_normalized_trigon_scalar(cosine, sine, maximum)
    rows, columns, degrees, orders, angular = _rectangular_translation_entries(lmax_out, lmax_in)
    weights = angular * radial[degrees] * plm[degrees, np.abs(orders)]
    weights *= np.exp(1j * np.arctan2(vector[1], vector[0]) * orders)
    np.add.at(result, rows, weights * values[columns])
    return np.asarray(result, dtype=dtype)


def translation_ab5_table(
    lmax: int, dtype=np.complex128, *, lmax_in: int | None = None
) -> np.ndarray:
    """Cached dense angular table for complete CELES output and input bases.

    ``lmax`` is the receiving order. Omitting ``lmax_in`` requests the
    equal-order table. Results are read-only and cached by both orders and
    dtype; the cache is intentionally unbounded.
    """
    out = int(lmax)
    inc = out if lmax_in is None else int(lmax_in)
    return _translation_ab5_table_cached(out, inc, np.dtype(dtype).str)


def clear_caches() -> None:
    """Clear process-global translation precompute caches.

    This is intended for long interactive sessions and exploratory parameter
    sweeps where many distinct `(lmax, dtype)` combinations may be visited in a
    single Python process. `pyceles` does not clear these caches automatically
    because repeated solves often benefit from keeping translation tables warm.
    """

    _translation_ab5_table_cached.cache_clear()
    _translation_mode_pair_tables.cache_clear()
    _rectangular_translation_entries.cache_clear()


@cache
def _translation_mode_pair_tables(lmax_out: int, lmax_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Index Legendre orders and azimuthal phases for rectangular mode pairs."""
    m_out = np.fromiter((m for _, _, m, _ in iter_modes(lmax_out)), dtype=np.int32)
    m_in = np.fromiter((m for _, _, m, _ in iter_modes(lmax_in)), dtype=np.int32)
    dm = m_in[None, :] - m_out[:, None]
    return np.abs(dm), dm + lmax_out + lmax_in


def _translation_radial_values(
    max_degree: int,
    k: complex,
    r: float,
    *,
    out_dtype: np.dtype,
    regular: bool,
    radial_lut: RadialLUT | None,
) -> np.ndarray:
    """Return the radial sequence for one SVWF translation family."""

    if radial_lut is not None:
        lookup = radial_lut.bessel_j_all_p if regular else radial_lut.hankel_all_p
        return np.asarray(lookup(r, max_degree=max_degree), dtype=out_dtype)
    degrees = np.arange(max_degree + 1)
    argument = k * r
    samples = (
        spherical_jn(degrees, argument.real if argument.imag == 0 else argument)
        if regular
        else sph_hankel1(degrees, argument)
    )
    return np.asarray(samples, dtype=out_dtype)


def _translation_block_family(
    lmax_out: int,
    lmax_in: int,
    k: complex,
    rvec: np.ndarray,
    *,
    ab5: np.ndarray,
    radial_lut: RadialLUT | None,
    regular: bool,
) -> np.ndarray:
    """Shared SVWF translation-block assembly for one radial family."""

    out_dtype = ab5.dtype
    rvec = np.asarray(rvec, dtype=float).reshape(3)
    # Wigner selection gives |m_src - m_dst| <= p <= l_src + l_dst.
    # Cross-polarization terms end one degree earlier by parity.
    max_degree = lmax_out + lmax_in
    expected_shape = (n_modes(lmax_out), n_modes(lmax_in), max_degree + 1)
    if ab5.shape != expected_shape:
        raise ValueError(f"Translation angular table must have shape {expected_shape}.")
    if radial_lut is not None:
        if radial_lut.max_degree < max_degree:
            raise ValueError(
                "Translation requires a radial table covering the sum of the orders; "
                "prepare it once with RadialLUT.with_storage."
            )
        if radial_lut.k != complex(k):
            raise ValueError("Radial table wavenumber must match the translation wavenumber.")

    r = float(np.linalg.norm(rvec))
    if r == 0.0:
        block = np.zeros(ab5.shape[:2], dtype=out_dtype)
        if regular:
            common = min(lmax_out, lmax_in)
            rows = _mode_indices_within_larger_lmax(common, lmax_out)
            columns = _mode_indices_within_larger_lmax(common, lmax_in)
            block[rows, columns] = 1
        return block

    ct = rvec[2] / r
    st = np.hypot(rvec[0], rvec[1]) / r
    phi = np.arctan2(rvec[1], rvec[0])
    radial = _translation_radial_values(
        max_degree,
        k,
        r,
        out_dtype=out_dtype,
        regular=regular,
        radial_lut=radial_lut,
    )

    plm = legendre_normalized_trigon_scalar(ct, st, max_degree)
    absdm, dm_lookup = _translation_mode_pair_tables(lmax_out, lmax_in)
    g_mp = (plm * radial[:, None]).T.astype(out_dtype, copy=False)
    gp = g_mp[absdm]
    acc = np.sum(ab5 * gp, axis=2)
    m_phase = np.arange(-max_degree, max_degree + 1, dtype=np.int32)
    phase_lut = np.exp(1j * phi * m_phase).astype(out_dtype, copy=False)
    phase = phase_lut[dm_lookup]
    return np.asarray(acc * phase, dtype=out_dtype)


def translation_block(
    lmax: int,
    k: complex,
    rvec: np.ndarray,
    *,
    ab5: np.ndarray,
    radial_lut: RadialLUT | None = None,
) -> np.ndarray:
    """Return the outgoing-to-regular SVWF coupling block `W_ij`.

    This is the canonical free-space pair block used in the direct many-body
    operator, mapping outgoing coefficients at source center `j` to regular
    coefficients at destination center `i`.
    """
    return _translation_block_family(
        lmax,
        lmax,
        k,
        rvec,
        ab5=ab5,
        radial_lut=radial_lut,
        regular=False,
    )


def translation_block_regular(
    lmax: int,
    k: complex,
    rvec: np.ndarray,
    *,
    ab5: np.ndarray,
) -> np.ndarray:
    """Return a regular-to-regular SVWF recentering block.

    This interior shift is used when one box expansion is re-expanded about a
    different center without switching from regular to outgoing families.
    """

    return _translation_block_family(
        lmax,
        lmax,
        k,
        rvec,
        ab5=ab5,
        radial_lut=None,
        regular=True,
    )


def translation_block_rect(
    lmax_out: int,
    lmax_in: int,
    k: complex,
    rvec: np.ndarray,
    *,
    ab5: np.ndarray | None = None,
    radial_lut: RadialLUT | None = None,
    family: str = "outgoing_to_regular",
    dtype: npt.DTypeLike = np.complex128,
) -> np.ndarray:
    """Translate source coefficients into an independently sized receiving basis.

    Source and receiving degrees may differ without padding the source
    coefficients. The requested family selects outgoing-to-regular or
    regular-to-regular radial functions in the same CELES mode convention.
    A supplied radial table must cover the sum of the orders. Prepare it
    once before repeated translations. An explicit angular table controls the
    output dtype and must match the rectangular mode and degree dimensions.
    Prepare it with ``translation_ab5_table(lmax_out, lmax_in=lmax_in)``.
    """

    out_order = int(lmax_out)
    in_order = int(lmax_in)
    family = str(family).strip().lower()
    regular = family in {"interior", "regular_to_regular"}
    if not regular and family != "outgoing_to_regular":
        raise ValueError(f"Unsupported translation family {family!r}.")
    if ab5 is None:
        ab5 = translation_ab5_table(out_order, dtype=dtype, lmax_in=in_order)
    return _translation_block_family(
        out_order,
        in_order,
        k,
        rvec,
        ab5=ab5,
        radial_lut=radial_lut,
        regular=regular,
    )
