"""Axisymmetric spherical-basis EBCM helpers for homogeneous spheroids.

Particle-local homogeneous spheroid preparation in the spherical-wave basis:
meridian quadrature, Laurent-regularized radial products, fixed-m angular
functions, P/Q assembly, parity-sector solves and spherical-mode embedding.
Rotations and cluster coupling are owned by the particle-T layer.

The F+ seed series uses extended decimal precision; the radial tables,
quadrature and dense parity-sector solves use float64 / complex128. This
precision policy is independent of the cluster matvec compute dtype.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import spherical_jn, spherical_yn

from .indexing import index_vswf, n_modes
from .spheroid_factors import regularized_irregular_products

Array = np.ndarray


def _double_factorial(n: int) -> int:
    """Return the double factorial for small integer normalization helpers."""

    n = int(n)
    if n in (-1, 0):
        return 1
    if n < -1:
        raise ValueError("double factorial is undefined for n < -1.")
    out = 1
    for k in range(n, 0, -2):
        out *= k
    return out


def _axisymmetric_sector_scale(m: int) -> float:
    """Return the per-|m| normalization for compact axisymmetric `P/Q` blocks.

    The meridional EBCM reduction integrates out the azimuth analytically and
    produces one compact block per non-negative `|m|`. The compact block
    carries an extra scalar normalization that depends only on `|m|`.

    This factor cancels in `T = -P Q^{-1}`, so the scattering block is
    unaffected, but it matters for internal-response maps such as `-P^{-1}` or
    `Q^{-1}`. Applying it here keeps both the external and internal particle
    responses in the same spherical-mode normalization.
    """

    m = abs(int(m))
    if m == 0:
        return 1.0
    return _double_factorial(2 * m - 3) / _double_factorial(2 * m - 2)


@dataclass(frozen=True)
class SpheroidQuadrature:
    """Reflection-symmetric Gauss rule on the upper spheroidal meridian.

    Weights include both halves of the meridian, so they are applicable only
    to the reflection-compatible integrands selected by the parity sectors.
    """

    mu: Array
    sin_theta: Array
    weights: Array
    radius: Array
    dr_dtheta: Array


@dataclass(frozen=True)
class SpheroidShapeProfile:
    """Axisymmetric shape profile for a homogeneous spheroid.

    The geometry interface is independent of quadrature. The regularized
    EBCM integrals below are specifically for spheroids.
    """

    equatorial_radius: float
    polar_radius: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.equatorial_radius) or self.equatorial_radius <= 0.0:
            raise ValueError("equatorial_radius must be finite and positive.")
        if not np.isfinite(self.polar_radius) or self.polar_radius <= 0.0:
            raise ValueError("polar_radius must be finite and positive.")

    @property
    def aspect_ratio(self) -> float:
        """Return the ratio of major to minor semi-axis."""

        return max(float(self.equatorial_radius), float(self.polar_radius)) / min(
            float(self.equatorial_radius), float(self.polar_radius)
        )

    def radius_and_derivative(self, mu: Array) -> tuple[Array, Array]:
        """Return r(mu) and dr/dmu without recomputing the radius."""
        # Work with dimensionless axes: changing the length unit should not
        # overflow/underflow the intermediate a*c, r**3 or (a*c)**2.
        scale = max(float(self.equatorial_radius), float(self.polar_radius))
        a = float(self.equatorial_radius) / scale
        c = float(self.polar_radius) / scale
        mu_arr = np.asarray(mu, dtype=float)
        sin2 = 1.0 - mu_arr * mu_arr
        denom = np.hypot(c * np.sqrt(sin2), a * mu_arr)
        radius = (a * c) / denom
        derivative = -radius * mu_arr * ((a - c) / denom) * ((a + c) / denom)
        return cast(Array, scale * radius), cast(Array, scale * derivative)


@dataclass(frozen=True)
class RadialProducts:
    """One regular (P) or outgoing (Q) family of spheroidal integrands.

    Base products include the auxiliary degree N+1. Outgoing base products
    use F+/x where negative Laurent powers vanish under spheroidal integration.
    These tables are not pointwise field-evaluation data.
    """

    base: Array
    derivative_n: Array
    derivative_k: Array
    second_n: Array
    second_k: Array
    diagonal11: Array
    diagonal22: Array
    diagonal22_coupling: Array


@dataclass(frozen=True)
class AxisymmetricAngularFunctions:
    """Angular functions for one non-negative azimuthal order `m`.

    The arrays are indexed by the retained degrees `n = n_min..nmax`, where
    `n_min = max(m, 1)`. This is the natural indexing for the axisymmetric
    `m`-block algebra.
    """

    m: int
    n_values: Array
    pi_nm: Array
    tau_nm: Array
    d_nm: Array


def spheroid_geometry_quadrature(
    n_theta: int, equatorial_radius: float, polar_radius: float
) -> SpheroidQuadrature:
    """Prepare the upper half of the full Gauss-Legendre meridian rule."""
    profile = SpheroidShapeProfile(float(equatorial_radius), float(polar_radius))
    n_theta = int(n_theta)
    if n_theta < 1:
        raise ValueError("n_theta must be >= 1.")
    nodes, weights = leggauss(2 * n_theta)
    mu = nodes[n_theta:]
    sin_theta = np.sin(np.arccos(mu))
    radius, dr_dmu = profile.radius_and_derivative(mu)
    return SpheroidQuadrature(mu, sin_theta, 2.0 * weights[n_theta:], radius, -sin_theta * dr_dmu)


def _riccati_psi_and_derivatives(nmax: int, z: Array) -> tuple[Array, Array]:
    """Prepare psi through N+1 and its consumed derivatives through N.

    Share the ordinary spherical_jn evaluation between psi and psi'. Keep
    the direct derivative arithmetic rather than replacing it by a new
    recurrence in the small-argument regime.
    """

    z_arr = np.asarray(z, dtype=np.complex128).reshape(-1)
    psi = np.empty((z_arr.size, nmax + 2), dtype=np.complex128)
    derivatives = np.empty((z_arr.size, nmax), dtype=np.complex128)
    for n in range(nmax + 2):
        jn = spherical_jn(n, z_arr)
        psi[:, n] = z_arr * jn
        if 1 <= n <= nmax:
            derivatives[:, n - 1] = jn + z_arr * spherical_jn(n, z_arr, derivative=True)
    return psi, derivatives


def _riccati_chi_table(max_order: int, z: Array) -> Array:
    """Return `chi_n(z) = z y_n(z)` for `n = 0..max_order`.

    The outgoing combination is `xi = psi + i chi`.
    """

    z_arr = np.asarray(z, dtype=np.complex128).reshape(-1)
    out = np.empty((z_arr.size, max_order + 1), dtype=np.complex128)
    for n in range(max_order + 1):
        out[:, n] = z_arr * spherical_yn(n, z_arr)
    return out


def _radial_products(
    exterior: Array,
    interior: Array,
    s: complex,
    x: Array,
    *,
    outgoing: bool,
    regularized: Array | None = None,
    d_exterior: Array | None = None,
    d_interior: Array | None = None,
) -> RadialProducts:
    """Assemble one family using the same derivative and diagonal identities."""
    nmax = exterior.shape[1] - 2
    highest = nmax + 1
    shape = (highest + 1, highest + 1, x.size)
    base = np.zeros(shape, dtype=np.complex128) if regularized is None else regularized
    for n in range(highest + 1):
        for k in range(n % 2, highest + 1, 2):
            if not outgoing or n <= k + 2:
                base[n, k] = exterior[:, n] * interior[:, k]
    # The derivative identities only consume n,k in 1..N. Preserve the direct
    # regular derivatives and the regularized outgoing derivative recurrence.
    derived_shape = (nmax + 1, nmax + 1, x.size)
    derivative_n = np.zeros(derived_shape, dtype=np.complex128)
    derivative_k = np.zeros_like(derivative_n)
    second_n = np.zeros_like(derivative_n)
    second_k = np.zeros_like(derivative_n)
    for n in range(1, nmax + 1):
        for k in range(2 - (n % 2), nmax + 1, 2):
            second_k[n, k] = (
                (k + (n + 1)) * (k + 1) * base[n - 1, k - 1]
                + (k * (k + 1) - k * (n + 1)) * base[n - 1, k + 1]
                + (k * (k + 1) - (k + 1) * n) * base[n + 1, k - 1]
                + (k * (k + 1) + k * n) * base[n + 1, k + 1]
            ) / ((2 * n + 1) * (2 * k + 1))
            second_n[n, k] = (
                (n * (n + 1) + (k + 1) * (n + 1)) * base[n - 1, k - 1]
                + (n - k) * (n + 1) * base[n - 1, k + 1]
                + ((n + 1) - (k + 1)) * n * base[n + 1, k - 1]
                + (n * (n + 1) + k * n) * base[n + 1, k + 1]
            ) / ((2 * n + 1) * (2 * k + 1))
        for k in range(1 + (n % 2), nmax + 1, 2):
            if outgoing:
                derivative_n[n, k] = ((n + 1) * base[n - 1, k] - n * base[n + 1, k]) / (2 * n + 1)
                derivative_k[n, k] = ((k + 1) * base[n, k - 1] - k * base[n, k + 1]) / (2 * k + 1)
            else:
                assert d_exterior is not None and d_interior is not None
                derivative_n[n, k] = d_exterior[:, n - 1] * interior[:, k]
                derivative_k[n, k] = exterior[:, n] * d_interior[:, k - 1]

    diagonal11 = np.empty((nmax, x.size), dtype=np.complex128)
    diagonal22 = np.empty_like(diagonal11)
    coupling = np.empty_like(diagonal11)
    inv_x = 1.0 / x
    for n in range(1, nmax + 1):
        e, ep = exterior[:, n], exterior[:, n + 1]
        i, ip = interior[:, n], interior[:, n + 1]
        diagonal11[n - 1] = s * e * ip - ep * i
        common_prefactor = ((s - 1.0) * (s + 1.0) / s) * (n + 1) * inv_x
        diagonal22[n - 1] = e * ip - s * ep * i + common_prefactor * e * i
        coupling[n - 1] = (e * i) / (s * (x * x))
    arrays = (
        base,
        derivative_n,
        derivative_k,
        second_n,
        second_k,
        diagonal11,
        diagonal22,
        coupling,
    )
    if not all(np.all(np.isfinite(array)) for array in arrays):
        family = "outgoing" if outgoing else "regular"
        raise ArithmeticError(f"Nonfinite {family} spheroid radial integrands.")
    return RadialProducts(*arrays)


def modified_bessel_products(
    nmax: int,
    relative_refractive_index: complex,
    x: Array,
    *,
    include_outgoing: bool = True,
) -> tuple[RadialProducts, RadialProducts | None]:
    """Prepare regular P integrands and, only if requested, outgoing Q integrands."""
    nmax = int(nmax)
    if nmax < 1:
        raise ValueError("nmax must be >= 1.")
    s = complex(relative_refractive_index)
    if not np.isfinite(s) or s == 0:
        raise ValueError("relative_refractive_index must be finite and non-zero.")
    x_arr = np.asarray(x, dtype=np.complex128).reshape(-1)
    if not x_arr.size or not np.all(np.isfinite(x_arr)):
        raise ValueError("x must contain finite values.")
    if np.any(x_arr == 0.0):
        raise ValueError("x must be nonzero for the radial products.")
    highest = nmax + 1
    psi_x, dpsi_x = _riccati_psi_and_derivatives(nmax, x_arr)
    psi_sx, dpsi_sx = _riccati_psi_and_derivatives(nmax, s * x_arr)
    regular = _radial_products(
        psi_x,
        psi_sx,
        s,
        x_arr,
        outgoing=False,
        d_exterior=dpsi_x,
        d_interior=dpsi_sx,
    )
    if not include_outgoing:
        return regular, None
    del dpsi_x, dpsi_sx
    chi_x = _riccati_chi_table(highest, x_arr)
    xi_x = psi_x + 1j * chi_x
    factors = regularized_irregular_products(chi_x, psi_sx, s, x_arr)
    # Reuse the regular base already prepared for P, only where the
    # Laurent-regularized product is required. Direct xi*psi elsewhere
    # preserves the existing shallow-region arithmetic for absorbing hosts.
    for n in range(4, highest + 1):
        for k in range(n % 2, n - 3, 2):
            factors[n, k] = regular.base[n, k] + 1j * factors[n, k]
    outgoing = _radial_products(xi_x, psi_sx, s, x_arr, outgoing=True, regularized=factors)
    return regular, outgoing


def axisymmetric_angular_functions(
    nmax: int,
    m: int,
    quadrature: SpheroidQuadrature,
) -> AxisymmetricAngularFunctions:
    """Return `pi_nm`, `tau_nm`, and `d_n` for one non-negative `m`.

    Values use an `(n_index, sample_index)` layout for `P/Q` assembly.
    """

    nmax = int(nmax)
    m = int(m)
    if nmax < 1:
        raise ValueError("nmax must be >= 1.")
    if m < 0 or m > nmax:
        raise ValueError("m must satisfy 0 <= m <= nmax.")

    mu = np.asarray(quadrature.mu, dtype=float)
    sin_theta = np.asarray(quadrature.sin_theta, dtype=float)
    n_min = max(m, 1)
    n_values = np.arange(n_min, nmax + 1, dtype=np.int64)
    n_count = int(n_values.size)

    pi_nm = np.zeros((n_count, mu.size), dtype=np.float64)
    tau_nm = np.zeros((n_count, mu.size), dtype=np.float64)
    d_nm = np.zeros((n_count, mu.size), dtype=np.float64)

    if m == 0:
        p_prev = np.ones_like(mu)
        p_curr = mu.copy()
        t_curr = -sin_theta.copy()
        for idx, n in enumerate(n_values):
            if n == 1:
                p_n = p_curr
                t_n = t_curr
            else:
                p_next = ((2 * n - 1) / n) * mu * p_curr - ((n - 1) / n) * p_prev
                t_next = mu * t_curr - n * sin_theta * p_curr
                p_prev, p_curr = p_curr, p_next
                t_curr = t_next
                p_n = p_curr
                t_n = t_curr
            d_nm[idx, :] = p_n
            tau_nm[idx, :] = t_n
        return AxisymmetricAngularFunctions(
            m=m,
            n_values=n_values,
            pi_nm=pi_nm,
            tau_nm=tau_nm,
            d_nm=d_nm,
        )

    am_sin_m_minus_1 = np.sqrt((2 * m - 1) / (2 * m)) * np.power(sin_theta, m - 1)
    piaux = np.zeros((n_count + 1, mu.size), dtype=np.float64)
    piaux[1, :] = m * am_sin_m_minus_1
    for jj in range(2, n_count + 1):
        n_recur = m + jj - 1
        piaux[jj, :] = (
            (2 * n_recur - 1) * mu * piaux[jj - 1, :]
            - np.sqrt((n_recur - 1 - m) * (n_recur - 1 + m)) * piaux[jj - 2, :]
        ) / np.sqrt((n_recur - m) * (n_recur + m))

    for idx, n in enumerate(n_values):
        col = idx + (n_min - m) + 1
        pi_n = piaux[col, :]
        prev = piaux[col - 1, :]
        tau_n = (-np.sqrt((n - m) * (n + m)) / m) * prev + mu * (n / m) * pi_n
        pi_nm[idx, :] = pi_n
        tau_nm[idx, :] = tau_n
        d_nm[idx, :] = (sin_theta / m) * pi_n

    return AxisymmetricAngularFunctions(
        m=m,
        n_values=n_values,
        pi_nm=pi_nm,
        tau_nm=tau_nm,
        d_nm=d_nm,
    )


def assemble_axisymmetric_block(
    relative_refractive_index: complex,
    quadrature: SpheroidQuadrature,
    angular: AxisymmetricAngularFunctions,
    radial: RadialProducts,
    *,
    k_medium: complex,
) -> Array:
    """Assemble one raw P or Q matrix for an axisymmetric m block.

    The returned matrix uses polarization-major fixed-m ordering.
    """

    if not isinstance(quadrature, SpheroidQuadrature):
        raise TypeError("Regularized EBCM requires spheroidal Gauss quadrature.")
    s = complex(relative_refractive_index)
    n_values = np.asarray(angular.n_values, dtype=np.int64)
    n_count = int(n_values.size)
    if n_count == 0:
        raise ValueError("angular.n_values must be non-empty.")
    # Fixed-m angular preparation retains consecutive degrees. Read the
    # matching radial rows as views instead of gathering five copies per k.
    n_start = int(n_values[0])
    n_stop = n_start + n_count
    if n_start != max(1, int(angular.m)) or np.any(np.diff(n_values) != 1):
        raise ValueError("angular.n_values must contain consecutive fixed-m degrees.")
    radial_rows = slice(n_start, n_stop)
    diagonal_rows = slice(n_start - 1, n_stop - 1)

    weights = np.asarray(quadrature.weights, dtype=np.float64)
    # Derivative-coupled terms use d(k r)/dtheta.
    dxdtwt = np.asarray(complex(k_medium) * quadrature.dr_dtheta, dtype=np.complex128) * weights
    An = np.sqrt((2.0 * n_values + 1.0) / (2.0 * n_values * (n_values + 1.0)))
    prefactor1 = ((s - 1.0) * (s + 1.0) / s) * (An[:, None] * An[None, :])
    nnp1 = n_values * (n_values + 1)

    K1 = np.zeros((n_count, n_count), dtype=np.complex128)
    K2 = np.zeros((n_count, n_count), dtype=np.complex128)
    L5 = np.zeros((n_count, n_count), dtype=np.complex128)
    L6 = np.zeros((n_count, n_count), dtype=np.complex128)
    pinm = np.asarray(angular.pi_nm, dtype=np.float64)
    taunm = np.asarray(angular.tau_nm, dtype=np.float64)
    dn = np.asarray(angular.d_nm, dtype=np.float64)
    dntimesnnp1 = dn * nnp1[:, None]

    for k_idx, k in enumerate(n_values):
        dxdttauksint = dxdtwt * taunm[k_idx, :]
        dxdtdksint = dxdtwt * dn[k_idx, :]

        derivative_n = radial.derivative_n[radial_rows, k, :]
        derivative_k = radial.derivative_k[radial_rows, k, :]
        base = radial.base[radial_rows, k, :]
        second_k = radial.second_k[radial_rows, k, :]
        second_n = radial.second_n[radial_rows, k, :]

        K1[:, k_idx] = (pinm * derivative_k) @ dxdtdksint
        K2[:, k_idx] = (pinm * derivative_n) @ dxdtdksint
        L5[:, k_idx] = (dntimesnnp1 * base) @ dxdttauksint - (taunm * base) @ dxdtdksint * (
            k * (k + 1)
        )
        L6[:, k_idx] = (dntimesnnp1 * second_k) @ dxdttauksint - (taunm * second_n) @ dxdtdksint * (
            k * (k + 1)
        )

    denom = nnp1[:, None] - nnp1[None, :]
    prefactor2 = np.zeros_like(prefactor1, dtype=np.complex128)
    off_diag = ~np.eye(n_count, dtype=bool)
    prefactor2[off_diag] = 1j * prefactor1[off_diag] / denom[off_diag]

    B12 = prefactor1 * K1
    B21 = -prefactor1 * K2
    B11 = prefactor2 * L5
    B22 = prefactor2 * L6

    pref_diag1 = (-1j / s) * (2.0 * n_values + 1.0) / (2.0 * n_values * (n_values + 1.0))
    pref_diag2 = (-1j * (s - 1.0) * (s + 1.0) / s / 2.0) * (2.0 * n_values + 1.0)
    pi2ptau2 = pinm * pinm + taunm * taunm

    diagonal11 = pref_diag1 * np.sum(
        pi2ptau2 * radial.diagonal11[diagonal_rows, :] * weights, axis=1
    )
    diagonal22 = pref_diag1 * np.sum(
        pi2ptau2 * radial.diagonal22[diagonal_rows, :] * weights, axis=1
    ) + (
        pref_diag2
        * np.sum(dn * taunm * radial.diagonal22_coupling[diagonal_rows, :] * dxdtwt, axis=1)
    )
    np.fill_diagonal(B11, diagonal11)
    np.fill_diagonal(B22, diagonal22)
    sector_scale = _axisymmetric_sector_scale(int(angular.m))
    for block in (B11, B12, B21, B22):
        block *= sector_scale
    return np.block([[B11, B12], [B21, B22]])


def _parity_sectors(n_values: Array, m: int) -> tuple[Array, ...]:
    """Indices in polarization-major fixed-m ordering, split by reflection parity."""
    even = np.flatnonzero(n_values % 2 == 0)
    odd = np.flatnonzero(n_values % 2 == 1)
    count = n_values.size
    if m == 0:
        # The two polarizations decouple at m=0. Keep the existing smaller solves.
        return even, odd + count, odd, even + count
    return np.concatenate((even, odd + count)), np.concatenate((odd, even + count))


def _solve_response_sector(P: Array, Q: Array | None) -> Array:
    """Return T from T Q = -P, or C from C P = -I when Q is absent."""
    if Q is None:
        return -np.linalg.solve(P, np.eye(P.shape[0], dtype=np.complex128))
    # Right division is an ordinary transpose, not a Hermitian transpose.
    return np.linalg.solve(Q.T, -P.T).T


def _write_m_response(
    out: Array, lmax: int, m: int, n_values: Array, P: Array, Q: Array | None
) -> None:
    """Solve each physical parity sector and embed directly in CELES ordering.

    Negative m changes only the sign of cross-polarization couplings. There
    is no need to reconstruct an intermediate dense fixed-m response, or to
    allocate dummy scattering blocks when only the internal map is requested.
    """
    degrees = np.tile(n_values, 2)
    polarizations = np.repeat((1, 2), n_values.size)
    for sector in _parity_sectors(n_values, m):
        if sector.size == 0:
            continue
        selection = np.ix_(sector, sector)
        response = _solve_response_sector(P[selection], None if Q is None else Q[selection])
        if not np.all(np.isfinite(response)):
            raise ArithmeticError(f"Nonfinite spheroid response for m={m}.")
        for signed_m in (0,) if m == 0 else (m, -m):
            indices = np.array(
                [
                    index_vswf(int(degrees[i]), signed_m, int(polarizations[i]), lmax)
                    for i in sector
                ],
                dtype=np.int64,
            )
            if signed_m < 0:
                signs = np.where(polarizations[sector] == 1, 1, -1)
                out[np.ix_(indices, indices)] = response * signs[:, None] * signs[None, :]
            else:
                out[np.ix_(indices, indices)] = response


def recommend_spheroid_n_theta(
    lmax: int,
    equatorial_radius: float,
    polar_radius: float,
) -> int:
    """Return a conservative internal meridian quadrature order for spheroids.

    The user-facing spheroid API should stay centered on `lmax`. This helper
    therefore chooses a particle-local quadrature size internally from the
    truncation order and aspect ratio, rather than forcing an additional knob
    into the default solver workflow.
    """

    lmax = int(lmax)
    if lmax < 1:
        raise ValueError("lmax must be >= 1.")
    profile = SpheroidShapeProfile(
        equatorial_radius=float(equatorial_radius),
        polar_radius=float(polar_radius),
    )

    aspect_ratio = profile.aspect_ratio
    aspect_penalty = int(np.ceil(18.0 * np.log1p(aspect_ratio - 1.0)))
    base = max(64, 16 * lmax)
    return int(base + aspect_penalty)


def spheroid_tmatrix_block(
    lmax: int,
    k_medium: complex,
    equatorial_radius: float,
    polar_radius: float,
    n_particle: complex,
    n_medium: complex = 1.0 + 0j,
    *,
    n_theta: int | None = None,
) -> Array:
    """Return the aligned-spheroid spherical-basis `T` block.

    Prepare one dense particle-local `T` block by:
    1. assembling axisymmetric EBCM `P/Q` blocks,
    2. solving the fixed-`m` particle-local systems,
    3. embedding the result into spherical-mode ordering.

    `n_theta` is kept as an internal expert override. When omitted, a
    conservative heuristic based on `lmax` and aspect ratio is used.
    """

    return _spheroid_response_block(
        lmax,
        k_medium,
        equatorial_radius,
        polar_radius,
        n_particle,
        n_medium,
        n_theta=n_theta,
        internal=False,
    )


def spheroid_internal_block(
    lmax: int,
    k_medium: complex,
    equatorial_radius: float,
    polar_radius: float,
    n_particle: complex,
    n_medium: complex = 1.0 + 0j,
    *,
    n_theta: int | None = None,
) -> Array:
    """Return the scattered-to-internal response, without solving for T."""
    return _spheroid_response_block(
        lmax,
        k_medium,
        equatorial_radius,
        polar_radius,
        n_particle,
        n_medium,
        n_theta=n_theta,
        internal=True,
    )


def _spheroid_response_block(
    lmax: int,
    k_medium: complex,
    equatorial_radius: float,
    polar_radius: float,
    n_particle: complex,
    n_medium: complex,
    *,
    n_theta: int | None,
    internal: bool,
) -> Array:
    """Prepare P/Q and solve for the requested particle response.

    T = -P Q^-1 is well defined even when P is singular (e.g. no contrast).
    The scattered-to-internal map C = -P^-1 is a distinct, optional solve.
    """
    lmax = int(lmax)
    if lmax < 1:
        raise ValueError("lmax must be >= 1.")
    if not np.isfinite(k_medium) or k_medium == 0:
        raise ValueError("k_medium must be finite and non-zero.")
    if not np.isfinite(n_medium) or n_medium == 0:
        raise ValueError("n_medium must be finite and non-zero.")
    rel_index = complex(n_particle) / complex(n_medium)
    if not np.isfinite(rel_index) or rel_index == 0:
        raise ValueError("relative_refractive_index must be finite and non-zero.")
    if n_theta is None:
        n_theta = recommend_spheroid_n_theta(
            lmax=int(lmax),
            equatorial_radius=float(equatorial_radius),
            polar_radius=float(polar_radius),
        )

    geom = spheroid_geometry_quadrature(
        n_theta=int(n_theta),
        equatorial_radius=float(equatorial_radius),
        polar_radius=float(polar_radius),
    )
    if rel_index == 1:
        # There is no scattering in an exactly matched homogeneous medium.
        # A nonzero internal field cannot be recovered from zero scattering.
        if internal:
            raise np.linalg.LinAlgError(
                "Scattered-to-internal spheroid response is undefined at exact index matching."
            )
        nm = n_modes(lmax)
        return np.zeros((nm, nm), dtype=np.complex128)
    regular, outgoing = modified_bessel_products(
        nmax=int(lmax),
        relative_refractive_index=rel_index,
        x=np.asarray(complex(k_medium) * geom.radius, dtype=np.complex128),
        include_outgoing=not internal,
    )
    out = np.zeros((n_modes(int(lmax)), n_modes(int(lmax))), dtype=np.complex128)
    for m in range(int(lmax) + 1):
        angular = axisymmetric_angular_functions(int(lmax), m, geom)
        P = assemble_axisymmetric_block(rel_index, geom, angular, regular, k_medium=k_medium)
        Q = (
            None
            if outgoing is None
            else assemble_axisymmetric_block(rel_index, geom, angular, outgoing, k_medium=k_medium)
        )
        _write_m_response(out, int(lmax), m, angular.n_values, P, Q)
    return out
