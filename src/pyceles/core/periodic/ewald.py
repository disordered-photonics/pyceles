"""Ewald structural constants for rectangular two-dimensional lattices."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import numpy.typing as npt

from pyceles.core.indexing import particle_states
from pyceles.core.lattice import RectangularLattice2D
from pyceles.core.spherical import (
    legendre_normalized_trigon,
    legendre_normalized_trigon_scalar,
)

from .scalar import (
    _iter_scaled_real_integral_degrees,
    chebyshev_shell_indices,
    log_factorial,
    log_spherical_factorial_root,
    reciprocal_gamma_with_zero_mask,
    same_plane_z_mask,
    same_plane_z_tolerance,
    scaled_real_integral_sequence,
    scaled_real_integral_sequences,
    structural_sum_m_normalization,
)
from .shells import (
    PeriodicEwaldConvergenceError,
    accumulate_lattice_shell_series,
    make_lattice_shell_control,
)
from .special import (
    shifted_delta_sequence,
    shifted_delta_sequence_batched,
    upper_gamma_sequence,
    upper_incomplete_gamma_int_or_halfint,
)
from .structural import (
    StructuralProjection,
    block_from_structural_sums,
    blocks_from_structural_sums,
)

Array = np.ndarray


def _log_abs(values: Array) -> Array:
    magnitude = np.abs(values)
    out = np.full(magnitude.shape, -np.inf, dtype=float)
    np.log(magnitude, out=out, where=magnitude > 0.0)
    return out


def _unit_phase(values: npt.ArrayLike) -> Array:
    return np.asarray(np.exp(1j * np.angle(np.asarray(values))), dtype=np.complex128)


def _log_abs_power(value: complex | Array, exponent: int) -> Array:
    power = int(exponent)
    if power == 0:
        return np.zeros_like(np.asarray(value), dtype=float)
    return power * _log_abs(np.asarray(value))


def _log_dimensionless_area(lattice: RectangularLattice2D, k: complex) -> float:
    """Log of A |k|^2, without subtracting large unit-dependent logs."""
    k_abs = abs(k)
    return math.log(lattice.ax * k_abs) + math.log(lattice.ay * k_abs)


@dataclass(frozen=True)
class _ReciprocalShellData:
    kgt: Array
    rho: Array
    phi: Array
    gamma: Array
    xarg: Array
    rayleigh_zero: Array


@dataclass(frozen=True)
class _RealShellData:
    shifts: Array
    shifts_xy: Array
    phase_xy: Array
    radii_xy: Array
    phi_xy: Array


@dataclass
class EwaldShellWorkspace:
    """Cache reusable shell geometry for periodic Ewald structural sums."""

    lattice: RectangularLattice2D
    k: complex
    k_parallel: Array
    eta: float
    _reciprocal_shell_cache: dict[int, _ReciprocalShellData] = field(default_factory=dict)
    _real_shell_cache: dict[int, _RealShellData] = field(default_factory=dict)
    _upper_gamma_cache: dict[int, tuple[int, Array]] = field(default_factory=dict)
    _propagating_min_shell_cache: dict[float, int] = field(default_factory=dict)
    _same_plane_cache: dict[tuple[int, int], tuple[tuple[int, int, Array], ...]] = field(
        default_factory=dict
    )

    def reciprocal_shell(self, shell: int) -> _ReciprocalShellData:
        cached = self._reciprocal_shell_cache.get(int(shell))
        if cached is not None:
            return cached
        reciprocal = np.asarray(
            [
                p * self.lattice.b1 + q * self.lattice.b2
                for p, q in chebyshev_shell_indices(int(shell))
            ],
            dtype=float,
        )
        kgt = np.asarray(self.k_parallel, dtype=float).reshape(2)[None, :] + reciprocal
        rho = np.linalg.norm(kgt, axis=1)
        phi = np.arctan2(kgt[:, 1], kgt[:, 0])
        gamma, rayleigh_zero = reciprocal_gamma_with_zero_mask(complex(self.k), rho)
        xarg = -(gamma * gamma) / (4.0 * float(self.eta) * float(self.eta))
        data = _ReciprocalShellData(
            kgt=np.asarray(kgt, dtype=float),
            rho=np.asarray(rho, dtype=float),
            phi=np.asarray(phi, dtype=float),
            gamma=np.asarray(gamma, dtype=np.complex128),
            xarg=np.asarray(xarg, dtype=np.complex128),
            rayleigh_zero=np.asarray(rayleigh_zero, dtype=bool),
        )
        self._reciprocal_shell_cache[int(shell)] = data
        return data

    def real_shell(self, shell: int) -> _RealShellData:
        cached = self._real_shell_cache.get(int(shell))
        if cached is not None:
            return cached
        lattice_indices = chebyshev_shell_indices(int(shell))
        shifts = np.asarray(
            [p * self.lattice.a1 + q * self.lattice.a2 for p, q in lattice_indices],
            dtype=float,
        )
        shifts_xy = np.asarray(shifts[:, :2], dtype=float)
        phase_xy = np.exp(1j * (shifts_xy @ np.asarray(self.k_parallel, dtype=float).reshape(2)))
        radii_xy = np.linalg.norm(shifts_xy, axis=1)
        phi_xy = np.arctan2(shifts_xy[:, 1], shifts_xy[:, 0])
        data = _RealShellData(
            shifts=np.asarray(shifts, dtype=float),
            shifts_xy=np.asarray(shifts_xy, dtype=float),
            phase_xy=np.asarray(phase_xy, dtype=np.complex128),
            radii_xy=np.asarray(radii_xy, dtype=float),
            phi_xy=np.asarray(phi_xy, dtype=float),
        )
        self._real_shell_cache[int(shell)] = data
        return data

    def upper_gamma(self, shell: int, max_index: int) -> Array:
        shell_i = int(shell)
        max_i = int(max_index)
        cached = self._upper_gamma_cache.get(shell_i)
        if cached is not None and cached[0] >= max_i:
            return cached[1][:, : max_i + 1]
        data = self.reciprocal_shell(shell_i)
        out = np.asarray(upper_gamma_sequence(max_i, data.xarg), dtype=np.complex128)
        self._upper_gamma_cache[shell_i] = (max_i, out)
        return out

    def same_plane_coefficients(self, shell: int, order: int) -> tuple[tuple[int, int, Array], ...]:
        """Pair-independent reciprocal vectors, with the original contraction order."""
        key = (shell, order)
        cached = self._same_plane_cache.get(key)
        if cached is not None:
            return cached
        data = self.reciprocal_shell(shell)
        wave_number = complex(self.k)
        k_abs = abs(wave_number)
        gamma, rho, phi = data.gamma / k_abs, data.rho / k_abs, data.phi
        area_log = _log_dimensionless_area(self.lattice, wave_number)
        gamma_fun = self.upper_gamma(shell, order // 2)
        exp_m_phi = {m: np.exp(1j * m * phi) for m in range(-order, order + 1)}
        entries: list[tuple[int, int, Array]] = []
        for degree in range(order + 1):
            for m in range(-degree, degree + 1):
                if (degree - abs(m)) % 2:
                    continue
                base_log = (
                    log_spherical_factorial_root(degree, m) - area_log - degree * math.log(2.0)
                )
                base_phase = complex(_unit_phase(wave_number) ** (-(degree + 1)))
                n_vals = np.arange((degree - abs(m)) // 2 + 1, dtype=np.int64)
                inner = np.zeros_like(gamma, dtype=np.complex128)
                for n in n_vals:
                    log_weight = base_log - (
                        log_factorial(n)
                        + log_factorial((degree + m) // 2 - n)
                        + log_factorial((degree - m) // 2 - n)
                    )
                    q = 2 * int(n) - 1
                    p = degree - 2 * int(n)
                    log_abs = log_weight + _log_abs(gamma_fun[:, int(n)])
                    log_abs += q * _log_abs(gamma) + _log_abs_power(rho, p)
                    inner += (
                        base_phase
                        * np.exp(log_abs)
                        * _unit_phase(gamma_fun[:, int(n)])
                        * _unit_phase(gamma) ** q
                    )
                entries.append((degree, m, exp_m_phi[m] * inner))
        result = tuple(entries)
        self._same_plane_cache[key] = result
        return result

    def minimum_reciprocal_shell_for_propagating_orders(self, *, rayleigh_margin: float) -> int:
        margin = float(rayleigh_margin)
        cached = self._propagating_min_shell_cache.get(margin)
        if cached is not None:
            return int(cached)
        # Retain the real-host light-cone shell floor as loss tends to zero.
        k_lim = abs(complex(self.k).real) * (1.0 + margin)
        kp = np.asarray(self.k_parallel, dtype=float).reshape(2)
        b1 = np.asarray(self.lattice.b1, dtype=float).reshape(2)
        b2 = np.asarray(self.lattice.b2, dtype=float).reshape(2)
        min_b = min(float(np.linalg.norm(b1)), float(np.linalg.norm(b2)))
        if min_b <= 0.0:
            raise ValueError("Reciprocal basis vectors must be nonzero.")
        g_bound = float(np.linalg.norm(kp)) + k_lim
        pq_max = int(np.ceil(g_bound / min_b)) + 1
        # The extra roundoff allowance must scale like a wavenumber.
        # An absolute tolerance changes the shell floor under a unit change.
        k_bound = k_lim * (1.0 + 8.0 * np.finfo(float).eps)
        min_shell = 0
        for p in range(-pq_max, pq_max + 1):
            for q in range(-pq_max, pq_max + 1):
                g = float(p) * b1 + float(q) * b2
                if float(np.linalg.norm(kp + g)) <= k_bound:
                    min_shell = max(min_shell, abs(int(p)), abs(int(q)))
        self._propagating_min_shell_cache[margin] = int(min_shell)
        return int(min_shell)


def _ensure_workspace(
    *,
    workspace: EwaldShellWorkspace | None,
    k: complex,
    k_parallel: Array,
    lattice: RectangularLattice2D,
    eta: float,
) -> EwaldShellWorkspace:
    if workspace is None:
        return EwaldShellWorkspace(
            lattice=lattice,
            k=k,
            k_parallel=np.asarray(k_parallel, dtype=float).reshape(2),
            eta=float(eta),
        )
    return workspace


def default_ewald_eta(lattice: RectangularLattice2D) -> float:
    """Return the canonical dimensional Ewald split for a 2D unit cell.

    The value ``sqrt(pi / area)`` balances direct- and reciprocal-lattice
    shell scales for a rectangular 2D lattice.
    """
    return float(np.sqrt(np.pi / lattice.area))


def _canonicalize_lateral_displacements(
    displacements_xy: Array,
    lattice: RectangularLattice2D,
) -> tuple[Array, Array]:
    """Return nearest-image lateral offsets and removed lattice shifts.

    The second return value is the Cartesian lattice translation removed from
    each input row, so ``raw = wrapped + lattice_shift``.  Periodic Ewald
    truncation must act on ``wrapped``; callers restore the Bloch covariance
    from ``lattice_shift`` after accumulation.
    """
    values = np.asarray(displacements_xy, dtype=float)
    if values.shape[-1] != 2:
        raise ValueError(
            "Lateral periodic displacements must have a final dimension of length 2. "
            f"Got shape {values.shape}."
        )
    periods = np.asarray([float(lattice.ax), float(lattice.ay)], dtype=float)
    lattice_indices = np.rint(values / periods)
    lattice_shift = lattice_indices * periods
    return (
        np.asarray(values - lattice_shift, dtype=float),
        np.asarray(lattice_shift, dtype=float),
    )


def _same_plane_reciprocal_sum(
    degree: int,
    order: int,
    *,
    k: complex,
    k_parallel: Array,
    lattice: RectangularLattice2D,
    eta: float,
    shells: int | None,
    c_xy: Array,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    workspace: EwaldShellWorkspace | None = None,
) -> complex:
    l = int(degree)
    m = int(order)
    if (l - abs(m)) % 2:
        return 0.0 + 0.0j
    wave_number = complex(k)
    base_log = (
        log_spherical_factorial_root(l, m)
        - _log_dimensionless_area(lattice, wave_number)
        - l * math.log(2.0)
    )
    base_phase = complex(_unit_phase(wave_number) ** (-(l + 1)))

    ws = _ensure_workspace(
        workspace=workspace,
        k=wave_number,
        k_parallel=k_parallel,
        lattice=lattice,
        eta=float(eta),
    )
    cxy = np.asarray(c_xy, dtype=float).reshape(2)
    min_recip_shell = ws.minimum_reciprocal_shell_for_propagating_orders(rayleigh_margin=1.0e-12)
    control = make_lattice_shell_control(
        shells=shells,
        max_shells=int(max_shells),
        shell_tolerance=float(shell_tolerance),
        name="reciprocal_shells",
        min_converged_shell=min_recip_shell,
    )

    def shell_increment(shell: int) -> complex:
        shell_data = ws.reciprocal_shell(shell)
        kgt = shell_data.kgt
        rho = shell_data.rho / abs(wave_number)
        phi = shell_data.phi
        gamma = shell_data.gamma / abs(wave_number)
        n_values = np.arange((l - abs(m)) // 2 + 1, dtype=np.int64)
        gamma_fun = ws.upper_gamma(shell, int(n_values[-1]))
        inner = np.zeros_like(gamma, dtype=np.complex128)
        for n in n_values:
            log_weight = base_log - (
                log_factorial(n) + log_factorial((l + m) // 2 - n) + log_factorial((l - m) // 2 - n)
            )
            q = 2 * int(n) - 1
            p = l - 2 * int(n)
            log_abs = log_weight + _log_abs(gamma_fun[:, int(n)])
            log_abs += q * _log_abs(gamma) + _log_abs_power(rho, p)
            inner += (
                base_phase
                * np.exp(log_abs)
                * _unit_phase(gamma_fun[:, int(n)])
                * _unit_phase(gamma) ** q
            )
        return complex((1j) ** m * np.sum(np.exp(-1j * (kgt @ cxy)) * np.exp(1j * m * phi) * inner))

    acc = accumulate_lattice_shell_series(
        control=control,
        name="reciprocal_shells",
        zero=0.0 + 0.0j,
        evaluate_shell=shell_increment,
    )
    return complex(acc)


def _same_plane_real_sum(
    degree: int,
    order: int,
    *,
    k: complex,
    k_parallel: Array,
    lattice: RectangularLattice2D,
    eta: float,
    shells: int | None,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    workspace: EwaldShellWorkspace | None = None,
) -> complex:
    l = int(degree)
    m = int(order)
    if (l - abs(m)) % 2:
        return 0.0 + 0.0j
    ws = _ensure_workspace(
        workspace=workspace,
        k=k,
        k_parallel=k_parallel,
        lattice=lattice,
        eta=float(eta),
    )

    log_prefactor = (
        log_spherical_factorial_root(l, m)
        - (l + 1) * math.log(2.0)
        - math.log(math.pi)
        - log_factorial((l - m) // 2)
        - log_factorial((l + m) // 2)
    )
    prefactor = -1j * ((-1.0) ** ((l + m) // 2)) * math.exp(log_prefactor)

    control = make_lattice_shell_control(
        shells=shells,
        max_shells=int(max_shells),
        shell_tolerance=float(shell_tolerance),
        name="real_shells",
        start_shell=1,
    )

    def shell_increment(shell: int) -> complex:
        shell_data = ws.real_shell(shell)
        radii = shell_data.radii_xy
        if radii.size == 0:
            return 0.0 + 0.0j
        phi = shell_data.phi_xy
        scaled_integral = scaled_real_integral_sequence(
            l,
            float(eta),
            complex(k),
            radii,
        )
        return complex(
            np.sum(
                shell_data.phase_xy
                * np.exp(1j * m * (phi + math.pi))
                * scaled_integral
                / (complex(k) * radii)
            )
        )

    acc = accumulate_lattice_shell_series(
        control=control,
        name="real_shells",
        zero=0.0 + 0.0j,
        evaluate_shell=shell_increment,
    )
    return complex(prefactor * acc)


def _self_correction(k: complex, eta: float) -> complex:
    """Return the same-particle Ewald central-point correction."""
    eta_f = float(eta)
    wave_number = complex(k)
    x = -(wave_number * wave_number) / (4.0 * eta_f * eta_f)
    return complex(upper_incomplete_gamma_int_or_halfint(-0.5, x) / (4.0 * math.pi))


def ewald_self_correction(k: complex, eta: float) -> complex:
    """Return the public-internal same-particle Ewald central-point correction."""
    return _self_correction(complex(k), float(eta))


def _shifted_reciprocal_sum(
    degree: int,
    order: int,
    *,
    rvec: Array,
    k: complex,
    k_parallel: Array,
    lattice: RectangularLattice2D,
    eta: float,
    shells: int | None,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    workspace: EwaldShellWorkspace | None = None,
) -> complex:
    l = int(degree)
    m = int(order)
    c = -np.asarray(rvec, dtype=float).reshape(3)
    if c[2] == 0.0:
        return _same_plane_reciprocal_sum(
            l,
            m,
            k=k,
            k_parallel=k_parallel,
            lattice=lattice,
            eta=float(eta),
            shells=shells,
            c_xy=c[:2],
            shell_tolerance=float(shell_tolerance),
            max_shells=int(max_shells),
            workspace=workspace,
        )

    ws = _ensure_workspace(
        workspace=workspace,
        k=k,
        k_parallel=k_parallel,
        lattice=lattice,
        eta=float(eta),
    )
    wave_number = complex(k)
    base_log = (
        log_spherical_factorial_root(l, m)
        - l * math.log(2.0)
        - _log_dimensionless_area(lattice, wave_number)
    )
    base_phase = complex(_unit_phase(wave_number) ** -2)
    min_recip_shell = ws.minimum_reciprocal_shell_for_propagating_orders(rayleigh_margin=1.0e-12)
    control = make_lattice_shell_control(
        shells=shells,
        max_shells=int(max_shells),
        shell_tolerance=float(shell_tolerance),
        name="reciprocal_shells",
        min_converged_shell=min_recip_shell,
    )

    def shell_increment(shell: int) -> complex:
        shell_data = ws.reciprocal_shell(shell)
        kgt = shell_data.kgt
        rho = shell_data.rho
        phi = shell_data.phi
        gamma = shell_data.gamma
        n_values = np.arange(0, l - abs(m) + 1, dtype=np.int64)
        inner = np.zeros((rho.size, n_values.size), dtype=np.complex128)
        for n in n_values:
            s_values = np.arange(int(n), min(l - abs(m), 2 * int(n)) + 1, dtype=np.int64)
            if (l - abs(m)) % 2:
                s_values = s_values[s_values % 2 == 1]
            else:
                s_values = s_values[s_values % 2 == 0]
            if s_values.size == 0:
                continue
            terms = np.zeros_like(rho, dtype=np.complex128)
            for s in s_values:
                log_weight = base_log - (
                    log_factorial(2 * int(n) - int(s))
                    + log_factorial(int(s) - int(n))
                    + log_factorial((l + abs(m) - int(s)) // 2)
                    + log_factorial((l - abs(m) - int(s)) // 2)
                )
                q = 2 * int(n) - int(s)
                p = l - int(s)
                z = -wave_number * c[2]
                rho_over_k = rho / wave_number
                terms += (
                    base_phase
                    * np.exp(log_weight + _log_abs_power(z, q) + _log_abs_power(rho_over_k, p))
                    * _unit_phase(z) ** q
                    * _unit_phase(rho_over_k) ** p
                )
            inner[:, int(n)] = terms
        delta_order = int(n_values[-1])
        delta = shifted_delta_sequence(
            delta_order,
            gamma,
            float(c[2]),
            float(eta),
            upper_gamma_provider=lambda max_index: ws.upper_gamma(shell, max_index),
            series_exclusion=shell_data.rayleigh_zero,
        )
        return complex(
            np.sum(
                np.exp(-1j * (kgt @ c[:2]))
                * np.exp(1j * m * phi)
                * np.sum(
                    (gamma / complex(k))[:, None] ** (2 * n_values - 1) * delta * inner, axis=1
                )
            )
        )

    acc = accumulate_lattice_shell_series(
        control=control,
        name="reciprocal_shells",
        zero=0.0 + 0.0j,
        evaluate_shell=shell_increment,
    )
    return complex(((-1j) ** m) * ((-1.0) ** l) * acc)


def _shifted_real_sum(
    degree: int,
    order: int,
    *,
    rvec: Array,
    k: complex,
    k_parallel: Array,
    lattice: RectangularLattice2D,
    eta: float,
    shells: int | None,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    workspace: EwaldShellWorkspace | None = None,
) -> complex:
    l = int(degree)
    m = int(order)
    c = -np.asarray(rvec, dtype=float).reshape(3)
    if c[2] == 0.0 and (l - abs(m)) % 2:
        return 0.0 + 0.0j

    wave_number = complex(k)
    ws = _ensure_workspace(
        workspace=workspace,
        k=wave_number,
        k_parallel=k_parallel,
        lattice=lattice,
        eta=float(eta),
    )
    kp = np.asarray(ws.k_parallel, dtype=float).reshape(2)
    control = make_lattice_shell_control(
        shells=shells,
        max_shells=int(max_shells),
        shell_tolerance=float(shell_tolerance),
        name="real_shells",
    )

    def shell_increment(shell: int) -> complex:
        shell_data = ws.real_shell(shell)
        shifted = -(shell_data.shifts + c)
        radii = np.linalg.norm(shifted, axis=1)
        mask = radii > 0.0
        if not np.any(mask):
            return 0.0 + 0.0j
        shifts_xy = shell_data.shifts_xy[mask]
        shifted = shifted[mask]
        radii = radii[mask]
        ct = shifted[:, 2] / radii
        st = np.hypot(shifted[:, 0], shifted[:, 1]) / radii
        phi = np.arctan2(shifted[:, 1], shifted[:, 0])

        angular = np.zeros_like(radii, dtype=np.complex128)
        for idx, (ct_i, st_i, phi_i) in enumerate(zip(ct, st, phi, strict=True)):
            plm = legendre_normalized_trigon_scalar(float(ct_i), float(st_i), max(1, l))
            angular[idx] = (
                plm[l, abs(m)] * np.exp(1j * m * float(phi_i)) / structural_sum_m_normalization(m)
            )

        scaled_integral = scaled_real_integral_sequence(
            l,
            float(eta),
            wave_number,
            radii,
        )
        return complex(
            np.sum(
                np.exp(1j * (shifts_xy @ kp))
                * angular
                * scaled_integral
                / (math.sqrt(2.0) * wave_number * radii)
            )
        )

    acc = accumulate_lattice_shell_series(
        control=control,
        name="real_shells",
        zero=0.0 + 0.0j,
        evaluate_shell=shell_increment,
    )
    return complex(-1j * math.sqrt(2.0 / math.pi) * acc)


def ewald_structural_constant_2d(
    degree: int,
    order: int,
    *,
    k: complex,
    destination: Array,
    source: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    eta: float,
    real_shells: int | None,
    reciprocal_shells: int | None,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    exclude_zero_shift: bool = False,
    workspace: EwaldShellWorkspace | None = None,
) -> complex:
    """Evaluate one pyceles-normalized scalar Ewald structural constant.

    The constant matches the scalar table consumed by
    `block_from_structural_sums`: degree `L`, order `M` stores the lattice sum
    of `h_L^(1)(k r) P_L^|M|(cos theta) exp(i M phi)` with the Bloch phase
    convention used by the periodic direct-sum oracle.
    """
    l = int(degree)
    m = int(order)
    if l < 0:
        raise ValueError(f"`degree` must be >= 0. Got {degree!r}.")
    if abs(m) > l:
        raise ValueError(f"`order` must satisfy |order| <= degree. Got {(degree, order)!r}.")
    eta_f = float(eta)
    if not np.isfinite(eta_f) or eta_f <= 0.0:
        raise ValueError(f"`eta` must be finite and positive. Got {eta!r}.")
    ws = _ensure_workspace(
        workspace=workspace,
        k=k,
        k_parallel=k_parallel,
        lattice=lattice,
        eta=eta_f,
    )
    destination_arr = np.asarray(destination, dtype=float).reshape(3)
    source_arr = np.asarray(source, dtype=float).reshape(3)
    raw_rvec = destination_arr - source_arr
    rvec = np.asarray(raw_rvec, dtype=float).copy()
    rvec[:2], lattice_shift_xy = _canonicalize_lateral_displacements(rvec[:2], lattice)
    bloch_phase = complex(
        np.exp(
            1j
            * np.dot(
                np.asarray(k_parallel, dtype=float).reshape(2),
                np.asarray(lattice_shift_xy, dtype=float).reshape(2),
            )
        )
    )
    coordinate_scale = float(max(abs(float(destination_arr[2])), abs(float(source_arr[2]))))
    same_plane_atol = same_plane_z_tolerance(complex(k), coordinate_scale=coordinate_scale)
    reciprocal_rvec = rvec.copy()
    if abs(float(rvec[2])) <= same_plane_atol:
        reciprocal_rvec[2] = 0.0
    is_self = (
        bool(exclude_zero_shift)
        and float(raw_rvec[0]) == 0.0
        and float(raw_rvec[1]) == 0.0
        and float(raw_rvec[2]) == 0.0
    )
    if is_self:
        value = _same_plane_reciprocal_sum(
            l,
            m,
            k=k,
            k_parallel=k_parallel,
            lattice=lattice,
            eta=eta_f,
            shells=reciprocal_shells,
            c_xy=np.zeros(2, dtype=float),
            shell_tolerance=float(shell_tolerance),
            max_shells=int(max_shells),
            workspace=ws,
        ) + _same_plane_real_sum(
            l,
            m,
            k=k,
            k_parallel=k_parallel,
            lattice=lattice,
            eta=eta_f,
            shells=real_shells,
            shell_tolerance=float(shell_tolerance),
            max_shells=int(max_shells),
            workspace=ws,
        )
        if l == 0:
            value += _self_correction(complex(k), eta_f)
    else:
        value = _shifted_reciprocal_sum(
            l,
            m,
            rvec=reciprocal_rvec,
            k=k,
            k_parallel=k_parallel,
            lattice=lattice,
            eta=eta_f,
            shells=reciprocal_shells,
            shell_tolerance=float(shell_tolerance),
            max_shells=int(max_shells),
            workspace=ws,
        ) + _shifted_real_sum(
            l,
            m,
            rvec=rvec,
            k=k,
            k_parallel=k_parallel,
            lattice=lattice,
            eta=eta_f,
            shells=real_shells,
            shell_tolerance=float(shell_tolerance),
            max_shells=int(max_shells),
            workspace=ws,
        )
    return complex(bloch_phase * structural_sum_m_normalization(m) * value)


def ewald_structural_sums_2d(
    *,
    lmax: int,
    k: complex,
    destination: Array,
    source: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    eta: float,
    real_shells: int | None,
    reciprocal_shells: int | None,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    exclude_zero_shift: bool = False,
    dtype: npt.DTypeLike = np.complex128,
    workspace: EwaldShellWorkspace | None = None,
) -> Array:
    """Evaluate a scalar structural table using rectangular-lattice Ewald sums."""
    out_dtype = np.dtype(dtype)
    order = 2 * int(lmax)
    if order < 0:
        raise ValueError(f"`lmax` must be >= 0. Got {lmax!r}.")
    sums = np.zeros((order + 1, 2 * order + 1), dtype=np.complex128)
    offset = order
    ws = _ensure_workspace(
        workspace=workspace,
        k=k,
        k_parallel=k_parallel,
        lattice=lattice,
        eta=float(eta),
    )
    for degree in range(order + 1):
        for m in range(-degree, degree + 1):
            sums[degree, m + offset] = ewald_structural_constant_2d(
                degree,
                m,
                k=k,
                destination=destination,
                source=source,
                lattice=lattice,
                k_parallel=k_parallel,
                eta=float(eta),
                real_shells=real_shells,
                reciprocal_shells=reciprocal_shells,
                shell_tolerance=float(shell_tolerance),
                max_shells=int(max_shells),
                exclude_zero_shift=bool(exclude_zero_shift),
                workspace=ws,
            )
    return np.asarray(sums, dtype=out_dtype)


@dataclass(frozen=True)
class _PairShells:
    """Prepared pair batch, with shell increments in canonical cell coordinates."""

    shape: tuple[int, int, int]
    reciprocal: Callable[[int], Array]
    real: Callable[[int], Array]
    bloch_phase: Array | None

    def combine(self, real: Array, reciprocal: Array) -> Array:
        total = reciprocal + real
        if self.bloch_phase is not None:
            total *= self.bloch_phase[:, None, None]
        if not np.all(np.isfinite(total)):
            raise FloatingPointError(
                "Periodic Ewald structural sum produced non-finite coefficients"
            )
        return cast(Array, total)


def _prepare_pair_shells(
    *, relative: Array, same_plane: Array, order: int, workspace: EwaldShellWorkspace
) -> _PairShells:
    """Share actual shell evaluation between fixed/adaptive sums and preflight.

    ``relative`` is source minus destination. The reciprocal routing mask must
    be computed from the original endpoints, before translating/canonicalizing
    the pairs. The real-space formula retains the actual separation.
    """
    ws = workspace
    k, lattice, eta = ws.k, ws.lattice, ws.eta
    c = np.array(relative, dtype=float, copy=True).reshape(-1, 3)
    same_plane_points = np.asarray(same_plane, dtype=bool).reshape(-1)
    if len(c) != len(same_plane_points):
        raise ValueError("Same-plane mask must match the Ewald pair batch")
    shape = (len(c), order + 1, 2 * order + 1)
    offset = order
    c[:, :2], lattice_shift_xy = _canonicalize_lateral_displacements(c[:, :2], lattice)
    kp = np.asarray(ws.k_parallel, dtype=float).reshape(2)
    bloch_phase = np.exp(-1j * (lattice_shift_xy @ kp)) if np.any(kp != 0.0) else None
    cxy = c[:, :2]
    exact_same_plane_points = c[:, 2] == 0.0
    shifted_mask = ~same_plane_points
    has_same = bool(np.any(same_plane_points))
    has_shifted = bool(np.any(shifted_mask))
    # Partition coordinates once, not the much larger phase array per shell.
    same_xy = cxy[same_plane_points] if has_shifted else cxy
    shifted_xy = cxy[shifted_mask] if has_same else cxy
    cz_shifted = c[shifted_mask, 2]
    max_same_n = order // 2

    def reciprocal_increment(shell: int) -> Array:
        shell_data = ws.reciprocal_shell(shell)
        kgt = shell_data.kgt
        rho = shell_data.rho
        phi = shell_data.phi
        gamma = shell_data.gamma
        inc = np.zeros(shape, dtype=np.complex128)

        if has_same:
            phase = np.exp(-1j * (same_xy @ kgt.T))
            for degree, m, vec in ws.same_plane_coefficients(shell, order):
                inc[same_plane_points, degree, m + offset] += (
                    structural_sum_m_normalization(m) * (1j) ** m * (phase @ vec)
                )

            del phase

        if has_shifted:
            exp_m_phi = {m: np.exp(1j * m * phi) for m in range(-order, order + 1)}
            phase = np.exp(-1j * (shifted_xy @ kgt.T))
            delta_full = shifted_delta_sequence_batched(
                order,
                gamma,
                cz_shifted,
                float(eta),
                upper_gamma_provider=lambda max_index: ws.upper_gamma(
                    shell,
                    max(max_same_n, max_index),
                ),
                series_exclusion=shell_data.rayleigh_zero,
            )
            wave_number = complex(k)
            area_log = _log_dimensionless_area(lattice, wave_number)
            base_phase = complex(_unit_phase(wave_number) ** -2)
            gamma_over_k = gamma / wave_number
            z = -wave_number * cz_shifted[:, None]
            rho_over_k = rho[None, :] / wave_number
            z_unit = _unit_phase(z)
            rho_unit = _unit_phase(rho_over_k)
            # These arguments do not depend on degree or azimuthal order.
            # Prepare their powers once per shell, rather than in every term.
            z_logs = [_log_abs_power(z, q) for q in range(order + 1)]
            rho_logs = [_log_abs_power(rho_over_k, p) for p in range(order + 1)]
            z_phases = [z_unit**q for q in range(order + 1)]
            rho_phases = [rho_unit**p for p in range(order + 1)]
            gamma_powers = [gamma_over_k[None, :] ** (2 * n - 1) for n in range(order + 1)]
            for degree in range(order + 1):
                for m in range(-degree, degree + 1):
                    base_log = (
                        log_spherical_factorial_root(degree, m) - degree * math.log(2.0) - area_log
                    )
                    n_vals = np.arange(0, degree - abs(m) + 1, dtype=np.int64)
                    if n_vals.size == 0:
                        continue
                    acc = np.zeros((cz_shifted.size, rho.size), dtype=np.complex128)
                    for n in n_vals:
                        s_vals = np.arange(
                            int(n), min(degree - abs(m), 2 * int(n)) + 1, dtype=np.int64
                        )
                        s_vals = (
                            s_vals[s_vals % 2 == 1]
                            if (degree - abs(m)) % 2
                            else s_vals[s_vals % 2 == 0]
                        )
                        if s_vals.size == 0:
                            continue
                        terms = np.zeros((cz_shifted.size, rho.size), dtype=np.complex128)
                        for s in s_vals:
                            log_weight = base_log - (
                                log_factorial(2 * int(n) - int(s))
                                + log_factorial(int(s) - int(n))
                                + log_factorial((degree + abs(m) - int(s)) // 2)
                                + log_factorial((degree - abs(m) - int(s)) // 2)
                            )
                            q = 2 * int(n) - int(s)
                            p = degree - int(s)
                            terms += (
                                base_phase
                                * np.exp(log_weight + z_logs[q] + rho_logs[p])
                                * z_phases[q]
                                * rho_phases[p]
                            )
                        acc += gamma_powers[int(n)] * delta_full[:, :, int(n)] * terms
                    vec = exp_m_phi[m][None, :] * acc
                    vals = (
                        structural_sum_m_normalization(m)
                        * ((-1j) ** m)
                        * ((-1.0) ** degree)
                        * np.sum(
                            phase * vec,
                            axis=1,
                        )
                    )
                    inc[shifted_mask, degree, m + offset] += vals
        if not np.all(np.isfinite(inc)):
            raise FloatingPointError(
                "Periodic Ewald reciprocal shell produced non-finite structural "
                f"coefficients at order={order}, shell={shell}."
            )
        return inc

    def real_increment(shell: int) -> Array:
        shell_data = ws.real_shell(shell)
        shifted = -(shell_data.shifts[None, :, :] + c[:, None, :])
        radii = np.linalg.norm(shifted, axis=2)
        inc = np.zeros(shape, dtype=np.complex128)
        mask = radii > 0.0
        if np.any(mask):
            point_idx, shell_idx = np.nonzero(mask)
            shifted_valid = shifted[point_idx, shell_idx, :]
            radii_valid = radii[point_idx, shell_idx]
            ct = shifted_valid[:, 2] / radii_valid
            st = np.hypot(shifted_valid[:, 0], shifted_valid[:, 1]) / radii_valid
            phi = np.arctan2(shifted_valid[:, 1], shifted_valid[:, 0])
            plm = np.asarray(legendre_normalized_trigon(ct, st, max(1, order)), dtype=np.float64)
            phase_shell = np.asarray(shell_data.phase_xy[shell_idx], dtype=np.complex128)
            exp_m_phi = {m: np.exp(1j * m * phi) for m in range(-order, order + 1)}
            wave_number = complex(k)
            kz_r = wave_number * radii_valid
            radial_degrees = (
                iter(scaled_real_integral_sequences(order, eta, k, radii_valid).T)
                if wave_number.imag != 0.0
                else _iter_scaled_real_integral_degrees(order, eta, wave_number.real, radii_valid)
            )
            for degree, scaled_integral in enumerate(radial_degrees):
                radial = -1j / math.sqrt(math.pi) * phase_shell * scaled_integral / kz_r
                for m in range(-degree, degree + 1):
                    contrib = radial * plm[degree, abs(m), :] * exp_m_phi[m]
                    if (degree - abs(m)) % 2:
                        # Exact same-plane real-space terms vanish for odd
                        # degree-|m|.  Apply this per point, not per batch:
                        # regular xz/yz diagnostic slices often contain a
                        # same-z row embedded in otherwise shifted rows.
                        contrib = np.where(exact_same_plane_points[point_idx], 0.0 + 0.0j, contrib)
                    np.add.at(inc[:, degree, m + offset], point_idx, contrib)
        if not np.all(np.isfinite(inc)):
            raise FloatingPointError(
                "Periodic Ewald real-space shell produced non-finite structural "
                f"coefficients at order={order}, shell={shell}."
            )
        return inc

    return _PairShells(shape, reciprocal_increment, real_increment, bloch_phase)


def ewald_structural_sums_2d_batch(
    *,
    lmax_struct: int,
    structural_order: int | None = None,
    k: complex,
    destinations: Array,
    source: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    eta: float,
    real_shells: int | None,
    reciprocal_shells: int | None,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    dtype: npt.DTypeLike = np.complex128,
    workspace: EwaldShellWorkspace | None = None,
    _observe_shell: Callable[[str, int, Array], None] | None = None,
) -> Array:
    """Evaluate batched pyceles-normalized scalar structural sums.

    This helper owns the vectorized CPU reference implementation used by
    periodic in-slab near-field evaluation. Keeping it in ``core.periodic``
    makes the same structural-sum contract available to future accelerated
    backends without tying it to one postprocessing module.

    ``lmax_struct`` is the historical *capacity* parameter: without an
    override the table extends through scalar degree ``2*lmax_struct``.
    ``structural_order`` may select any smaller exact maximum degree.  This is
    useful for point-local ``l=1`` projection, whose Wigner-3j triangle rule
    only requires ``p <= lmax_source + 1`` and can therefore end at an odd
    degree.  The override changes neither normalization nor retained entries.

    The private setup observer sees each shell increment before accumulation
    and Bloch phase restoration. It must not modify the array.
    """
    out_dtype = np.dtype(dtype)
    dest = np.asarray(destinations, dtype=float).reshape(-1, 3)
    source_arr = np.asarray(source, dtype=float).reshape(3)
    n_points = int(dest.shape[0])
    maximum_order = 2 * int(lmax_struct)
    if maximum_order < 0:
        raise ValueError(f"`lmax_struct` must be >= 0. Got {lmax_struct!r}.")
    order = maximum_order if structural_order is None else int(structural_order)
    if order < 0 or order > maximum_order:
        raise ValueError(
            "`structural_order` must lie between 0 and 2*lmax_struct. "
            f"Got structural_order={structural_order!r}, lmax_struct={lmax_struct!r}."
        )
    if n_points == 0:
        return np.zeros((0, order + 1, 2 * order + 1), dtype=out_dtype)
    ws = _ensure_workspace(
        workspace=workspace,
        k=k,
        k_parallel=k_parallel,
        lattice=lattice,
        eta=float(eta),
    )
    prepared = _prepare_pair_shells(
        relative=source_arr[None, :] - dest,
        same_plane=same_plane_z_mask(complex(k), source_arr[2], dest[:, 2]),
        order=order,
        workspace=ws,
    )

    def accumulate(
        kind: str, evaluate: Callable[[int], Array], count: int | None, minimum: int = 0
    ) -> Array:
        control = make_lattice_shell_control(
            shells=count,
            max_shells=int(max_shells),
            shell_tolerance=float(shell_tolerance),
            name=f"{kind}_shells",
            min_converged_shell=minimum,
        )

        def observe(shell: int) -> Array:
            inc = evaluate(shell)
            if _observe_shell is not None:
                _observe_shell(kind, shell, inc)
            return inc

        total = np.asarray(
            accumulate_lattice_shell_series(
                control=control,
                name=f"{kind}_shells",
                zero=np.zeros(prepared.shape, dtype=np.complex128),
                evaluate_shell=observe if _observe_shell is not None else evaluate,
            ),
            dtype=np.complex128,
        )
        if not np.all(np.isfinite(total)):
            raise FloatingPointError(
                f"Periodic Ewald {kind} accumulation produced non-finite structural coefficients at order={order}."
            )
        return total

    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        reciprocal = accumulate(
            "reciprocal",
            prepared.reciprocal,
            reciprocal_shells,
            ws.minimum_reciprocal_shell_for_propagating_orders(rayleigh_margin=1e-12),
        )
        real = accumulate("real", prepared.real, real_shells)
    return np.asarray(prepared.combine(real, reciprocal), dtype=out_dtype)


def periodic_ewald_block(
    *,
    lmax: int,
    k: complex,
    destination: Array,
    source: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    eta: float,
    real_shells: int | None,
    reciprocal_shells: int | None,
    ab5: Array,
    dtype: npt.DTypeLike = np.complex128,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    exclude_zero_shift: bool = False,
    workspace: EwaldShellWorkspace | None = None,
) -> Array:
    """Assemble one periodic SVWF coupling block from Ewald structural constants."""
    sums = ewald_structural_sums_2d(
        lmax=int(lmax),
        k=k,
        destination=destination,
        source=source,
        lattice=lattice,
        k_parallel=k_parallel,
        eta=float(eta),
        real_shells=real_shells,
        reciprocal_shells=reciprocal_shells,
        shell_tolerance=float(shell_tolerance),
        max_shells=int(max_shells),
        exclude_zero_shift=bool(exclude_zero_shift),
        dtype=np.complex128,
        workspace=workspace,
    )
    return block_from_structural_sums(
        lmax=int(lmax),
        structural_sums=sums,
        ab5=ab5,
        dtype=dtype,
    )


def _add_self_correction_to_batched_sums(
    sums: Array,
    *,
    local_destination_index: int,
    k: complex,
    eta: float,
) -> None:
    """Patch the same-particle central-point correction into one batched table."""
    idx = int(local_destination_index)
    if idx < 0 or idx >= sums.shape[0]:
        return
    order = int(sums.shape[1] - 1)
    sums[idx, 0, order] += structural_sum_m_normalization(0) * _self_correction(
        complex(k), float(eta)
    )


def periodic_ewald_sums_for_source(
    *,
    source_index: int,
    lmax: int,
    k: complex,
    positions: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    eta: float,
    real_shells: int | None,
    reciprocal_shells: int | None,
    shell_tolerance: float,
    max_shells: int,
    workspace: EwaldShellWorkspace,
    destination_indices: Sequence[int] | Array | None = None,
) -> Array:
    """Evaluate one source batch including its physical self correction."""
    src_idx = int(source_index)
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if destination_indices is None:
        target_positions = pos
        self_rows: Iterable[int] = (src_idx,)
    else:
        indices = np.asarray(destination_indices, dtype=np.int64).reshape(-1)
        target_positions = pos[indices]
        self_rows = np.flatnonzero(indices == src_idx)
    sums = ewald_structural_sums_2d_batch(
        lmax_struct=int(lmax),
        k=k,
        destinations=target_positions,
        source=pos[src_idx],
        lattice=lattice,
        k_parallel=k_parallel,
        eta=float(eta),
        real_shells=real_shells,
        reciprocal_shells=reciprocal_shells,
        shell_tolerance=float(shell_tolerance),
        max_shells=int(max_shells),
        dtype=np.complex128,
        workspace=workspace,
    )
    for row in self_rows:
        _add_self_correction_to_batched_sums(
            sums,
            local_destination_index=int(row),
            k=k,
            eta=float(eta),
        )
    return sums


def periodic_ewald_blocks_for_source(
    *,
    source_index: int,
    lmax: int,
    k: complex,
    positions: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    eta: float,
    real_shells: int | None,
    reciprocal_shells: int | None,
    ab5: Array,
    dtype: npt.DTypeLike,
    shell_tolerance: float,
    max_shells: int,
    workspace: EwaldShellWorkspace,
    projection: StructuralProjection | None = None,
    destination_indices: Sequence[int] | Array | None = None,
) -> Array:
    """Return selected destination blocks for one source in one structural batch."""
    sums = periodic_ewald_sums_for_source(
        source_index=source_index,
        lmax=lmax,
        k=k,
        positions=positions,
        lattice=lattice,
        k_parallel=k_parallel,
        eta=eta,
        real_shells=real_shells,
        reciprocal_shells=reciprocal_shells,
        shell_tolerance=shell_tolerance,
        max_shells=max_shells,
        workspace=workspace,
        destination_indices=destination_indices,
    )
    return blocks_from_structural_sums(
        lmax=lmax, structural_sums=sums, ab5=ab5, dtype=dtype, projection=projection
    )


def apply_periodic_ewald_sum(
    *,
    lmax: int,
    k: complex,
    positions: Array,
    x: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    eta: float,
    real_shells: int | None,
    reciprocal_shells: int | None,
    ab5: Array,
    dtype: npt.DTypeLike = np.complex128,
    shell_tolerance: float = 1.0e-10,
    max_shells: int = 32,
    structural_cache: Array | None = None,
    workspace: EwaldShellWorkspace | None = None,
    projection: StructuralProjection | None = None,
    adjoint: bool = False,
) -> Array:
    """Apply the Ewald Bloch image sum or its adjoint to SVWF coefficients.

    The no-cache path batches all destinations for one source particle at a
    time. This keeps iterative CPU runs matrix-free without recomputing one
    complete scalar Ewald table independently for every pair block.
    """
    out_dtype = np.dtype(dtype)
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    ns = pos.shape[0]
    values = np.asarray(x, dtype=out_dtype)
    arr = particle_states(values, ns, lmax)
    y = np.zeros_like(arr)
    if arr.shape[-1] == 0 or ns == 0:
        return y.reshape(values.shape)
    if adjoint:
        arr = np.conjugate(arr)
    if structural_cache is not None and (
        structural_cache.shape != (ns, ns, (2 * lmax + 1) ** 2)
        or structural_cache.dtype != out_dtype
    ):
        raise ValueError("Invalid packed structural cache shape or precision.")
    if projection is None:
        projection = StructuralProjection.build(lmax=lmax, ab5=ab5, dtype=dtype)
    ws = (
        None
        if structural_cache is not None
        else _ensure_workspace(
            workspace=workspace,
            k=k,
            k_parallel=k_parallel,
            lattice=lattice,
            eta=float(eta),
        )
    )

    for j in range(ns):
        if structural_cache is None:
            assert ws is not None
            sums = periodic_ewald_sums_for_source(
                source_index=j,
                lmax=lmax,
                k=k,
                positions=pos,
                lattice=lattice,
                k_parallel=k_parallel,
                eta=eta,
                real_shells=real_shells,
                reciprocal_shells=reciprocal_shells,
                shell_tolerance=shell_tolerance,
                max_shells=max_shells,
                workspace=ws,
            )
            packed = projection.pack(sums)[None, ...]
            del sums
        else:
            packed = structural_cache[j : j + 1]
        if adjoint:
            y[j] = projection.transpose(packed, arr)[0]
        else:
            y += projection.forward(packed, arr[j : j + 1])
        del packed
    if adjoint:
        np.conjugate(y, out=y)
    return y.reshape(values.shape)


__all__ = [
    "EwaldShellWorkspace",
    "PeriodicEwaldConvergenceError",
    "apply_periodic_ewald_sum",
    "default_ewald_eta",
    "ewald_self_correction",
    "ewald_structural_constant_2d",
    "ewald_structural_sums_2d",
    "ewald_structural_sums_2d_batch",
    "periodic_ewald_block",
]
