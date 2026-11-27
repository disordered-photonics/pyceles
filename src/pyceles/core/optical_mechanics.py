"""Sparse force and torque contractions in the CELES-compatible SVWF basis.

Momentum and angular-momentum flux determine the load without a particle
response model. Prepare the sparse maps once, then contract in O(L^2) per
particle. In a lossless host force requires actual regular reception through
outgoing order L+1. Absorbing-host flux also retains the regular self term and
the specified finite control surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from operator import index
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.special import spherical_jn

from pyceles._dtypes import as_supported_complex_dtype
from pyceles._optional import import_cupy
from pyceles.core.indexing import index_vswf, iter_modes, n_modes, n_scalar
from pyceles.core.radial import passive_wavenumber, sph_hankel1


def _angular_momentum_raise(degree: int, m: int) -> float:
    # The abs(m), no-Condon--Shortley gauge changes sign at m=0.
    return (1 if m < 0 else -1) * sqrt((degree - m) * (degree + m + 1))


def _angular_momentum_generators(lmax: int) -> tuple[csr_matrix, tuple[csr_matrix, ...]]:
    size = n_modes(lmax)
    if size == 0:
        zero = csr_matrix((0, 0), dtype=np.complex128)
        return zero, (zero, zero, zero)
    modes = list(iter_modes(lmax))
    rows: list[int] = []
    columns: list[int] = []
    values: list[complex] = []
    for tau, degree, m, column in modes:
        if m < degree:
            rows.append(index_vswf(degree, m + 1, tau, lmax))
            columns.append(column)
            values.append(_angular_momentum_raise(degree, m))
    plus = coo_matrix(
        (
            np.asarray(values, dtype=complex),
            (np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)),
        ),
        shape=(size, size),
    ).tocsr()
    minus = plus.conj().T
    return plus, (
        (plus + minus) / 2,
        (plus - minus) / (2j),
        diags([m for _, _, m, _ in modes], dtype=complex, format="csr"),
    )


@dataclass(frozen=True)
class LoadContractions:
    outgoing_lmax: int
    outgoing_columns: Any
    momentum: tuple[Any, ...]
    angular_momentum: tuple[Any, ...]
    dtype: np.dtype
    xp: Any

    def apply(
        self,
        exciting: Any,
        outgoing: Any,
        *,
        k: float,
        n_medium: complex,
    ) -> tuple[Any, Any]:
        """Return normalized force and torque about the expansion centre.

        Exciting coefficients must contain the actual L+1 receiving shell.
        Outgoing coefficients stop at L. Modes occupy the last axis in
        tau-major M/N ordering; leading axes label particles/channels.
        Products and reductions use the prepared accumulation dtype.
        """
        host = complex(n_medium)
        if not np.isfinite(host) or host.imag != 0 or host.real <= 0:
            raise ValueError("coefficient loads require a finite positive real host index")
        if not np.isfinite(k) or k <= 0:
            raise ValueError("k must be finite and positive")
        xp = self.xp
        exciting = xp.asarray(exciting, dtype=self.dtype)
        outgoing = xp.asarray(outgoing, dtype=self.dtype)
        if exciting.shape[-1:] != (n_modes(self.outgoing_lmax + 1),):
            raise ValueError("exciting must include degree L+1 in tau-major ordering")
        if outgoing.shape[-1:] != (n_modes(self.outgoing_lmax),):
            raise ValueError("outgoing must contain the prepared degrees 1 through L")
        if exciting.shape[:-1] != outgoing.shape[:-1]:
            raise ValueError("exciting and outgoing must have matching leading shapes")
        shape = (*outgoing.shape[:-1], 3)
        exciting = exciting.reshape(-1, exciting.shape[-1])
        outgoing = outgoing.reshape(-1, outgoing.shape[-1])

        def quadratic(operators: tuple[Any, ...]) -> Any:
            values = []
            for operator in operators:
                projected = (operator @ outgoing.T).T
                interference = xp.sum(exciting.conj() * projected, axis=-1).real
                recoil = xp.sum(outgoing.conj() * projected[:, self.outgoing_columns], axis=-1).real
                values.append(interference + recoil)
            return xp.stack(values, axis=-1).reshape(shape)

        force = -(host.real**2) / (2 * k**2) * quadratic(self.momentum)
        torque = -np.pi * host.real**2 / (2 * k**3) * quadratic(self.angular_momentum)
        return force, torque


def prepare_load_contractions(
    outgoing_lmax: int,
    *,
    accum_dtype: npt.DTypeLike = np.complex128,
    backend: str = "numpy",
) -> LoadContractions:
    """Prepare rectangular sparse Cartesian momentum/angular-momentum maps.

    Derive transverse momentum from the vector commutator [J+,Kz]=-K+.
    This avoids maintaining three separately expanded force formulas. The
    sparse products below occur only during preparation, never evaluation.
    """
    if outgoing_lmax < 1:
        raise ValueError("outgoing_lmax must be positive")
    dtype = as_supported_complex_dtype(accum_dtype, name="accum_dtype")
    if backend not in {"numpy", "cupy"}:
        raise ValueError("backend must be 'numpy' or 'cupy'")
    lmax = outgoing_lmax + 1
    size = n_modes(lmax)
    modes = list(iter_modes(lmax))
    j_plus, angular_momentum = _angular_momentum_generators(lmax)

    rows: list[int] = []
    columns: list[int] = []
    values: list[complex] = []
    for tau, degree, m, column in modes:
        if degree < lmax:
            row = index_vswf(degree + 1, m, tau, lmax)
            overlap = np.pi * np.sqrt(
                degree
                * (degree + 2)
                * ((degree + 1) ** 2 - m**2)
                / ((2 * degree + 1) * (2 * degree + 3) * (degree + 1) ** 2)
            )
            # Adjacent outgoing radial phases supply the factor i.
            rows.extend((row, column))
            columns.extend((column, row))
            values.extend((1j * overlap, -1j * overlap))
        if tau == 1:
            row = index_vswf(degree, m, 2, lmax)
            overlap = np.pi * m / (degree * (degree + 1))
            rows.extend((row, column))
            columns.extend((column, row))
            values.extend((overlap, overlap))
    k_z = coo_matrix(
        (
            np.asarray(values, dtype=np.complex128),
            (np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)),
        ),
        shape=(size, size),
    ).tocsr()
    k_plus = -(j_plus @ k_z - k_z @ j_plus)
    k_minus = k_plus.conj().T
    momentum: tuple[csr_matrix, ...] = ((k_plus + k_minus) / 2, (k_plus - k_minus) / (2j), k_z)

    # Retain receive rows through L+1 and outgoing columns only through L.
    scalar_count = n_scalar(outgoing_lmax)
    outgoing_columns = np.r_[
        np.arange(scalar_count), np.arange(n_scalar(lmax), n_scalar(lmax) + scalar_count)
    ]
    momentum = tuple(operator[:, outgoing_columns].tocsr() for operator in momentum)
    angular_momentum = tuple(operator[:, outgoing_columns].tocsr() for operator in angular_momentum)
    for operator in (*momentum, *angular_momentum):
        operator.eliminate_zeros()
    xp: Any = np
    if backend == "cupy":
        xp, _ = import_cupy()
        from cupyx.scipy.sparse import csr_matrix as device_csr

        momentum = tuple(device_csr(operator.astype(dtype)) for operator in momentum)
        angular_momentum = tuple(
            device_csr(operator.astype(dtype)) for operator in angular_momentum
        )
        outgoing_columns = xp.asarray(outgoing_columns)
    else:
        momentum = tuple(operator.astype(dtype) for operator in momentum)
        angular_momentum = tuple(operator.astype(dtype) for operator in angular_momentum)
    return LoadContractions(
        outgoing_lmax,
        outgoing_columns,
        momentum,
        angular_momentum,
        dtype,
        xp,
    )


@dataclass(frozen=True)
class SurfaceLoadContractions:
    """Analytic finite-radius flux of the time-averaged Minkowski stress.

    This is a control-surface load. The radius must be the actual material
    boundary when interpreting it as a spherical body's load in an absorbing
    host. It is not a replacement for unknown boundary/host mechanics.
    """

    outgoing_lmax: int
    exciting_lmax: int
    radius: float
    k: complex
    n_medium: complex
    momentum: tuple[Any, ...]
    angular_momentum: tuple[Any, ...]
    dtype: np.dtype
    xp: Any

    def apply(self, exciting: Any, outgoing: Any) -> tuple[Any, Any]:
        """Contract sparse maps with O(L**2+K**2) work per coefficient row.

        Regular reception has its own truncation: in an absorbing medium its
        self term contributes, so L+1 is not a universal convergence rule.
        No fields, angular grids, radial functions or T inverses are evaluated.
        """
        xp = self.xp
        regular = xp.asarray(exciting, dtype=self.dtype)
        radiation = xp.asarray(outgoing, dtype=self.dtype)
        if regular.shape[-1:] != (n_modes(self.exciting_lmax),):
            raise ValueError("exciting must contain the prepared regular order")
        if radiation.shape[-1:] != (n_modes(self.outgoing_lmax),):
            raise ValueError("outgoing must contain the prepared outgoing order")
        if regular.shape[:-1] != radiation.shape[:-1]:
            raise ValueError("exciting and outgoing must have matching leading shapes")
        coefficients = xp.concatenate((regular, radiation), axis=-1)
        size = n_modes(self.exciting_lmax) + n_modes(self.outgoing_lmax)
        flat = coefficients.reshape((-1, size))

        def quadratic(operators):
            return xp.stack(
                [xp.sum(flat.conj() * (matrix @ flat.T).T, axis=-1).real for matrix in operators],
                axis=-1,
            ).reshape((*coefficients.shape[:-1], 3))

        return quadratic(self.momentum), quadratic(self.angular_momentum)


@dataclass(frozen=True)
class _SurfaceTerms:
    rows: Any
    columns: Any
    parameters: Any
    weights: Any
    conjugate: Any
    real: Any

    def values(self, radial: Any, xp: Any) -> Any:
        values = radial[..., self.parameters]
        return self.weights * xp.where(
            self.real, values.real, xp.where(self.conjugate, values.conj(), values)
        )

    def quadratic(self, coefficients: Any, radial: Any, xp: Any) -> Any:
        return xp.sum(
            coefficients[..., self.rows].conj()
            * coefficients[..., self.columns]
            * self.values(radial, xp),
            axis=-1,
        )


@dataclass(frozen=True)
class SurfaceLoadPlan:
    """Shared angular topology for bounded batches of spherical boundaries.

    Radius-dependent radial coefficients use O(batch_size * (L+K)) storage;
    the common angular terms use O(L**2+K**2), independently of the number of
    distinct radii. Native radial samples are evaluated on the host in double
    precision, then products and reductions follow the accumulation dtype.
    """

    outgoing_lmax: int
    exciting_lmax: int
    wavelength: float
    n_medium: complex
    dtype: np.dtype
    xp: Any
    _radial_terms: tuple[tuple[int, int, int, int, int], ...]
    _z: tuple[_SurfaceTerms, ...]
    _plus: tuple[_SurfaceTerms, ...]

    def _radial_values(self, radii: np.ndarray) -> Any:
        if radii.ndim != 1 or not np.all(np.isfinite(radii)) or np.any(radii <= 0):
            raise ValueError("radii must be a one-dimensional array of finite positive values")
        values = _surface_radial_values(
            self.exciting_lmax,
            self.outgoing_lmax,
            self._radial_terms,
            2 * np.pi / self.wavelength * self.n_medium * radii,
            self.n_medium,
            radii,
        )
        with np.errstate(over="raise", invalid="raise"):
            values = values.astype(self.dtype)
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("surface contractions exceed the accumulation dtype")
        return self.xp.asarray(values)

    def apply(self, exciting: Any, outgoing: Any, *, radii: np.ndarray) -> tuple[Any, Any]:
        """Evaluate one physical boundary per coefficient row.

        The caller batches rows to bound temporary coefficient products. No
        sparse matrix family is retained for each particle radius.
        """
        xp = self.xp
        regular = xp.asarray(exciting, dtype=self.dtype)
        radiation = xp.asarray(outgoing, dtype=self.dtype)
        if regular.shape[-1:] != (n_modes(self.exciting_lmax),):
            raise ValueError("exciting must contain the prepared regular order")
        if radiation.shape[-1:] != (n_modes(self.outgoing_lmax),):
            raise ValueError("outgoing must contain the prepared outgoing order")
        if regular.shape[:-1] != radiation.shape[:-1]:
            raise ValueError("exciting and outgoing must have matching leading shapes")
        shape = (*regular.shape[:-1], 3)
        coefficients = xp.concatenate((regular, radiation), axis=-1).reshape(
            (-1, n_modes(self.exciting_lmax) + n_modes(self.outgoing_lmax))
        )
        radii = np.asarray(radii, dtype=float)
        if radii.shape != (len(coefficients),):
            raise ValueError("radii must contain one radius per coefficient row")
        radial = self._radial_values(radii)
        loads = []
        for z, plus in zip(self._z, self._plus, strict=True):
            transverse = plus.quadratic(coefficients, radial, xp)
            longitudinal = z.quadratic(coefficients, radial, xp).real
            loads.append(
                xp.stack((transverse.real, transverse.imag, longitudinal), axis=-1).reshape(shape)
            )
        return loads[0], loads[1]


def prepare_surface_load_plan(
    outgoing_lmax: int,
    *,
    exciting_lmax: int,
    wavelength: float,
    n_medium: complex,
    accum_dtype: npt.DTypeLike = np.complex128,
    backend: str = "numpy",
) -> SurfaceLoadPlan:
    """Prepare radius-independent angular terms for finite-boundary loads.

    Both regular and outgoing self terms are retained. Gaunt selection rules
    give z; [J+,Qz]=-Q+ gives the transverse components. This operation samples
    no fields or angular quadrature and allocates no particle-indexed maps.
    """
    outgoing_lmax, exciting_lmax = index(outgoing_lmax), index(exciting_lmax)
    if min(outgoing_lmax, exciting_lmax) < 0 or max(outgoing_lmax, exciting_lmax) < 1:
        raise ValueError("surface orders must be nonnegative with at least one positive order")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be finite and positive")
    n_medium = passive_wavenumber(n_medium)
    if backend not in {"numpy", "cupy"}:
        raise ValueError("backend must be 'numpy' or 'cupy'")
    dtype = as_supported_complex_dtype(accum_dtype, name="accum_dtype")
    xp: Any = np if backend == "numpy" else import_cupy()[0]
    terms = _surface_radial_terms(exciting_lmax, outgoing_lmax)
    z, plus = _surface_angular_terms(exciting_lmax, outgoing_lmax, terms)

    def upload(values):
        return _SurfaceTerms(
            xp.asarray(values.rows),
            xp.asarray(values.columns),
            xp.asarray(values.parameters),
            xp.asarray(values.weights, dtype=np.empty((), dtype=dtype).real.dtype),
            xp.asarray(values.conjugate),
            xp.asarray(values.real),
        )

    return SurfaceLoadPlan(
        outgoing_lmax,
        exciting_lmax,
        float(wavelength),
        n_medium,
        dtype,
        xp,
        terms,
        tuple(upload(value) for value in z),
        tuple(upload(value) for value in plus),
    )


def prepare_surface_load_contractions(
    outgoing_lmax: int,
    *,
    exciting_lmax: int,
    radius: float,
    wavelength: float,
    n_medium: complex,
    accum_dtype: npt.DTypeLike = np.complex128,
    backend: str = "numpy",
) -> SurfaceLoadContractions:
    """Materialize sparse Cartesian load maps for one repeatedly used radius.

    Fields are peak phasors E and Hbar=Z0*H. The traction is
    Re(conj(epsilon)*E*(conj(E).normal)+Hbar*(conj(Hbar).normal))/2 minus
    (Re(epsilon)*|E|**2+|Hbar|**2)*normal/4, with epsilon=n_medium**2.
    Loads have units E**2*length**2 and E**2*length**3 before SI scaling.
    For different particle radii, reuse ``prepare_surface_load_plan`` instead.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    if backend not in {"numpy", "cupy"}:
        raise ValueError("backend must be 'numpy' or 'cupy'")
    plan = prepare_surface_load_plan(
        outgoing_lmax,
        exciting_lmax=exciting_lmax,
        wavelength=wavelength,
        n_medium=n_medium,
        accum_dtype=accum_dtype,
    )
    radial = plan._radial_values(np.array([radius]))[0]
    size = n_modes(plan.exciting_lmax) + n_modes(plan.outgoing_lmax)

    def matrix(terms):
        result = coo_matrix(
            (terms.values(radial, np), (terms.rows, terms.columns)), shape=(size, size)
        ).tocsr()
        result.eliminate_zeros()
        return result

    def cartesian(z, plus):
        with np.errstate(over="raise", invalid="raise"):
            longitudinal, transverse = matrix(z), matrix(plus)
            minus = transverse.conj().T
            result = ((transverse + minus) / 2, (transverse - minus) / (2j), longitudinal)
        if any(not np.all(np.isfinite(value.data)) for value in result):
            raise FloatingPointError("surface contractions exceed the accumulation dtype")
        return result

    force, torque = [cartesian(z, plus) for z, plus in zip(plan._z, plan._plus, strict=True)]
    xp: Any = np
    if backend == "cupy":
        xp, _ = import_cupy()
        from cupyx.scipy.sparse import csr_matrix as device_csr

        force, torque = [tuple(device_csr(value) for value in values) for values in (force, torque)]
    return SurfaceLoadContractions(
        plan.outgoing_lmax,
        plan.exciting_lmax,
        float(radius),
        2 * np.pi / wavelength * plan.n_medium,
        plan.n_medium,
        force,
        torque,
        plan.dtype,
        xp,
    )


def _surface_radial_terms(regular_order, outgoing_order):
    # kind 0: M/N momentum, 1: same-degree torque, 2: adjacent-degree momentum.
    orders = (regular_order, outgoing_order)
    terms = []
    for first in (0, 1):
        for second in (0, 1):
            for degree in range(1, min(orders[first], orders[second]) + 1):
                terms.append((0, first, second, degree, 1))
                if second >= first:
                    terms.extend((1, first, second, degree, tau) for tau in (1, 2))
            for degree in range(1, min(orders[first], orders[second] - 1) + 1):
                terms.extend((2, first, second, degree, tau) for tau in (1, 2))
    return tuple(terms)


def _surface_angular_terms(regular_order, outgoing_order, terms):
    orders = (regular_order, outgoing_order)
    offsets = (0, n_modes(regular_order))
    modes = list(iter_modes(regular_order)) + list(iter_modes(outgoing_order))
    z: list[list[tuple]] = [[], []]
    for parameter, (kind, first, second, degree, tau) in enumerate(terms):
        for m in range(-degree, degree + 1):
            weight = (
                m
                if kind != 2
                else np.pi
                * np.sqrt(
                    degree
                    * (degree + 2)
                    * ((degree + 1) ** 2 - m * m)
                    / ((2 * degree + 1) * (2 * degree + 3) * (degree + 1) ** 2)
                )
            )
            if weight == 0:
                continue
            row = offsets[first] + index_vswf(degree, m, tau, orders[first])
            column = offsets[second] + index_vswf(
                degree + (kind == 2), m, 2 if kind == 0 else tau, orders[second]
            )
            target = z[int(kind == 1)]
            target.append((row, column, parameter, weight, False, row == column))
            if row != column:
                target.append((column, row, parameter, weight, True, False))
    plus: list[list[tuple]] = [[], []]
    for entries, transverse in zip(z, plus, strict=True):
        for row, column, parameter, weight, conjugate, real in entries:
            _, degree, m, _ = modes[row]
            if m < degree:
                ladder = _angular_momentum_raise(degree, m)
                transverse.append((row + 1, column, parameter, -weight * ladder, conjugate, real))
            _, degree, m, _ = modes[column]
            if m > -degree:
                ladder = _angular_momentum_raise(degree, m - 1)
                transverse.append((row, column - 1, parameter, weight * ladder, conjugate, real))

    def arrays(entries):
        return _SurfaceTerms(
            *(
                np.array([entry[i] for entry in entries], dtype=dtype)
                for i, dtype in enumerate((np.intp, np.intp, np.intp, float, bool, bool))
            )
        )

    return tuple(arrays(value) for value in z), tuple(arrays(value) for value in plus)


def _surface_radial_values(regular_order, outgoing_order, terms, x, n, radius):
    """Cancel traction and pressure algebraically before floating-point evaluation.

    The scaled outgoing ratio t_l=x*h_(l+1)/h_l starts at 1-i*x and obeys
    t_l=2*l+1-x**2/t_(l-1). Native Hankel magnitudes plus these ratios retain
    the small radiative Wronskian even for deeply reactive lossless modes.
    """
    regular_argument = x.real if n.imag == 0 else x
    regular = spherical_jn(np.arange(regular_order + 2)[:, None], regular_argument[None, :])
    outgoing = sph_hankel1(np.arange(outgoing_order + 2)[:, None], x[None, :])
    if not np.all(np.isfinite(regular)) or not np.all(np.isfinite(outgoing)):
        raise FloatingPointError("surface radial values exceed double precision")
    radials = (regular, outgoing)
    ratios = np.empty((outgoing_order + 1, len(x)), dtype=complex)
    ratios[0] = 1 - 1j * x
    for degree in range(1, outgoing_order + 1):
        ratios[degree] = 2 * degree + 1 - x * x / ratios[degree - 1]
    nr2, ni2 = n.real**2, n.imag**2
    eps, rho = n * n, abs(n) ** 2
    values = []
    for kind, first, second, degree, tau in terms:
        zi, zj = radials[first], radials[second]
        if first == second == 1:
            a = abs(zi[degree]) ** 2 * np.conj(ratios[degree] / x)
            b = np.conj(a)
        else:
            a = np.conj(zi[degree + 1]) * zj[degree]
            b = np.conj(zi[degree]) * zj[degree + 1]
        z = np.conj(zi[degree]) * zj[degree]
        common = nr2 * (a - b) + ni2 * (a + b)
        if kind == 0:
            value = (
                np.pi
                * radius**2
                / (4 * degree * (degree + 1))
                * (eps.imag * (degree + 1) * z / x + 1j * common)
            )
        elif kind == 1:
            if first == second == 1:
                base = abs(zi[degree]) ** 2 / abs(x) ** 2
                value = (
                    rho * base * ratios[degree].imag
                    if tau == 1
                    else base
                    * (
                        eps.real * ratios[degree].imag
                        + eps.imag * (degree + 1 - ratios[degree].real)
                    )
                )
            elif tau == 1:
                value = 0.5j * rho * (a / x - b / np.conj(x))
            else:
                value = eps.imag * (degree + 1) * z / abs(x) ** 2 + 0.5j * (
                    eps * a / x - np.conj(eps) * b / np.conj(x)
                )
            value *= np.pi * radius**3 / 2
        else:
            if tau == 1:
                value = common
            else:
                u = np.conj(zi[degree]) * zj[degree]
                v = np.conj(zi[degree + 1]) * zj[degree + 1]
                value = (
                    nr2 * (a - b)
                    - ni2 * (a + b)
                    - 1j * eps.imag * (degree + 1) * (u / np.conj(x) - v / x)
                )
            value *= radius**2 / 4
        values.append(value)
    return np.stack(values, axis=-1)
