"""Directional sampled-basis helpers for pyceles MLFMM."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from functools import cache, cached_property
from typing import cast

import numpy as np
import scipy.sparse

from pyceles.core.indexing import n_scalar, scalar_index
from pyceles.core.spherical import legendre_normalized_trigon, legendre_normalized_trigon_scalar

Array = np.ndarray

# Sampled transport uses circular channels c+ = (u + i*v)/sqrt(2) and
# c- = (u - i*v)/sqrt(2), where u = Fth*a + i*Fph*b and
# v = Fph*a - i*Fth*b. This unitary, direction-independent change of basis
# commutes with all channel-independent transfers, translations and reflection.
# With H+/- = (Fth +/- i*Fph)/sqrt(2), emission is simply
# c+ = H+*(a+b), c- = H-*(a-b); reception is its Hermitian adjoint.
_SAMPLED_DIRECTIONAL_CHANNELS = 2
_INV_SQRT_TWO = math.sqrt(0.5)
_DEFAULT_MLFMM_INTERPOLATION_HALF_WIDTH = 4


@dataclass(frozen=True)
class MLFMMDirectionalGrid:
    """Shared sampled angular grid for one MLFMM directional level.

    The sampled channels live on the physical propagation directions stored in
    `directions`. The `reflection_permutation` maps samples under
    `(alpha, beta) -> (alpha, pi - beta)` so the physical convention stays
    centralized here rather than leaking into geometry offsets elsewhere.
    """

    order: int
    alpha: Array
    beta: Array
    beta_weights: Array
    directions: Array
    weights: Array
    reflection_permutation: Array


@dataclass(frozen=True)
class MLFMMDirectionalTransforms:
    """SVWF <-> sampled-direction transform operators for one shared grid.

    Canonical storage keeps `Fth/Fph`; receive maps use their lazy adjoints.
    Sampled transport contains only the two polarization-mixed channels.
    """

    box_order: int
    grid: MLFMMDirectionalGrid
    Fth: Array
    Fph: Array

    @cached_property
    def Fth_adj(self) -> Array:
        return np.asarray(np.conjugate(self.Fth.T), dtype=np.complex128)

    @cached_property
    def Fph_adj(self) -> Array:
        return np.asarray(np.conjugate(self.Fph.T), dtype=np.complex128)


@dataclass(frozen=True)
class MLFMMDirectionalStructuredTransforms:
    """Separable SVWF <-> sampled-direction transform factors.

    For tensor-product directional grids, each dense transform entry factors
    into an azimuthal phase `exp(i*m*alpha)` and a beta-dependent coefficient.
    This representation is algebraically equivalent to `MLFMMDirectionalTransforms`
    while avoiding dense `(n_alpha*n_beta, n_scalar)` storage.
    """

    box_order: int
    grid: MLFMMDirectionalGrid
    fth_beta: Array
    fph_beta: Array
    m_of_scalar: Array


MLFMMDirectionalTransformData = MLFMMDirectionalTransforms | MLFMMDirectionalStructuredTransforms
"""Directional transform payload accepted by the MLFMM host hierarchy."""


@dataclass(frozen=True)
class MLFMMDirectionalInterpolation:
    """Successive real angular maps between sampled directional grids."""

    source_order: int
    target_order: int
    factors: tuple[scipy.sparse.csr_matrix, ...]

    @property
    def matrix(self) -> scipy.sparse.csr_matrix:
        """Assemble the sparse product only for reference and diagnostics."""
        return _interpolation_product(self.factors)


def _cache_key_factor(value: float) -> int:
    return round(float(value) * 1_000_000)


def _from_cache_key_factor(value: int) -> float:
    return float(value) / 1_000_000.0


def _legendre2(n: int, x: float) -> Array:
    """Return stable 4pi-normalized associated Legendre values for one degree.

    The directional transform builder only needs the Legendre values after the
    spherical-harmonic normalization is applied. Reusing the canonical
    normalized CELES recurrence keeps the shallow/high-order path finite
    without introducing a second angular-recurrence implementation here.
    """

    n_i = int(n)
    if n_i < 0:
        raise ValueError(f"n must be >= 0. Got {n}.")
    x_f = float(np.clip(x, -1.0, 1.0))
    st_f = math.sqrt(max(0.0, 1.0 - x_f * x_f))
    plm = legendre_normalized_trigon_scalar(x_f, st_f, n_i)
    phase = np.where(np.arange(n_i + 1, dtype=np.int32) & 1, -1.0, 1.0)
    return np.asarray(
        phase * plm[n_i, : n_i + 1] / math.sqrt(2.0 * np.pi),
        dtype=np.float64,
    )


def _directional_legendre_beta_table(beta: Array, max_degree: int) -> Array:
    """Return 4pi-normalized Legendre values on the directional polar grid.

    MLFMM directional grids are tensor-product alpha/beta grids. The associated
    Legendre factors depend only on beta, so this table is built once per polar
    ring and reused for every azimuthal sample.
    """

    max_degree_i = int(max_degree)
    beta_arr = np.asarray(beta, dtype=np.float64).reshape(-1)
    cos_beta = np.cos(beta_arr)
    sin_beta = np.sin(beta_arr)
    plm = np.asarray(
        legendre_normalized_trigon(cos_beta, sin_beta, max_degree_i, xp=np),
        dtype=np.float64,
    )
    m_phase = np.where(
        np.arange(max_degree_i + 1, dtype=np.int32) & 1,
        -1.0,
        1.0,
    )
    return np.asarray(
        plm * (m_phase[None, :, None] / math.sqrt(2.0 * np.pi)),
        dtype=np.float64,
    )


def _directional_reflection_permutation(
    alpha: Array, beta: Array, *, tol: float = 1.0e-12
) -> Array:
    """Return sampled-direction reindexing for `(alpha, beta) -> (alpha, pi - beta)`."""

    alpha_arr = np.asarray(alpha, dtype=float).reshape(-1)
    beta_arr = np.asarray(beta, dtype=float).reshape(-1)
    n_alpha = int(alpha_arr.size)
    n_beta = int(beta_arr.size)
    beta_targets = np.pi - beta_arr
    beta_perm = np.empty((n_beta,), dtype=np.int64)

    for ib, target in enumerate(beta_targets):
        idx = int(np.argmin(np.abs(beta_arr - float(target))))
        if abs(float(beta_arr[idx]) - float(target)) > float(tol):
            raise ValueError("beta grid does not support reflection mapping to pi-beta.")
        beta_perm[ib] = idx

    if np.unique(beta_perm).size != n_beta:
        raise ValueError("beta reflection mapping is not a permutation on the sampled grid.")

    perm = np.empty((n_alpha * n_beta,), dtype=np.int64)
    for ia in range(n_alpha):
        for ib in range(n_beta):
            perm[ia * n_beta + ib] = ia * n_beta + int(beta_perm[ib])
    if not np.array_equal(perm[perm], np.arange(perm.size, dtype=np.int64)):
        raise ValueError("reflection permutation is not involutive.")
    return perm


def apply_directional_reflection(
    permutation: Array,
    *channels: Array,
) -> tuple[Array, ...]:
    """Reindex sampled channels under the physical `(alpha, beta) -> (alpha, pi-beta)` map."""

    perm = np.asarray(permutation, dtype=np.int64).reshape(-1)
    size = int(perm.size)
    normalized = tuple(np.asarray(channel, dtype=np.complex128).reshape(-1) for channel in channels)
    if any(channel.size != size for channel in normalized):
        raise ValueError("Directional channels must match the permutation size.")
    return tuple(
        np.asarray(channel[perm], dtype=np.complex128, copy=False) for channel in normalized
    )


@cache
def _cached_directional_grid(
    order: int,
    alpha_factor_key: int,
    beta_factor_key: int,
) -> MLFMMDirectionalGrid:
    order_i = max(1, int(order))
    alpha_factor = max(1.0, _from_cache_key_factor(alpha_factor_key))
    beta_factor = max(1.0, _from_cache_key_factor(beta_factor_key))
    n_beta = max(2, int(np.ceil(beta_factor * (order_i + 1))))
    n_alpha = max(4, int(np.ceil(alpha_factor * (2 * (order_i + 1)))))
    if n_alpha % 2 != 0:
        n_alpha += 1

    cos_beta, w_beta = np.polynomial.legendre.leggauss(n_beta)
    beta = np.arccos(np.clip(cos_beta, -1.0, 1.0)).astype(float, copy=False)
    beta_weights = np.asarray(w_beta, dtype=float)
    alpha = ((2.0 * np.pi * np.arange(n_alpha, dtype=float) / n_alpha) + (np.pi / n_alpha)).astype(
        float, copy=False
    )

    agrid = alpha[:, None]
    bgrid = beta[None, :]
    directions = np.stack(
        (
            np.sin(bgrid) * np.cos(agrid),
            np.sin(bgrid) * np.sin(agrid),
            np.broadcast_to(np.cos(beta), (n_alpha, n_beta)),
        ),
        axis=-1,
    ).reshape(-1, 3)
    weights = np.broadcast_to(
        (beta_weights * (2.0 * np.pi / float(n_alpha)))[None, :],
        (n_alpha, n_beta),
    ).reshape(-1)

    return MLFMMDirectionalGrid(
        order=order_i,
        alpha=np.asarray(alpha, dtype=float),
        beta=np.asarray(beta, dtype=float),
        beta_weights=np.asarray(beta_weights, dtype=float),
        directions=np.asarray(directions, dtype=float),
        weights=np.asarray(weights, dtype=float),
        reflection_permutation=_directional_reflection_permutation(alpha, beta),
    )


def directional_grid(
    order: int,
    *,
    alpha_factor: float = 1.0,
    beta_factor: float = 1.0,
) -> MLFMMDirectionalGrid:
    """Return the shared sampled angular grid for one directional level."""

    return _cached_directional_grid(
        int(order),
        _cache_key_factor(alpha_factor),
        _cache_key_factor(beta_factor),
    )


def _scalar_m_values(box_order: int) -> Array:
    box_order_i = int(box_order)
    out = np.zeros((n_scalar(box_order_i),), dtype=np.int32)
    for l in range(1, box_order_i + 1):
        for m in range(-l, l + 1):
            out[scalar_index(l, m)] = int(m)
    return out


def _directional_beta_factors(
    box_order: int,
    grid: MLFMMDirectionalGrid,
) -> tuple[Array, Array, Array]:
    box_order_i = int(box_order)
    nscl = n_scalar(box_order_i)
    beta = np.asarray(grid.beta, dtype=np.float64).reshape(-1)
    sin_beta = np.maximum(1.0e-15, np.sin(beta))
    legendre = _directional_legendre_beta_table(beta, box_order_i + 1)
    fth_beta = np.zeros((beta.size, nscl), dtype=np.complex128)
    fph_beta = np.zeros_like(fth_beta)
    m_of_scalar = _scalar_m_values(box_order_i)

    for l in range(1, box_order_i + 1):
        prefactor = 1j * (1j**l)
        q_beta = math.sqrt(l * (l + 1.0)) / ((2.0 * l + 1.0) * sin_beta)
        l_scale = (2.0 * l + 1.0) / (l * (l + 1.0))
        for m in range(-l, l + 1):
            mm = abs(m)
            y_beta = legendre[l, mm, :]
            y1_beta = (
                math.sqrt(
                    (2.0 * l + 1.0)
                    / (2.0 * l + 3.0)
                    * (((l + 1.0) * (l + 1.0) - mm * mm) / ((l + 1.0) * (l + 1.0)))
                )
                * legendre[l + 1, mm, :]
            )
            y2_beta = (
                0.0
                if mm == l
                else math.sqrt((2.0 * l + 1.0) / (2.0 * l - 1.0) * ((l * l - mm * mm) / (l * l)))
                * legendre[l - 1, mm, :]
            )
            idx = scalar_index(l, m)
            fth_beta[:, idx] = prefactor * ((y1_beta - y2_beta) * q_beta)
            fph_beta[:, idx] = prefactor * ((1j * m * l_scale * y_beta) * q_beta)

    return fth_beta, fph_beta, m_of_scalar


def _circular_beta_factors(fth_beta: Array, fph_beta: Array) -> tuple[Array, Array]:
    """Factor the unitary two-channel map without changing its normalization.

    The 1/sqrt(2) belongs in BOTH forward factors and their adjoints. Box
    coefficient sums/differences are intentionally unnormalized.
    """

    phi_i = 1j * fph_beta
    return (fth_beta + phi_i) * _INV_SQRT_TWO, (fth_beta - phi_i) * _INV_SQRT_TWO


@cache
def _cached_structured_directional_transforms(
    box_order: int,
    grid_order: int,
    alpha_factor_key: int,
    beta_factor_key: int,
) -> MLFMMDirectionalStructuredTransforms:
    box_order_i = int(box_order)
    grid = directional_grid(
        int(grid_order),
        alpha_factor=_from_cache_key_factor(alpha_factor_key),
        beta_factor=_from_cache_key_factor(beta_factor_key),
    )
    fth_beta, fph_beta, m_of_scalar = _directional_beta_factors(box_order_i, grid)
    return MLFMMDirectionalStructuredTransforms(
        box_order=box_order_i,
        grid=grid,
        fth_beta=fth_beta,
        fph_beta=fph_beta,
        m_of_scalar=m_of_scalar,
    )


def structured_directional_transforms(
    box_order: int,
    *,
    grid_order: int | None = None,
    alpha_factor: float = 1.0,
    beta_factor: float = 1.0,
) -> MLFMMDirectionalStructuredTransforms:
    """Return cached separable directional transforms for one box order."""

    effective_grid_order = int(box_order) if grid_order is None else int(grid_order)
    return _cached_structured_directional_transforms(
        int(box_order),
        effective_grid_order,
        _cache_key_factor(alpha_factor),
        _cache_key_factor(beta_factor),
    )


@cache
def _cached_directional_transforms(
    box_order: int,
    grid_order: int,
    alpha_factor_key: int,
    beta_factor_key: int,
) -> MLFMMDirectionalTransforms:
    box_order_i = int(box_order)
    grid = directional_grid(
        int(grid_order),
        alpha_factor=_from_cache_key_factor(alpha_factor_key),
        beta_factor=_from_cache_key_factor(beta_factor_key),
    )
    ndir = int(grid.directions.shape[0])
    nscl = n_scalar(box_order_i)
    fth = np.zeros((ndir, nscl), dtype=np.complex128)
    fph = np.zeros_like(fth)
    n_alpha = int(grid.alpha.size)
    n_beta = int(grid.beta.size)
    if ndir != n_alpha * n_beta:
        raise ValueError("Directional grid shape is inconsistent with alpha/beta samples.")

    alpha = np.asarray(grid.alpha, dtype=np.float64).reshape(-1)
    fth_beta, fph_beta, m_of_scalar = _directional_beta_factors(box_order_i, grid)
    phase_by_scalar = np.asarray(
        np.exp(1j * alpha[:, None] * m_of_scalar[None, :]),
        dtype=np.complex128,
    )
    fth.reshape(n_alpha, n_beta, nscl)[:, :, :] = phase_by_scalar[:, None, :] * fth_beta[None, :, :]
    fph.reshape(n_alpha, n_beta, nscl)[:, :, :] = phase_by_scalar[:, None, :] * fph_beta[None, :, :]

    return MLFMMDirectionalTransforms(
        box_order=box_order_i,
        grid=grid,
        Fth=fth,
        Fph=fph,
    )


def _phase_by_m(alpha: Array, m_values: Array) -> Array:
    return np.asarray(
        np.exp(
            1j
            * np.asarray(alpha, dtype=np.float64).reshape(-1)[:, None]
            * np.asarray(m_values, dtype=np.float64).reshape(1, -1)
        ),
        dtype=np.complex128,
    )


def directional_transforms(
    box_order: int,
    *,
    grid_order: int | None = None,
    alpha_factor: float = 1.0,
    beta_factor: float = 1.0,
) -> MLFMMDirectionalTransforms:
    """Return cached SVWF <-> sampled-direction transforms for one box order."""

    effective_grid_order = int(box_order) if grid_order is None else int(grid_order)
    return _cached_directional_transforms(
        int(box_order),
        effective_grid_order,
        _cache_key_factor(alpha_factor),
        _cache_key_factor(beta_factor),
    )


def box_outgoing_to_directional_structured(
    transforms: MLFMMDirectionalStructuredTransforms,
    box_state: Array,
) -> tuple[Array, Array]:
    """Emit the two circular channels with separable directional factors."""

    coeffs = np.asarray(box_state, dtype=np.complex128).reshape(-1)
    nscl = int(transforms.fth_beta.shape[1])
    if coeffs.size != 2 * nscl:
        raise ValueError(f"box_state must have length {2 * nscl}, got {coeffs.size}.")
    n_alpha = int(transforms.grid.alpha.size)
    n_beta = int(transforms.grid.beta.size)
    m_values = np.arange(-int(transforms.box_order), int(transforms.box_order) + 1, dtype=np.int32)
    phase = _phase_by_m(transforms.grid.alpha, m_values)
    plus_box = coeffs[:nscl] + coeffs[nscl:]
    minus_box = coeffs[:nscl] - coeffs[nscl:]
    plus = np.zeros((n_alpha, n_beta), dtype=np.complex128)
    minus = np.zeros_like(plus)

    for im, m in enumerate(m_values.tolist()):
        mode_mask = transforms.m_of_scalar == int(m)
        if not np.any(mode_mask):
            continue
        hplus, hminus = _circular_beta_factors(
            transforms.fth_beta[:, mode_mask], transforms.fph_beta[:, mode_mask]
        )
        phase_m = phase[:, im][:, None]
        plus += phase_m * (hplus @ plus_box[mode_mask])[None, :]
        minus += phase_m * (hminus @ minus_box[mode_mask])[None, :]

    reflected = apply_directional_reflection(
        transforms.grid.reflection_permutation, plus.reshape(-1), minus.reshape(-1)
    )
    return reflected[0], reflected[1]


def box_outgoing_to_directional(
    transforms: MLFMMDirectionalTransformData,
    box_state: Array,
) -> tuple[Array, Array]:
    """Map one outgoing box SVWF state to two circular sampled channels."""

    if isinstance(transforms, MLFMMDirectionalStructuredTransforms):
        return box_outgoing_to_directional_structured(transforms, box_state)
    coeffs = np.asarray(box_state, dtype=np.complex128).reshape(-1)
    nscl = transforms.Fth.shape[1]
    if coeffs.size != 2 * nscl:
        raise ValueError(f"box_state must have length {2 * nscl}, got {coeffs.size}.")
    plus_box = coeffs[:nscl] + coeffs[nscl:]
    minus_box = coeffs[:nscl] - coeffs[nscl:]
    # Keep this dense CPU oracle in the independent theta/phi representation.
    # Do not materialize two additional dense direction-by-mode matrices.
    plus = (transforms.Fth @ plus_box + 1j * (transforms.Fph @ plus_box)) * _INV_SQRT_TWO
    minus = (transforms.Fth @ minus_box - 1j * (transforms.Fph @ minus_box)) * _INV_SQRT_TWO
    reflected = apply_directional_reflection(transforms.grid.reflection_permutation, plus, minus)
    return reflected[0], reflected[1]


def directional_to_box_regular_structured(
    transforms: MLFMMDirectionalStructuredTransforms,
    plus: Array,
    minus: Array,
) -> Array:
    """Receive circular channels with the adjoint separable factors."""

    plus_arr, minus_arr = apply_directional_reflection(
        transforms.grid.reflection_permutation,
        np.asarray(plus, dtype=np.complex128).reshape(-1),
        np.asarray(minus, dtype=np.complex128).reshape(-1),
    )
    n_alpha = int(transforms.grid.alpha.size)
    n_beta = int(transforms.grid.beta.size)
    nscl = int(transforms.fth_beta.shape[1])
    plus_grid = plus_arr.reshape(n_alpha, n_beta)
    minus_grid = minus_arr.reshape(n_alpha, n_beta)
    m_values = np.arange(-int(transforms.box_order), int(transforms.box_order) + 1, dtype=np.int32)
    phase_adj = np.conjugate(_phase_by_m(transforms.grid.alpha, m_values))
    top = np.zeros((nscl,), dtype=np.complex128)
    bottom = np.zeros_like(top)

    for im, m in enumerate(m_values.tolist()):
        mode_mask = transforms.m_of_scalar == int(m)
        if not np.any(mode_mask):
            continue
        hplus, hminus = _circular_beta_factors(
            transforms.fth_beta[:, mode_mask], transforms.fph_beta[:, mode_mask]
        )
        phase_m = phase_adj[:, im]
        plus_box = hplus.conj().T @ (phase_m @ plus_grid)
        minus_box = hminus.conj().T @ (phase_m @ minus_grid)
        top[mode_mask] = plus_box + minus_box
        bottom[mode_mask] = plus_box - minus_box

    return np.concatenate((top, bottom)).astype(np.complex128, copy=False)


def directional_to_box_regular(
    transforms: MLFMMDirectionalTransformData,
    plus: Array,
    minus: Array,
) -> Array:
    """Map two circular sampled channels to one regular box SVWF state."""

    if isinstance(transforms, MLFMMDirectionalStructuredTransforms):
        return directional_to_box_regular_structured(transforms, plus, minus)
    plus_arr, minus_arr = apply_directional_reflection(
        transforms.grid.reflection_permutation,
        np.asarray(plus, dtype=np.complex128).reshape(-1),
        np.asarray(minus, dtype=np.complex128).reshape(-1),
    )
    theta_h = transforms.Fth_adj
    phi_h = transforms.Fph_adj
    plus_box = (theta_h @ plus_arr - 1j * (phi_h @ plus_arr)) * _INV_SQRT_TWO
    minus_box = (theta_h @ minus_arr + 1j * (phi_h @ minus_arr)) * _INV_SQRT_TWO
    return np.concatenate((plus_box + minus_box, plus_box - minus_box))


def box_outgoing_to_directional_adjoint(
    transforms: MLFMMDirectionalTransformData,
    first: Array,
    second: Array,
) -> Array:
    """Apply the Hermitian adjoint of ``box_outgoing_to_directional``."""

    return directional_to_box_regular(transforms, first, second)


def directional_to_box_regular_adjoint(
    transforms: MLFMMDirectionalTransformData,
    box_state: Array,
) -> tuple[Array, Array]:
    """Apply the Hermitian adjoint of ``directional_to_box_regular``.

    ``directional_to_box_regular`` is assembled from the outgoing directional
    evaluations and the canonical electric/magnetic polarization identities.
    Its adjoint is the same circular-channel emission as the outgoing map.
    """

    coeffs = np.asarray(box_state, dtype=np.complex128).reshape(-1)
    nscl = n_scalar(int(transforms.box_order))
    if coeffs.size != 2 * nscl:
        raise ValueError(f"box_state must have length {2 * nscl}, got {coeffs.size}.")
    return box_outgoing_to_directional(transforms, coeffs)


def _build_directional_interpolation_factors(
    *,
    source_alpha: Array,
    source_beta: Array,
    target_alpha: Array,
    target_beta: Array,
    stencil_half_width: int = _DEFAULT_MLFMM_INTERPOLATION_HALF_WIDTH,
) -> tuple[scipy.sparse.csr_matrix, ...]:
    """Build separable theta and phi interpolation maps."""

    alpha_src = np.asarray(source_alpha, dtype=float).reshape(-1)
    beta_src = np.asarray(source_beta, dtype=float).reshape(-1)
    alpha_dst = np.asarray(target_alpha, dtype=float).reshape(-1)
    beta_dst = np.asarray(target_beta, dtype=float).reshape(-1)
    n_alpha_src = int(alpha_src.size)
    n_beta_src = int(beta_src.size)
    n_alpha_dst = int(alpha_dst.size)
    n_beta_dst = int(beta_dst.size)
    source_size = n_alpha_src * n_beta_src
    target_size = n_alpha_dst * n_beta_dst

    p = operator.index(stencil_half_width)
    if p < 1:
        raise ValueError("stencil_half_width must be positive.")

    if (
        n_alpha_src == n_alpha_dst
        and n_beta_src == n_beta_dst
        and np.array_equal(alpha_src, alpha_dst)
        and np.array_equal(beta_src, beta_dst)
    ):
        rows = np.arange(target_size, dtype=np.int64)
        return (
            scipy.sparse.csr_matrix(
                (np.ones((target_size,), dtype=np.float64), (rows, rows)),
                shape=(target_size, source_size),
            ),
        )

    if p > n_beta_src or 2 * p > n_alpha_src:
        raise ValueError(
            "stencil_half_width must fit the source angular grid "
            f"(got {p}, n_beta={n_beta_src}, n_alpha={n_alpha_src})."
        )
    half_turn = n_alpha_src // 2
    if 2 * half_turn != n_alpha_src:
        raise ValueError("Directional alpha grid size must be even for half-turn index shifts.")

    theta_ext = np.concatenate((beta_src + np.pi, beta_src, beta_src - np.pi), dtype=float)
    phi_ext = np.concatenate(
        (alpha_src - 2.0 * np.pi, alpha_src, alpha_src + 2.0 * np.pi), dtype=float
    )

    theta_rows: list[int] = []
    theta_cols: list[int] = []
    theta_data: list[float] = []
    for ia_src in range(n_alpha_src):
        phi_1b = ia_src + 1
        for ib_tgt in range(n_beta_dst):
            theta_target = float(beta_dst[ib_tgt])
            tt = n_beta_src + 1
            for t in range(1, n_beta_src + 1):
                if theta_target > float(beta_src[t - 1]):
                    tt = t
                    break
            t = tt - 1
            row = ia_src * n_beta_dst + ib_tgt
            i_min = t - p + 1
            i_max = t + p
            for i1 in range(i_min, i_max + 1):
                weight = 1.0
                x_i1 = float(theta_ext[(i1 + n_beta_src) - 1])
                for i2 in range(i_min, i_max + 1):
                    if i2 == i1:
                        continue
                    x_i2 = float(theta_ext[(i2 + n_beta_src) - 1])
                    weight *= (theta_target - x_i2) / (x_i1 - x_i2)
                theta_index = i1
                phi_index = phi_1b
                sign = 1.0
                if theta_index > n_beta_src:
                    theta_index = 2 * n_beta_src - theta_index + 1
                    phi_index += half_turn
                    if phi_index > n_alpha_src:
                        phi_index -= n_alpha_src
                    sign = -1.0
                if theta_index < 1:
                    theta_index = 1 - theta_index
                    phi_index += half_turn
                    if phi_index > n_alpha_src:
                        phi_index -= n_alpha_src
                    sign = -1.0
                col = (phi_index - 1) * n_beta_src + (theta_index - 1)
                theta_rows.append(int(row))
                theta_cols.append(int(col))
                theta_data.append(float(sign * weight))

    theta_matrix = scipy.sparse.coo_matrix(
        (
            np.asarray(theta_data, dtype=np.float64),
            (np.asarray(theta_rows, dtype=np.int64), np.asarray(theta_cols, dtype=np.int64)),
        ),
        shape=(n_alpha_src * n_beta_dst, n_alpha_src * n_beta_src),
    ).tocsr()
    theta_matrix.sum_duplicates()
    theta_matrix.eliminate_zeros()

    phi_rows: list[int] = []
    phi_cols: list[int] = []
    phi_data: list[float] = []
    for ia_tgt in range(n_alpha_dst):
        phi_target = float(alpha_dst[ia_tgt])
        ss = n_alpha_src + 1
        for s in range(1, n_alpha_src + 1):
            if phi_target < float(alpha_src[s - 1]):
                ss = s
                break
        s = ss - 1
        i_min = s - p + 1
        i_max = s + p
        weights: list[tuple[int, float]] = []
        for i1 in range(i_min, i_max + 1):
            weight = 1.0
            x_i1 = float(phi_ext[(i1 + n_alpha_src) - 1])
            for i2 in range(i_min, i_max + 1):
                if i2 == i1:
                    continue
                x_i2 = float(phi_ext[(i2 + n_alpha_src) - 1])
                weight *= (phi_target - x_i2) / (x_i1 - x_i2)
            phi_index = i1
            if phi_index > n_alpha_src:
                phi_index -= n_alpha_src
            if phi_index < 1:
                phi_index += n_alpha_src
            weights.append((int(phi_index - 1), float(weight)))
        for ib_tgt in range(n_beta_dst):
            row = ia_tgt * n_beta_dst + ib_tgt
            for ia_src, weight in weights:
                col = ia_src * n_beta_dst + ib_tgt
                phi_rows.append(int(row))
                phi_cols.append(int(col))
                phi_data.append(float(weight))

    phi_matrix = scipy.sparse.coo_matrix(
        (
            np.asarray(phi_data, dtype=np.float64),
            (np.asarray(phi_rows, dtype=np.int64), np.asarray(phi_cols, dtype=np.int64)),
        ),
        shape=(n_alpha_dst * n_beta_dst, n_alpha_src * n_beta_dst),
    ).tocsr()
    phi_matrix.sum_duplicates()
    phi_matrix.eliminate_zeros()

    return theta_matrix, phi_matrix


def _interpolation_product(
    factors: tuple[scipy.sparse.csr_matrix, ...],
) -> scipy.sparse.csr_matrix:
    if len(factors) == 1:
        return factors[0]
    matrix = (factors[1] @ factors[0]).tocsr()
    matrix.sum_duplicates()
    return cast(scipy.sparse.csr_matrix, matrix)


def _build_sparse_directional_interpolation(
    *,
    source_alpha: Array,
    source_beta: Array,
    target_alpha: Array,
    target_beta: Array,
    stencil_half_width: int = _DEFAULT_MLFMM_INTERPOLATION_HALF_WIDTH,
) -> scipy.sparse.csr_matrix:
    """Assemble the full sparse map for reference comparisons."""
    return _interpolation_product(
        _build_directional_interpolation_factors(
            source_alpha=source_alpha,
            source_beta=source_beta,
            target_alpha=target_alpha,
            target_beta=target_beta,
            stencil_half_width=stencil_half_width,
        )
    )


@cache
def _cached_directional_interpolation(
    source_order: int,
    target_order: int,
    alpha_factor_key: int,
    beta_factor_key: int,
    stencil_half_width: int,
) -> MLFMMDirectionalInterpolation:
    source_grid = directional_grid(
        int(source_order),
        alpha_factor=_from_cache_key_factor(alpha_factor_key),
        beta_factor=_from_cache_key_factor(beta_factor_key),
    )
    target_grid = directional_grid(
        int(target_order),
        alpha_factor=_from_cache_key_factor(alpha_factor_key),
        beta_factor=_from_cache_key_factor(beta_factor_key),
    )
    factors = _build_directional_interpolation_factors(
        source_alpha=source_grid.alpha,
        source_beta=source_grid.beta,
        target_alpha=target_grid.alpha,
        target_beta=target_grid.beta,
        stencil_half_width=stencil_half_width,
    )
    return MLFMMDirectionalInterpolation(
        source_order=int(source_order),
        target_order=int(target_order),
        factors=factors,
    )


def directional_interpolation(
    source_order: int,
    target_order: int,
    *,
    alpha_factor: float = 1.0,
    beta_factor: float = 1.0,
    stencil_half_width: int = _DEFAULT_MLFMM_INTERPOLATION_HALF_WIDTH,
) -> MLFMMDirectionalInterpolation:
    """Return a cached interpolation operator between two directional grids.

    Each angular coordinate uses ``2 * stencil_half_width`` local nodes.
    This controls resampling independently of the expansion/translator order.
    The default uses eight nodes per angular coordinate.
    """

    return _cached_directional_interpolation(
        int(source_order),
        int(target_order),
        _cache_key_factor(alpha_factor),
        _cache_key_factor(beta_factor),
        operator.index(stencil_half_width),
    )


def directional_anterpolation(
    source_order: int,
    target_order: int,
    *,
    alpha_factor: float = 1.0,
    beta_factor: float = 1.0,
    stencil_half_width: int = _DEFAULT_MLFMM_INTERPOLATION_HALF_WIDTH,
) -> MLFMMDirectionalInterpolation:
    """Return the transpose back-projection paired with `directional_interpolation`."""

    interpolation = directional_interpolation(
        source_order,
        target_order,
        alpha_factor=alpha_factor,
        beta_factor=beta_factor,
        stencil_half_width=stencil_half_width,
    )
    return MLFMMDirectionalInterpolation(
        source_order=int(target_order),
        target_order=int(source_order),
        factors=tuple(factor.T.tocsr() for factor in reversed(interpolation.factors)),
    )


__all__ = [
    "MLFMMDirectionalGrid",
    "MLFMMDirectionalInterpolation",
    "MLFMMDirectionalStructuredTransforms",
    "MLFMMDirectionalTransformData",
    "MLFMMDirectionalTransforms",
    "apply_directional_reflection",
    "box_outgoing_to_directional",
    "box_outgoing_to_directional_adjoint",
    "box_outgoing_to_directional_structured",
    "directional_anterpolation",
    "directional_grid",
    "directional_interpolation",
    "directional_to_box_regular",
    "directional_to_box_regular_adjoint",
    "directional_to_box_regular_structured",
    "directional_transforms",
    "structured_directional_transforms",
]
