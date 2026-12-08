"""Directional sampled-basis helpers for pyceles MLFMM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache, cached_property

import numpy as np

from pyceles.core.indexing import n_scalar, scalar_index
from pyceles.core.spherical import legendre_normalized_trigon

from .mlfmm_transfer import (
    DirectionalTransfer,
    build_directional_transfer,
)

Array = np.ndarray

# Sampled transport uses circular channels c+ = (u + i*v)/sqrt(2) and
# c- = (u - i*v)/sqrt(2), where u = Fth*a + i*Fph*b and
# v = Fph*a - i*Fth*b. This unitary, direction-independent change of basis
# commutes with all channel-independent transfers, translations and reflection.
# With H+/- = (Fth +/- i*Fph)/sqrt(2), emission is simply
# c+ = H+*(a+b), c- = H-*(a-b); reception is its Hermitian adjoint.
_SAMPLED_DIRECTIONAL_CHANNELS = 2
_INV_SQRT_TWO = math.sqrt(0.5)


@dataclass(frozen=True)
class DirectionalGridShape:
    """Angular-grid dimensions without retaining its host sample arrays."""

    order: int
    n_alpha: int
    n_beta: int

    def __post_init__(self) -> None:
        if self.n_alpha <= 0 or self.n_beta <= 0:
            raise ValueError("Directional grid dimensions must be positive.")

    @property
    def n_directions(self) -> int:
        return self.n_alpha * self.n_beta

    @classmethod
    def from_grid(cls, grid: MLFMMDirectionalGrid) -> DirectionalGridShape:
        return cls(int(grid.order), int(grid.alpha.size), int(grid.beta.size))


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
"""Canonical dense or separable SVWF transform on a sampled angular grid."""


def _cache_key_factor(value: float) -> int:
    return round(float(value) * 1_000_000)


def _from_cache_key_factor(value: int) -> float:
    return float(value) / 1_000_000.0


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


@cache
def sampled_particle_basis(
    particle_order: int, grid_order: int
) -> tuple[MLFMMDirectionalGrid, Array]:
    """Return shared canonical particle radiation patterns on an angular grid."""
    if grid_order < particle_order:
        raise ValueError("The angular grid must support the requested particle order.")
    transforms = structured_directional_transforms(particle_order, grid_order=grid_order)
    grid = transforms.grid
    nscl = transforms.fth_beta.shape[1]
    n_alpha, n_beta = grid.alpha.size, grid.beta.size
    basis = np.empty((2, len(grid.directions), 2 * nscl), dtype=np.complex128)
    samples = basis.reshape(2, n_alpha, n_beta, 2 * nscl)
    phase = _phase_by_m(grid.alpha, transforms.m_of_scalar)[:, None, :]
    hplus, hminus = _circular_beta_factors(transforms.fth_beta, transforms.fph_beta)
    # Reflection changes only beta; apply it to the compact factors before
    # filling the final radiation patterns. The two coefficient families emit
    # the same c+ pattern and opposite c- patterns.
    beta_permutation = grid.reflection_permutation.reshape(n_alpha, n_beta)[0]
    np.multiply(phase, hplus[beta_permutation][None, :, :], out=samples[0, :, :, :nscl])
    samples[0, :, :, nscl:] = samples[0, :, :, :nscl]
    np.multiply(phase, hminus[beta_permutation][None, :, :], out=samples[1, :, :, :nscl])
    np.negative(samples[1, :, :, :nscl], out=samples[1, :, :, nscl:])
    basis.flags.writeable = False
    return grid, basis


_PARTICLE_DIRECTION_WORK_BYTES = 16 * 1024 * 1024


def emit_particle_directions(
    coefficients: Array, deltas: Array, basis: Array, directions: Array, *, k: complex
) -> Array:
    """Aggregate particle radiation patterns about a common leaf centre.

    Displacements are leaf centre minus particle position. The final axis of
    ``coefficients`` indexes independent right-hand sides. Phase staging is
    tiled, so a large leaf does not require a particle-by-direction cache.
    """
    states = np.asarray(coefficients, dtype=np.complex128)
    offsets = np.asarray(deltas, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.complex128)
    ndir, nrhs = directions.shape[0], states.shape[-1]
    result = np.zeros((2, ndir, nrhs), dtype=np.complex128)
    chunk = max(1, _PARTICLE_DIRECTION_WORK_BYTES // max(1, 16 * ndir * (1 + 2 * nrhs)))
    for start in range(0, len(states), chunk):
        stop = min(start + chunk, len(states))
        phase = np.exp(1j * k * (offsets[start:stop] @ directions.T))
        patterns = np.einsum("cdm,pmr->pcdr", basis, states[start:stop], optimize=True)
        result += np.einsum("pd,pcdr->cdr", phase, patterns)
    return result


def receive_particle_directions(
    incoming: Array, deltas: Array, rows: Array, basis: Array, directions: Array, *, k: complex
) -> Array:
    """Apply the emission adjoint; use conjugated k for physical reception.

    Each query row owns its result, including repeated incoming leaf rows.
    Phase and gathered-channel temporaries are bounded independently of the
    total number of queried particles.
    """
    values = np.asarray(incoming, dtype=np.complex128)
    offsets = np.asarray(deltas, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.int64)
    directions = np.asarray(directions, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.complex128)
    ndir, nrhs = directions.shape[0], values.shape[-1]
    result = np.empty((len(rows), basis.shape[-1], nrhs), dtype=np.complex128)
    chunk = max(1, _PARTICLE_DIRECTION_WORK_BYTES // max(1, 16 * ndir * (1 + 2 * nrhs)))
    for start in range(0, len(rows), chunk):
        stop = min(start + chunk, len(rows))
        phase = np.exp(-1j * np.conj(k) * (offsets[start:stop] @ directions.T))
        weighted = values[rows[start:stop]]
        weighted *= phase[:, None, :, None]
        # E.H z = conjugate(E.T conjugate(z)). Conjugate only this owned
        # query tile, instead of copying the shared radiation basis per leaf.
        np.conjugate(weighted, out=weighted)
        np.einsum("cdm,qcdr->qmr", basis, weighted, out=result[start:stop], optimize=True)
        np.conjugate(result[start:stop], out=result[start:stop])
    return result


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


@cache
def _cached_directional_transfer(
    source_order: int,
    target_order: int,
    alpha_factor_key: int,
    beta_factor_key: int,
) -> DirectionalTransfer:
    source = directional_grid(
        source_order,
        alpha_factor=_from_cache_key_factor(alpha_factor_key),
        beta_factor=_from_cache_key_factor(beta_factor_key),
    )
    target = directional_grid(
        target_order,
        alpha_factor=_from_cache_key_factor(alpha_factor_key),
        beta_factor=_from_cache_key_factor(beta_factor_key),
    )
    return build_directional_transfer(source, target)


def directional_transfer(
    source_order: int,
    target_order: int,
    *,
    alpha_factor: float = 1.0,
    beta_factor: float = 1.0,
) -> DirectionalTransfer:
    """Resample physical directional channels with Fourier/polar parity maps.

    Angular-grid refinement controls the resolved spectrum. Physical beta
    reflections are absorbed into the polar factors.
    """
    return _cached_directional_transfer(
        int(source_order),
        int(target_order),
        _cache_key_factor(alpha_factor),
        _cache_key_factor(beta_factor),
    )


def clear_caches() -> None:
    """Release cached canonical grids, spectral factors and particle bases."""
    sampled_particle_basis.cache_clear()
    _cached_directional_transfer.cache_clear()
    _cached_directional_transforms.cache_clear()
    _cached_structured_directional_transforms.cache_clear()
    _cached_directional_grid.cache_clear()


__all__ = [
    "DirectionalGridShape",
    "MLFMMDirectionalGrid",
    "MLFMMDirectionalStructuredTransforms",
    "MLFMMDirectionalTransformData",
    "MLFMMDirectionalTransforms",
    "apply_directional_reflection",
    "box_outgoing_to_directional",
    "box_outgoing_to_directional_adjoint",
    "box_outgoing_to_directional_structured",
    "clear_caches",
    "directional_grid",
    "directional_to_box_regular",
    "directional_to_box_regular_adjoint",
    "directional_to_box_regular_structured",
    "directional_transfer",
    "directional_transforms",
    "emit_particle_directions",
    "receive_particle_directions",
    "sampled_particle_basis",
    "structured_directional_transforms",
]
