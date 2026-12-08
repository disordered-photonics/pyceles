"""Spectral transfer between sampled MLFMM angular grids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .mlfmm_directional import MLFMMDirectionalGrid


@dataclass(frozen=True)
class DirectionalTransfer:
    """Real parity-separated factors for a directional grid transfer."""

    azimuth_symmetric: np.ndarray
    azimuth_antisymmetric: np.ndarray
    polar_cosine: np.ndarray
    polar_sine: np.ndarray
    polar_first: bool = True

    @property
    def nbytes(self) -> int:
        return sum(
            factor.nbytes
            for factor in (
                self.azimuth_symmetric,
                self.azimuth_antisymmetric,
                self.polar_cosine,
                self.polar_sine,
            )
        )

    def transpose(self) -> DirectionalTransfer:
        """Return the algebraic transpose, sharing the underlying factors."""
        return DirectionalTransfer(
            self.azimuth_symmetric.T,
            self.azimuth_antisymmetric.T,
            self.polar_cosine.T,
            self.polar_sine.T,
            not self.polar_first,
        )

    def to_dense(self) -> np.ndarray:
        """Materialize the map for small reference checks."""
        size = 2 * self.azimuth_symmetric.shape[1] * self.polar_cosine.shape[1]
        return apply_directional_transfer(np.eye(size), self)


def _barycentric_row(nodes: np.ndarray, weights: np.ndarray, target: float) -> np.ndarray:
    delta = target - nodes
    coincides = delta == 0
    if np.any(coincides):
        return np.asarray(coincides, dtype=np.float64)
    row = weights / delta
    return np.asarray(row / np.sum(row))


def build_directional_transfer(
    source: MLFMMDirectionalGrid, target: MLFMMDirectionalGrid
) -> DirectionalTransfer:
    """Construct Fourier and polar factors in the grids' physical ordering."""
    if (
        source.order == target.order
        and np.array_equal(source.alpha, target.alpha)
        and np.array_equal(source.beta, target.beta)
    ):
        azimuth_symmetric = np.eye(len(source.alpha) // 2)
        azimuth_antisymmetric = np.eye(len(source.alpha) // 2)
        cosine = np.eye(len(source.beta))
        sine = np.eye(len(source.beta))
    else:
        source_cos = np.cos(source.beta)
        source_sin = np.sin(source.beta)
        weights = (-1.0) ** np.arange(len(source_cos)) * source_sin * np.sqrt(source.beta_weights)
        cosine = np.stack([_barycentric_row(source_cos, weights, x) for x in np.cos(target.beta)])
        sine = np.sin(target.beta)[:, None] * cosine / source_sin[None, :]
        source_perm = source.reflection_permutation[: len(source.beta)]
        target_perm = target.reflection_permutation[: len(target.beta)]
        indices = np.ix_(target_perm, np.argsort(source_perm))
        cosine, sine = cosine[indices], sine[indices]
        delta = (target.alpha[: len(target.alpha) // 2, None] - source.alpha + np.pi) % (
            2 * np.pi
        ) - np.pi
        half = delta / 2
        azimuth = np.sinc(len(source.alpha) * half / np.pi) * np.cos(half) / np.sinc(half / np.pi)
        first, opposite = np.split(azimuth, 2, axis=1)
        azimuth_symmetric, azimuth_antisymmetric = first + opposite, first - opposite
    for factor in (azimuth_symmetric, azimuth_antisymmetric, cosine, sine):
        factor.flags.writeable = False
    return DirectionalTransfer(azimuth_symmetric, azimuth_antisymmetric, cosine, sine)


def apply_directional_transfer(values: np.ndarray, transfer: DirectionalTransfer) -> np.ndarray:
    """Apply factors to arrays ending in (direction, RHS)."""
    values = np.asarray(values, dtype=np.complex128)
    n_alpha = transfer.azimuth_symmetric.shape[1]
    n_beta = transfer.polar_cosine.shape[1]
    if values.ndim < 2 or values.shape[-2] != 2 * n_alpha * n_beta:
        raise ValueError("Directional input does not match the source angular grid.")
    view = values.reshape(*values.shape[:-2], 2 * n_alpha, n_beta, values.shape[-1])
    first, opposite = np.split(view, 2, axis=-3)

    def along_axis(array: np.ndarray, matrix: np.ndarray, axis: int) -> np.ndarray:
        rows = np.swapaxes(array, axis, -1)
        mapped = rows.reshape(-1, rows.shape[-1]) @ matrix.T
        return np.swapaxes(mapped.reshape(*rows.shape[:-1], matrix.shape[0]), axis, -1)

    def contract(array: np.ndarray, polar: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
        # The parity sum/difference is owned; scale it without a second copy.
        array *= 0.5
        if transfer.polar_first:
            return along_axis(along_axis(array, polar, -2), azimuth, -3)
        return along_axis(along_axis(array, azimuth, -3), polar, -2)

    symmetric = contract(first + opposite, transfer.polar_sine, transfer.azimuth_symmetric)
    antisymmetric = contract(
        first - opposite, transfer.polar_cosine, transfer.azimuth_antisymmetric
    )
    out_alpha = 2 * transfer.azimuth_symmetric.shape[0]
    out_beta = transfer.polar_cosine.shape[0]
    result = np.empty(
        (*values.shape[:-2], out_alpha, out_beta, values.shape[-1]), dtype=symmetric.dtype
    )
    first_out, opposite_out = np.split(result, 2, axis=-3)
    np.add(symmetric, antisymmetric, out=first_out)
    np.subtract(symmetric, antisymmetric, out=opposite_out)
    return result.reshape(*values.shape[:-2], out_alpha * out_beta, values.shape[-1])
