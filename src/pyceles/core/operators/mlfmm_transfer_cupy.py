"""CuPy execution of the MLFMM spectral angular transfer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .mlfmm_transfer import DirectionalTransfer


@dataclass(frozen=True)
class CuPyDirectionalTransfer:
    """Device factors shared by paired forward and transpose maps."""

    azimuth_symmetric: Any
    azimuth_antisymmetric: Any
    polar_cosine: Any
    polar_sine: Any
    polar_first: bool = True

    @property
    def source_size(self) -> int:
        return 2 * int(self.azimuth_symmetric.shape[1]) * int(self.polar_cosine.shape[1])

    @property
    def target_size(self) -> int:
        return 2 * int(self.azimuth_symmetric.shape[0]) * int(self.polar_cosine.shape[0])

    @property
    def scratch_size(self) -> int:
        """Conservative per-channel scratch allowance, in complex samples.

        This covers parity arrays, packed contractions and both output parities.
        The traversal accounts separately for its source and destination states.
        """
        a_out, a_in = self.azimuth_symmetric.shape
        b_out, b_in = self.polar_cosine.shape
        intermediate = a_in * b_out if self.polar_first else a_out * b_in
        return int(2 * self.source_size + 2 * self.target_size + 4 * intermediate)

    @property
    def nbytes(self) -> int:
        return int(
            sum(
                factor.nbytes
                for factor in (
                    self.azimuth_symmetric,
                    self.azimuth_antisymmetric,
                    self.polar_cosine,
                    self.polar_sine,
                )
            )
        )

    def transpose(self) -> CuPyDirectionalTransfer:
        return CuPyDirectionalTransfer(
            self.azimuth_symmetric.T,
            self.azimuth_antisymmetric.T,
            self.polar_cosine.T,
            self.polar_sine.T,
            not self.polar_first,
        )


def upload_directional_transfer(
    transfer: DirectionalTransfer, *, cupy: Any
) -> CuPyDirectionalTransfer:
    """Upload each canonical host factor once."""
    factors = tuple(
        cupy.asarray(factor, dtype=cupy.float64, order="C")
        for factor in (
            transfer.azimuth_symmetric,
            transfer.azimuth_antisymmetric,
            transfer.polar_cosine,
            transfer.polar_sine,
        )
    )
    return CuPyDirectionalTransfer(
        factors[0], factors[1], factors[2], factors[3], transfer.polar_first
    )


def apply_directional_transfer(values: Any, transfer: CuPyDirectionalTransfer, *, cupy: Any) -> Any:
    """Apply a transfer to device arrays ending in (direction, RHS)."""
    values = cupy.asarray(values, dtype=cupy.complex128)
    n_alpha = transfer.azimuth_symmetric.shape[1]
    n_beta = transfer.polar_cosine.shape[1]
    if values.ndim < 2 or values.shape[-2] != transfer.source_size:
        raise ValueError("Directional input does not match the source angular grid.")
    view = values.reshape(*values.shape[:-2], 2 * n_alpha, n_beta, values.shape[-1])
    first, opposite = cupy.split(view, 2, axis=-3)

    def along_axis(array: Any, matrix: Any, axis: int) -> Any:
        rows = array.swapaxes(axis, -1)
        mapped = rows.reshape(-1, rows.shape[-1]) @ matrix.T
        return mapped.reshape(*rows.shape[:-1], matrix.shape[0]).swapaxes(axis, -1)

    def contract(array: Any, polar: Any, azimuth: Any) -> Any:
        if transfer.polar_first:
            return along_axis(along_axis(array, polar, -2), azimuth, -3)
        return along_axis(along_axis(array, azimuth, -3), polar, -2)

    symmetric = first + opposite
    symmetric *= 0.5
    symmetric = contract(symmetric, transfer.polar_sine, transfer.azimuth_symmetric)
    antisymmetric = first - opposite
    antisymmetric *= 0.5
    antisymmetric = contract(antisymmetric, transfer.polar_cosine, transfer.azimuth_antisymmetric)
    out_alpha = 2 * transfer.azimuth_symmetric.shape[0]
    out_beta = transfer.polar_cosine.shape[0]
    result = cupy.empty(
        (*values.shape[:-2], out_alpha, out_beta, values.shape[-1]), dtype=values.dtype
    )
    first_out, opposite_out = cupy.split(result, 2, axis=-3)
    cupy.add(symmetric, antisymmetric, out=first_out)
    cupy.subtract(symmetric, antisymmetric, out=opposite_out)
    return result.reshape(*values.shape[:-2], out_alpha * out_beta, values.shape[-1])
