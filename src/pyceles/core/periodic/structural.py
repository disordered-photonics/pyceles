"""Structural lattice sums for periodic SVWF coupling."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import isqrt
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from pyceles._arrays import expose_read_only_view
from pyceles.core.indexing import iter_modes, n_modes
from pyceles.core.lattice import RectangularLattice2D, canonical_cell_points
from pyceles.core.radial import passive_wavenumber, sph_hankel1
from pyceles.core.spherical import legendre_normalized_trigon_scalar
from pyceles.core.translation import _rectangular_translation_entries

Array = np.ndarray


def _nonzero_structural_entries(
    ab5: Array, m_out: Array, m_in: Array
) -> tuple[Array, Array, Array, Array]:
    """Select valid angular couplings in output/input/degree order.

    Both square coupling and rectangular reception use the same channel rule.
    No tensor with an additional full azimuthal axis is materialized.
    """
    rows, cols, degrees = np.nonzero(ab5)
    orders = m_in[cols] - m_out[rows]
    valid = np.abs(orders) <= degrees
    rows, cols, degrees, orders = (v[valid] for v in (rows, cols, degrees, orders))
    return rows, cols, degrees * degrees + degrees + orders, ab5[rows, cols, degrees]


@cache
def structural_channel_indices(order: int) -> tuple[Array, Array]:
    """Dense-table indices for degree-major valid (p, m) channels."""
    degrees = np.repeat(np.arange(order + 1, dtype=np.int32), 2 * np.arange(order + 1) + 1)
    orders = np.concatenate([np.arange(-p, p + 1, dtype=np.int32) for p in range(order + 1)])
    return expose_read_only_view(degrees), expose_read_only_view(orders + order)


def _projection_data(
    *,
    n_out: int,
    order: int,
    rows: Array,
    columns: Array,
    channels: Array,
    values: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """Arrange nonzero entries as (channel, output mode) by input-mode CSR."""
    degrees, orders = structural_channel_indices(order)
    projection_rows = channels * n_out + rows
    permutation = np.argsort(projection_rows, kind="stable")
    counts = np.bincount(projection_rows, minlength=len(degrees) * n_out)
    indptr = np.empty(len(counts) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return (
        degrees,
        orders,
        expose_read_only_view(indptr),
        expose_read_only_view(columns[permutation].astype(np.int32)),
        expose_read_only_view(values[permutation]),
    )


@cache
def rectangular_projection_data(
    lmax_out: int, lmax_in: int
) -> tuple[Array, Array, Array, Array, Array]:
    """Return channel indices and CSR data for outgoing source projection.

    The sparse matrix has shape ``(channels * n_modes(lmax_out), n_modes(lmax_in))``.
    Multiplying it by one source vector, then reshaping to ``(channels, output_modes)``,
    leaves only a dense structural-sum contraction per receiving point. Use
    the nonzero SVWF coefficients of the actual source and receiving bases.
    """
    if min(lmax_out, lmax_in) < 1:
        raise ValueError("Translation orders must be positive")
    dst, src, p, m, values = _rectangular_translation_entries(lmax_out, lmax_in)
    return _projection_data(
        n_out=n_modes(lmax_out),
        order=lmax_out + lmax_in,
        rows=dst,
        columns=src,
        channels=p * p + p + m,
        values=values,
    )


def square_projection_data(
    *, lmax: int, ab5: Array, dtype: npt.DTypeLike
) -> tuple[Array, Array, Array, Array, Array]:
    """Use the explicitly supplied square coefficients for the same CSR map."""
    nm, order = n_modes(lmax), 2 * lmax
    angular = np.asarray(ab5, dtype=dtype)
    if angular.shape != (nm, nm, order + 1):
        raise ValueError(f"`ab5` must have shape {(nm, nm, order + 1)}. Got {angular.shape}.")
    modes = np.asarray([m for _, _, m, _ in iter_modes(lmax)])
    rows, columns, channels, values = _nonzero_structural_entries(angular, modes, modes)
    return _projection_data(
        n_out=nm,
        order=order,
        rows=rows,
        columns=columns,
        channels=channels,
        values=values,
    )


def clear_caches() -> None:
    """Release process-global rectangular translation contractions."""
    rectangular_projection_data.cache_clear()
    structural_channel_indices.cache_clear()


def free_space_structural_sums(
    *,
    max_degree: int,
    k: complex,
    displacement: Array,
    dtype: npt.DTypeLike = np.complex128,
) -> Array:
    """Return scalar outgoing-wave structural constants for one displacement.

    This is the nonperiodic primitive shared by direct lattice validation and
    periodic Ewald preparation.  The table follows the same pyceles
    normalization and centered-order layout as the periodic Ewald routines,
    but its maximum spherical degree is explicit rather than inferred from a
    particle ``lmax``.
    """

    degree_max = int(max_degree)
    if degree_max < 0:
        raise ValueError(f"`max_degree` must be >= 0. Got {max_degree!r}.")
    out_dtype = np.dtype(dtype)
    wave_number = passive_wavenumber(k)
    rvec = np.asarray(displacement, dtype=float).reshape(3)
    radius = float(np.linalg.norm(rvec))
    if radius == 0.0:
        raise ValueError("A free-space structural sum is singular at zero displacement.")

    offset = degree_max
    ct = float(rvec[2] / radius)
    st = float(np.hypot(rvec[0], rvec[1]) / radius)
    phi = float(np.arctan2(rvec[1], rvec[0]))
    hankel = np.asarray(
        sph_hankel1(np.arange(degree_max + 1), wave_number * radius), dtype=np.complex128
    ).reshape(degree_max + 1)
    plm = legendre_normalized_trigon_scalar(ct, st, degree_max)
    orders = np.arange(-degree_max, degree_max + 1, dtype=np.int32)
    azimuthal_phase = np.exp(1j * phi * orders)
    sums = np.zeros((degree_max + 1, 2 * degree_max + 1), dtype=np.complex128)
    for degree in range(degree_max + 1):
        order_slice = slice(offset - degree, offset + degree + 1)
        abs_orders = np.abs(orders[order_slice])
        sums[degree, order_slice] = (
            hankel[degree] * plm[degree, abs_orders] * azimuthal_phase[order_slice]
        )
    return np.asarray(sums, dtype=out_dtype)


def _validated_window(window: int) -> int:
    value = int(window)
    if value < 0:
        raise ValueError(f"`directsum_window` must be >= 0. Got {window!r}.")
    return value


def direct_structural_sums_2d(
    *,
    lmax: int,
    k: complex,
    destination: Array,
    source: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    window: int,
    exclude_zero_shift: bool = False,
    dtype: npt.DTypeLike = np.complex128,
    structural_order: int | None = None,
) -> Array:
    """Evaluate finite-window scalar lattice sums for SVWF block assembly.

    The returned table stores outgoing spherical Hankel angular sums
    `h_l^(1)(k r) P_l^|m|(cos theta) exp(i m phi)` over Bloch-shifted
    lattice images. It is the direct, validation-oriented counterpart of the
    accelerated structural constants used by a periodic Ewald coupling.
    """
    out_dtype = np.dtype(dtype)
    order = 2 * int(lmax) if structural_order is None else int(structural_order)
    if not 0 <= order <= 2 * int(lmax):
        raise ValueError("structural_order must lie between zero and 2*lmax")
    sums = np.zeros((order + 1, 2 * order + 1), dtype=np.complex128)
    wave_number = passive_wavenumber(k)
    dst = np.asarray(destination, dtype=float).reshape(3)
    src = np.asarray(source, dtype=float).reshape(3)
    canonical, shifts = canonical_cell_points(np.stack((dst, src)), ax=lattice.ax, ay=lattice.ay)
    dst, src = canonical
    kp = np.asarray(k_parallel, dtype=float).reshape(2)
    nwin = _validated_window(window)

    for p in range(-nwin, nwin + 1):
        for q in range(-nwin, nwin + 1):
            if exclude_zero_shift and p == 0 and q == 0:
                continue
            shift = lattice.lattice_vector(p, q)
            rvec = dst - src - shift
            r = float(np.linalg.norm(rvec))
            if r == 0.0:
                continue

            bloch_phase = complex(np.exp(1j * float(np.dot(kp, shift[:2]))))
            sums += bloch_phase * free_space_structural_sums(
                max_degree=order,
                k=wave_number,
                displacement=rvec,
                dtype=np.complex128,
            )

    sums *= np.exp(1j * ((shifts[0, :2] - shifts[1, :2]) @ kp))
    return np.asarray(sums, dtype=out_dtype)


def sparse_translation_contraction(
    *,
    lmax: int,
    ab5: Array,
    dtype: npt.DTypeLike | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Return output-mode CSR data for the SVWF structural contraction.

    The compact periodic structural cache stores valid ``(p, m)`` channels in
    degree-major order.  For a mode pair only ``m = m_src - m_dst`` contributes,
    so the compact channel index is ``p**2 + p + m``.  Constructing this sparse
    map directly avoids ever materializing the dense ``(Nm, Nm, P, M)`` tensor
    merely to discard its structural zeros.
    """
    lmax_i = int(lmax)
    nm = n_modes(lmax_i)
    order = 2 * lmax_i
    ab5_arr = np.asarray(ab5)
    expected_ab5_shape = (nm, nm, order + 1)
    if ab5_arr.shape != expected_ab5_shape:
        raise ValueError(f"`ab5` must have shape {expected_ab5_shape}. Got {ab5_arr.shape}.")
    out_dtype = (
        np.dtype(dtype) if dtype is not None else np.result_type(ab5_arr.dtype, np.complex64)
    )
    modes = np.asarray([m for _, _, m, _ in iter_modes(lmax_i)])
    rows, input_modes, channels, values = _nonzero_structural_entries(ab5_arr, modes, modes)
    row_ptr = np.empty(nm + 1, dtype=np.int64)
    row_ptr[0] = 0
    np.cumsum(np.bincount(rows, minlength=nm), out=row_ptr[1:])
    return (
        row_ptr,
        input_modes.astype(np.int32),
        channels.astype(np.int32),
        values.astype(out_dtype),
    )


def transpose_sparse_translation_contraction(
    row_ptr: Array,
    input_modes: Array,
    structural_channels: Array,
    values: Array,
) -> tuple[Array, Array, Array, Array]:
    """Transpose output-mode CSR metadata without assembling dense blocks.

    ``sparse_translation_contraction`` groups entries by output mode.  The
    exact-near adjoint needs the same entries grouped by the original input
    mode.  Structural sums and coefficients are conjugated by the device
    kernel at application time, so the returned values preserve their stored
    dtype and are merely reordered here.
    """

    pointers = np.asarray(row_ptr, dtype=np.int64).reshape(-1)
    inputs = np.asarray(input_modes, dtype=np.int32).reshape(-1)
    channels = np.asarray(structural_channels, dtype=np.int32).reshape(-1)
    factors = np.asarray(values).reshape(-1)
    if pointers.size < 1:
        raise ValueError("Sparse contraction row pointers must be non-empty.")
    n_modes_i = int(pointers.size - 1)
    if not (inputs.size == channels.size == factors.size == int(pointers[-1])):
        raise ValueError("Sparse contraction metadata arrays have inconsistent lengths.")
    if inputs.size and (int(inputs.min()) < 0 or int(inputs.max()) >= n_modes_i):
        raise ValueError("Sparse contraction input-mode index is out of range.")

    output_modes = np.repeat(
        np.arange(n_modes_i, dtype=np.int32),
        np.diff(pointers),
    )
    order = np.argsort(inputs, kind="stable")
    transposed_rows = inputs[order]
    counts = np.bincount(transposed_rows, minlength=n_modes_i).astype(np.int64, copy=False)
    transposed_ptr = np.empty((n_modes_i + 1,), dtype=np.int64)
    transposed_ptr[0] = 0
    np.cumsum(counts, out=transposed_ptr[1:])
    return (
        transposed_ptr,
        output_modes[order],
        channels[order],
        factors[order],
    )


def pack_structural_channels(
    sums: Any, degrees: Any, orders: Any, *, dtype: npt.DTypeLike, xp: Any
) -> Any:
    """Gather valid degree-major channels from completed wide sums into native storage."""
    return xp.ascontiguousarray(sums[..., degrees, orders], dtype=dtype)


@dataclass(frozen=True)
class StructuralProjection:
    """One square sparse angular layout, on the backend that consumes it.

    Action layout: (channel, output mode) by input mode. Block layout:
    (output mode, input mode) by channel. Keep only the layout needed by
    the consumer. Structural sums are always packed after wide evaluation.
    """

    matrix: Any
    degrees: Any
    orders: Any
    n_modes: int
    block_layout: bool
    xp: Any

    @classmethod
    def build(
        cls,
        *,
        lmax: int,
        ab5: Array,
        dtype: npt.DTypeLike,
        block_layout: bool = False,
        xp: Any = np,
        sparse_factory: Any = csr_matrix,
    ) -> StructuralProjection:
        nm, order = n_modes(lmax), 2 * lmax
        if block_layout:
            angular = np.asarray(ab5, dtype=dtype)
            if angular.shape != (nm, nm, order + 1):
                raise ValueError("Invalid square angular table shape.")
            modes = np.asarray([m for _, _, m, _ in iter_modes(lmax)])
            rows, columns, channels, values = _nonzero_structural_entries(angular, modes, modes)
            degrees, orders = structural_channel_indices(order)
            # np.nonzero enumerates mode pairs and degrees in C order.
            counts = np.bincount(rows * nm + columns, minlength=nm * nm)
            indptr = np.empty(nm * nm + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(counts, out=indptr[1:])
            indices = channels.astype(np.int32)
            shape = (nm * nm, len(degrees))
        else:
            degrees, orders, indptr, indices, values = square_projection_data(
                lmax=lmax, ab5=ab5, dtype=dtype
            )
            shape = (len(degrees) * nm, nm)

        # GPU uploads may be asynchronous by default; these host arrays are
        # setup-local, so complete their transfers before dropping ownership.
        def upload(array: Array) -> Any:
            return np.asarray(array) if xp is np else xp.asarray(array, blocking=True)

        matrix = sparse_factory((upload(values), upload(indices), upload(indptr)), shape=shape)
        return cls(matrix, upload(degrees), upload(orders), nm, block_layout, xp)

    def pack(self, sums: Any) -> Any:
        """Gather valid channels, then narrow to the operator precision."""
        order = isqrt(int(self.orders.size)) - 1
        if sums.ndim < 2 or sums.shape[-2:] != (order + 1, 2 * order + 1):
            raise ValueError("Invalid structural table shape.")
        return pack_structural_channels(
            sums, self.degrees, self.orders, dtype=self.matrix.dtype, xp=self.xp
        )

    def blocks(self, packed: Any) -> Any:
        if not self.block_layout:
            raise ValueError("Block assembly requires a mode-pair projection.")
        nm, nv = self.n_modes, int(self.degrees.size)
        flat = packed.reshape(-1, nv)
        blocks = (self.matrix @ flat.T).T
        return blocks.reshape(*packed.shape[:-1], nm, nm)

    def forward(self, packed: Any, states: Any) -> Any:
        """(source, destination, channel) times (source, mode, RHS)."""
        if self.block_layout:
            raise ValueError("Action requires a channel-major projection.")
        ns, nm, nrhs = states.shape
        nv = int(self.degrees.size)
        projected = self.matrix @ states.transpose(1, 0, 2).reshape(nm, ns * nrhs)
        projected = projected.reshape(nv, nm, ns, nrhs)
        return self.xp.einsum("sdv,visr->dir", packed, projected, optimize=True)

    def transpose(self, packed: Any, states: Any) -> Any:
        """Non-conjugated transpose; callers reuse it as conj(W.T @ conj(x))."""
        if self.block_layout:
            raise ValueError("Action requires a channel-major projection.")
        ns, nm, nrhs = packed.shape[0], self.n_modes, states.shape[2]
        projected = self.xp.einsum("sdv,dir->visr", packed, states, optimize=True)
        result = self.matrix.T @ projected.reshape(-1, ns * nrhs)
        return result.reshape(nm, ns, nrhs).transpose(1, 0, 2)


def blocks_from_structural_sums(
    *,
    lmax: int,
    structural_sums: Array,
    ab5: Array,
    dtype: npt.DTypeLike = np.complex128,
    projection: StructuralProjection | None = None,
) -> Array:
    """Assemble modal blocks without the dense azimuthal contraction tensor."""
    prepared = (
        projection
        if projection is not None
        else StructuralProjection.build(lmax=lmax, ab5=ab5, dtype=dtype, block_layout=True)
    )
    return np.asarray(prepared.blocks(prepared.pack(np.asarray(structural_sums))), dtype=dtype)


def _single_structural_block(
    *,
    lmax: int,
    structural_sums: Any,
    ab5: Array,
    dtype: npt.DTypeLike = np.complex128,
    xp: Any,
) -> Any:
    """Assemble one block using the unique azimuthal channel of each mode pair.

    In particular, a periodic self block needs no full (mode, mode, p, m)
    tensor, even transiently. The gathered table has only (p, mode, mode)
    entries; the completed scalar sums are contracted in the operator dtype.
    """
    nm, order = n_modes(lmax), 2 * lmax
    out_dtype = np.dtype(dtype)
    block_dtype = np.result_type(out_dtype, np.complex64)
    sums = xp.asarray(structural_sums, dtype=block_dtype)
    if sums.shape != (order + 1, 2 * order + 1):
        raise ValueError(
            f"`structural_sums` must have shape {(order + 1, 2 * order + 1)}. Got {sums.shape}."
        )
    angular = xp.asarray(ab5, dtype=block_dtype)
    if angular.shape != (nm, nm, order + 1):
        raise ValueError(f"`ab5` must have shape {(nm, nm, order + 1)}. Got {angular.shape}.")
    modes = np.asarray([m for _, _, m, _ in iter_modes(lmax)], dtype=np.int32)
    azimuth = xp.asarray(modes[None, :] - modes[:, None] + order)
    return xp.einsum("ijp,pij->ij", angular, sums[:, azimuth]).astype(out_dtype, copy=False)


def block_from_structural_sums(
    *,
    lmax: int,
    structural_sums: Array,
    ab5: Array,
    dtype: npt.DTypeLike = np.complex128,
) -> Array:
    """Assemble one SVWF block without a full structural contraction tensor."""
    return np.asarray(
        _single_structural_block(
            lmax=lmax, structural_sums=structural_sums, ab5=ab5, dtype=dtype, xp=np
        )
    )


def apply_structural_sums_to_vector(
    *,
    lmax: int,
    structural_sums: Array,
    ab5: Array,
    vector: Array,
    dtype: npt.DTypeLike = np.complex128,
    projection: StructuralProjection | None = None,
) -> Array:
    """Apply one source's structural sums to a vector or RHS matrix."""
    prepared = (
        projection
        if projection is not None
        else StructuralProjection.build(lmax=lmax, ab5=ab5, dtype=dtype)
    )
    nm = n_modes(lmax)
    values = np.asarray(vector, dtype=dtype)
    if values.ndim == 1 and values.shape == (nm,):
        states = values[None, :, None]
    elif values.ndim == 2 and values.shape[0] == nm:
        states = values[None, :, :]
    else:
        raise ValueError("Invalid source coefficient shape.")
    sums = prepared.pack(np.asarray(structural_sums))[None, ...]
    result = np.asarray(prepared.forward(sums, states), dtype=dtype)
    return result[..., 0] if values.ndim == 1 else result


def apply_structural_sums_to_vector_adjoint(
    *,
    lmax: int,
    structural_sums: Array,
    ab5: Array,
    vector: Array,
    dtype: npt.DTypeLike = np.complex128,
    projection: StructuralProjection | None = None,
) -> Array:
    """Apply the Hermitian adjoint for one source and multiple destinations."""
    prepared = (
        projection
        if projection is not None
        else StructuralProjection.build(lmax=lmax, ab5=ab5, dtype=dtype)
    )
    sums = prepared.pack(np.asarray(structural_sums))[None, ...]
    values = np.asarray(vector, dtype=dtype)
    if values.ndim == 2:
        states = values[..., None]
    elif values.ndim == 3:
        states = values
    else:
        raise ValueError("Invalid receiving coefficient shape.")
    if states.shape[:2] != (sums.shape[1], n_modes(lmax)):
        raise ValueError("Invalid receiving coefficient shape.")
    result = np.conjugate(np.asarray(prepared.transpose(sums, np.conjugate(states))[0]))
    return result[:, 0] if values.ndim == 2 else result


def periodic_direct_structural_block(
    *,
    lmax: int,
    k: complex,
    destination: Array,
    source: Array,
    lattice: RectangularLattice2D,
    k_parallel: Array,
    window: int,
    ab5: Array,
    dtype: npt.DTypeLike = np.complex128,
    exclude_zero_shift: bool = False,
) -> Array:
    """Assemble a finite-window Bloch block through scalar structural sums."""
    sums = direct_structural_sums_2d(
        lmax=int(lmax),
        k=k,
        destination=destination,
        source=source,
        lattice=lattice,
        k_parallel=k_parallel,
        window=int(window),
        exclude_zero_shift=bool(exclude_zero_shift),
        dtype=np.complex128,
    )
    return block_from_structural_sums(
        lmax=int(lmax),
        structural_sums=sums,
        ab5=ab5,
        dtype=dtype,
    )


__all__ = [
    "apply_structural_sums_to_vector",
    "apply_structural_sums_to_vector_adjoint",
    "block_from_structural_sums",
    "blocks_from_structural_sums",
    "direct_structural_sums_2d",
    "free_space_structural_sums",
    "periodic_direct_structural_block",
    "sparse_translation_contraction",
    "transpose_sparse_translation_contraction",
]
