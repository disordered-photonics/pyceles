"""Selected regular coefficients from streamed CuPy MLFMM angular fields."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache, cached_property
from typing import Any

import numpy as np
import numpy.typing as npt

from pyceles._cupy_memory import cupy_allocator_memory_info
from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles._optional import asnumpy, import_cupy, is_cupy_array
from pyceles.core.indexing import n_modes
from pyceles.core.translation import RadialLUT

from .mlfmm import MLFMMSampledHierarchy
from .mlfmm_cupy import (
    CuPyMLFMMHostCachePolicy,
    _apply_sampled_far,
    _resolve_host_cache_policy,
    _resolve_sampled_stream_plan,
    prepare_mlfmm_cupy_hierarchy,
)
from .mlfmm_directional import sampled_particle_basis
from .mlfmm_leaf_cupy import receive_particle_directions
from .mlfmm_reception import _MLFMMReceptionGeometry
from .mode_metadata import compact_translation_data
from .radial_cupy import pack_linear_radial_lut, require_linear_radial_lut
from .radial_policy import NativeRadialInterval
from .reception import ReceivingCallback, _receiving_targets
from .translation_angular_cupy import (
    _TRANSLATION_LEGENDRE_COLUMN_SOURCE,
    _translation_legendre_coefficients,
)

_NEAR_RECEIVE_FRACTION_OF_EFFECTIVE_FREE = 0.05
_NEAR_RECEIVE_MIN_BYTES = 8 * 1024**2
_NEAR_RECEIVE_MAX_BYTES = 256 * 1024**2


@dataclass(frozen=True)
class _ReceivingTranslationTables:
    """Native angular and radial tables for rectangular near reception."""

    max_degree: int
    nmodes_in: int
    nmodes_out: int
    mode_m_out: Any
    mode_m_in: Any
    pair_offset: Any
    pair_pmin: Any
    pair_pcount: Any
    legendre_coeffs: Any
    compact_re_ab: Any
    compact_im_ab: Any
    re_radial: Any
    im_radial: Any
    inv_dr: float
    last_index: int


@cache
def _receive_near_pairs_kernel(
    max_degree: int, compute_dtype_name: str, accum_dtype_name: str, lanes_per_mode: int
) -> Any:
    """Share angular/radial data per pair and contract one receiving mode per lane group."""

    cupy, _ = import_cupy()
    degree = int(max_degree)
    compute_dtype = np.dtype(compute_dtype_name)
    if compute_dtype == np.dtype(np.complex64):
        real_t = "float"
        complex_t = "complex<float>"
    elif compute_dtype == np.dtype(np.complex128):
        real_t = "double"
        complex_t = "complex<double>"
    else:
        raise ValueError(
            "Translation GPU kernel supports only complex64/complex128 output dtypes. "
            f"Got {compute_dtype!r}."
        )
    accum_t = "float" if np.dtype(accum_dtype_name) == np.dtype(np.complex64) else "double"
    n_orders = degree + 1
    n_p_pdm = n_orders * (n_orders + 1) // 2
    n_phase = 2 * n_orders - 1
    sincos_fn = "sincosf" if real_t == "float" else "sincos"
    hypot_fn = "hypotf" if real_t == "float" else "hypot"
    source = f"""
    #include <cupy/complex.cuh>
    {_TRANSLATION_LEGENDRE_COLUMN_SOURCE}

    __device__ {complex_t} bessel_lookup_linear(
        const int p,
        const {real_t} r,
        const {real_t}* re_table,
        const {real_t}* im_table,
        const {real_t} inv_dr,
        const int last_index
    ) {{
        if (r <= ({real_t})0.0) {{
            return {complex_t}(re_table[p], im_table[p]);
        }}
        {real_t} t = r * inv_dr;
        int i0 = (int)floor(t);
        {real_t} frac = t - ({real_t})i0;
        if (i0 < 0) {{
            i0 = 0;
            frac = ({real_t})0.0;
        }}
        if (i0 >= last_index) {{
            i0 = last_index - 1;
            frac = ({real_t})1.0;
        }}
        const int base0 = i0 * {n_orders} + p;
        const int base1 = (i0 + 1) * {n_orders} + p;
        const {real_t} re_val = (({real_t})1.0 - frac) * re_table[base0] + frac * re_table[base1];
        const {real_t} im_val = (({real_t})1.0 - frac) * im_table[base0] + frac * im_table[base1];
        return {complex_t}(re_val, im_val);
    }}

    extern "C" __global__ void mlfmm_receive_near_pairs(
        const int n_pairs,
        const int n_out_modes,
        const int n_in_modes,
        const {real_t}* pair_deltas,
        const int* mode_m_out,
        const int* mode_m_in,
        const {real_t}* re_radial,
        const {real_t}* im_radial,
        const {real_t} inv_dr,
        const int last_index,
        const {real_t}* legendre_coeffs,
        const {real_t}* re_ab,
        const {real_t}* im_ab,
        const int* pair_offset,
        const int* pair_pmin,
        const int* pair_pcount,
        const int* sources,
        const {complex_t}* coefficients,
        const long long source_stride,
        const long long mode_stride,
        complex<{accum_t}>* contributions
    ) {{
        const int pair_idx = blockIdx.x;
        if (pair_idx >= n_pairs) {{
            return;
        }}
        const int tid = threadIdx.x;
        const int n_threads = blockDim.x;

        __shared__ {real_t} r_shared;
        __shared__ {real_t} ct_shared;
        __shared__ {real_t} st_shared;
        __shared__ {real_t} phi_shared;
        __shared__ {real_t} re_radial_shared[{n_orders}];
        __shared__ {real_t} im_radial_shared[{n_orders}];
        __shared__ {real_t} p_pdm_shared[{n_p_pdm}];
        __shared__ {real_t} cos_mphi_shared[{n_phase}];
        __shared__ {real_t} sin_mphi_shared[{n_phase}];

        if (tid == 0) {{
            const {real_t} dx = pair_deltas[3 * pair_idx + 0];
            const {real_t} dy = pair_deltas[3 * pair_idx + 1];
            const {real_t} dz = pair_deltas[3 * pair_idx + 2];
            const {real_t} rr = sqrt(dx * dx + dy * dy + dz * dz);
            r_shared = rr;
            if (rr > ({real_t})0.0) {{
                ct_shared = dz / rr;
                st_shared = {hypot_fn}(dx, dy) / rr;
                phi_shared = atan2(dy, dx);
            }} else {{
                ct_shared = ({real_t})1.0;
                st_shared = ({real_t})0.0;
                phi_shared = ({real_t})0.0;
            }}
        }}
        __syncthreads();

        if (r_shared <= ({real_t})0.0) {{
            for (int mode = tid; mode < n_out_modes; mode += n_threads) {{
                contributions[(long long)pair_idx * n_out_modes + mode] = complex<{accum_t}>(0, 0);
            }}
            return;
        }}

        for (int p = tid; p < {n_orders}; p += n_threads) {{
            const {complex_t} radial = bessel_lookup_linear(p, r_shared, re_radial, im_radial, inv_dr, last_index);
            re_radial_shared[p] = radial.real();
            im_radial_shared[p] = radial.imag();
        }}
        for (int m = tid; m < {n_orders}; m += n_threads) {{
            translation_legendre_column<{real_t}>(m, {n_orders} - 1, ct_shared, st_shared, legendre_coeffs, p_pdm_shared);
        }}
        if (tid == 0) {{
            for (int dm = -{degree}; dm <= {degree}; ++dm) {{
                const int phase_idx = dm + {degree};
                {real_t} s_val;
                {real_t} c_val;
                {sincos_fn}(({real_t})dm * phi_shared, &s_val, &c_val);
                cos_mphi_shared[phase_idx] = c_val;
                sin_mphi_shared[phase_idx] = s_val;
            }}
        }}
        __syncthreads();

        constexpr int width = {lanes_per_mode};
        const int lane = tid % width;
        const unsigned mask = (0xffffffffu >> (32 - width)) << (tid % 32 - lane);
        const {complex_t}* source = coefficients + sources[pair_idx] * source_stride;
        for (int out_idx = tid / width; out_idx < n_out_modes; out_idx += n_threads / width) {{
            complex<{accum_t}> sum(0, 0);
            for (int in_idx = lane; in_idx < n_in_modes; in_idx += width) {{
                const int delta_m = mode_m_in[in_idx] - mode_m_out[out_idx];
                const int phase_idx = delta_m + {degree};
                const int table_idx = out_idx * n_in_modes + in_idx;
                const int base = pair_offset[table_idx];
                const int p_min = pair_pmin[table_idx];
                const int p_count = pair_pcount[table_idx];
                {real_t} re_acc = 0;
                {real_t} im_acc = 0;
                for (int ip = 0; ip < p_count; ++ip) {{
                    const int p = p_min + 2 * ip;
                    const int ab_idx = base + ip;
                    const {real_t} plm = p_pdm_shared[p * (p + 1) / 2 + abs(delta_m)];
                    const {real_t} re_abp = re_ab[ab_idx] * plm;
                    const {real_t} im_abp = im_ab[ab_idx] * plm;
                    const {real_t} re_abpr = re_abp * re_radial_shared[p] - im_abp * im_radial_shared[p];
                    const {real_t} im_abpr = re_abp * im_radial_shared[p] + im_abp * re_radial_shared[p];
                    const {real_t} re_phase =
                        re_abpr * cos_mphi_shared[phase_idx] - im_abpr * sin_mphi_shared[phase_idx];
                    const {real_t} im_phase =
                        re_abpr * sin_mphi_shared[phase_idx] + im_abpr * cos_mphi_shared[phase_idx];
                    re_acc += re_phase;
                    im_acc += im_phase;
                }}
                // Finish each translation element in compute precision before widening.
                const {complex_t} coefficient = source[in_idx * mode_stride];
                sum += complex<{accum_t}>(re_acc, im_acc) *
                       complex<{accum_t}>(coefficient.real(), coefficient.imag());
            }}
            {accum_t} re = sum.real(), im = sum.imag();
            for (int offset = width / 2; offset > 0; offset /= 2) {{
                re += __shfl_down_sync(mask, re, offset, width);
                im += __shfl_down_sync(mask, im, offset, width);
            }}
            if (lane == 0) {{
                contributions[(long long)pair_idx * n_out_modes + out_idx] = complex<{accum_t}>(re, im);
            }}
        }}
    }}
    """
    return cupy.RawKernel(source, "mlfmm_receive_near_pairs")


@cache
def _accumulate_near_pair_segments_kernel() -> Any:
    """Sum each query in its own accumulation state across pair batches."""
    cupy, _ = import_cupy()
    return cupy.ElementwiseKernel(
        "raw T contributions, raw int32 rows, raw int32 offsets, int32 n_modes",
        "raw T out",
        """
        const int segment = i / n_modes;
        const int mode = i % n_modes;
        const long long destination = (long long)rows[segment] * n_modes + mode;
        T value = out[destination];
        const int stop = offsets[segment + 1];
        for (int pair = offsets[segment]; pair < stop; ++pair) {
            value += contributions[(long long)pair * n_modes + mode];
        }
        out[destination] = value;
        """,
        "mlfmm_accumulate_near_pair_segments",
    )


class CuPyMLFMMRegularReception:
    """Receive selected regular coefficients at an independent multipole order.

    ``visit_batches`` consumes streamed incoming leaf states immediately. It
    never allocates a particle-sized higher-order field. Only leaf-neighbour
    particle pairs enter exact-near reception; no all-pairs fallback is used.
    """

    def __init__(
        self,
        hierarchy: MLFMMSampledHierarchy,
        *,
        lmax_out: int,
        compute_dtype: npt.DTypeLike,
        accum_dtype: npt.DTypeLike,
        lut_dr: float = 0.0,
        radial_lut: RadialLUT | None = None,
        host_cache_policy: CuPyMLFMMHostCachePolicy | None = None,
    ) -> None:
        if radial_lut is not None:
            require_linear_radial_lut(radial_lut)
        self._geometry = _MLFMMReceptionGeometry(
            hierarchy, lmax_out=lmax_out, lut_dr=lut_dr, radial_lut=radial_lut
        )
        self.lmax_out = int(lmax_out)
        self.lmax_in = hierarchy.source_order
        self.compute_dtype, self.accum_dtype = resolve_compute_accum_dtypes(
            compute_dtype=compute_dtype, accum_dtype=accum_dtype
        )
        self._cupy, _ = import_cupy()
        grid = hierarchy.leaf_grid
        # Validate output bandwidth before preparing a device hierarchy. The
        # caller's plan owns any required sampling-order increase.
        basis = (
            hierarchy.particle_basis
            if self.lmax_out == self.lmax_in
            else sampled_particle_basis(self.lmax_out, grid.order)[1]
        )
        self._policy = _resolve_host_cache_policy(host_cache_policy)
        self._hierarchy = prepare_mlfmm_cupy_hierarchy(hierarchy)
        boundary = self._hierarchy.boundary
        self._particle_basis = (
            boundary.basis
            if self.lmax_out == self.lmax_in
            else self._cupy.asarray(basis, order="C")
        )

    @cached_property
    def _near_radials(self) -> tuple[NativeRadialInterval, _ReceivingTranslationTables]:
        """Prepare rectangular tables on the first active exact-near query."""
        wide = self._geometry.make_radial_lut()
        lut = wide.with_storage(max_degree=wide.max_degree, dtype=self.compute_dtype)
        domain = NativeRadialInterval.from_lut(lut)
        re_ab, im_ab, offsets, pmin, pcount, mout, min_ = compact_translation_data(
            self.lmax_out, self.lmax_in, self.compute_dtype
        )
        real = np.float32 if self.compute_dtype == np.dtype(np.complex64) else np.float64
        degree = lut.max_degree
        re_h, im_h = pack_linear_radial_lut(lut, max_degree=degree, real_dtype=real)
        cp = self._cupy
        tables = _ReceivingTranslationTables(
            max_degree=degree,
            nmodes_in=n_modes(self.lmax_in),
            nmodes_out=n_modes(self.lmax_out),
            mode_m_out=cp.asarray(mout),
            mode_m_in=cp.asarray(min_),
            pair_offset=cp.asarray(offsets),
            pair_pmin=cp.asarray(pmin),
            pair_pcount=cp.asarray(pcount),
            legendre_coeffs=cp.asarray(_translation_legendre_coefficients(degree, real)),
            compact_re_ab=cp.asarray(re_ab),
            compact_im_ab=cp.asarray(im_ab),
            re_radial=cp.asarray(re_h),
            im_radial=cp.asarray(im_h),
            inv_dr=lut._inv_dr,
            last_index=lut._last_index,
        )
        return domain, tables

    def _near_pair_contributions(
        self,
        pair_deltas: np.ndarray,
        sources: np.ndarray,
        values: Any,
        tables: _ReceivingTranslationTables,
    ) -> Any:
        """Translate and contract one certified batch with its device source states."""
        cp = self._cupy
        dtype = self.compute_dtype
        real_dtype = np.float32 if dtype == np.dtype(np.complex64) else np.float64
        n_pairs = len(sources)
        contributions = cp.empty((n_pairs, tables.nmodes_out), dtype=self.accum_dtype)
        width = min(32, max(8, 1 << (tables.nmodes_in - 1).bit_length()))
        kernel = _receive_near_pairs_kernel(
            tables.max_degree, dtype.str, self.accum_dtype.str, width
        )
        kernel(
            (n_pairs,),
            (256,),
            (
                np.int32(n_pairs),
                np.int32(tables.nmodes_out),
                np.int32(tables.nmodes_in),
                cp.asarray(pair_deltas, dtype=real_dtype),
                tables.mode_m_out,
                tables.mode_m_in,
                tables.re_radial,
                tables.im_radial,
                real_dtype(tables.inv_dr),
                np.int32(tables.last_index),
                tables.legendre_coeffs,
                tables.compact_re_ab,
                tables.compact_im_ab,
                tables.pair_offset,
                tables.pair_pmin,
                tables.pair_pcount,
                cp.asarray(sources, dtype=cp.int32),
                values,
                np.int64(values.strides[0] // dtype.itemsize),
                np.int64(values.strides[1] // dtype.itemsize),
                contributions,
            ),
        )
        return contributions

    def _near_pairs(
        self, owners: np.ndarray, pair_cap: int, active: np.ndarray
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Pack source ids and query segments directly, preserving pair order.

        Each batch has one segment per participating query, possibly continuing
        that query from the preceding batch. Offsets index the packed sources.
        """
        geometry = self._geometry
        sources: list[np.ndarray] = []
        destinations: list[int] = []
        starts: list[int] = []
        count = 0
        for row, owner in enumerate(owners):
            for source_leaf in geometry.near_leaves[geometry.particle_leaf[owner]]:
                source_ids = geometry.partition.leaves[source_leaf].particle_indices
                source_ids = source_ids[(source_ids != owner) & active[source_ids]]
                cursor = 0
                while cursor < len(source_ids):
                    if not destinations or destinations[-1] != row:
                        destinations.append(row)
                        starts.append(count)
                    take = min(pair_cap - count, len(source_ids) - cursor)
                    sources.append(source_ids[cursor : cursor + take])
                    count += take
                    cursor += take
                    if count == pair_cap:
                        yield (
                            np.asarray(destinations, dtype=np.int32),
                            np.asarray([*starts, count], dtype=np.int32),
                            np.concatenate(sources),
                        )
                        sources, destinations, starts, count = [], [], [], 0
        if count:
            yield (
                np.asarray(destinations, dtype=np.int32),
                np.asarray([*starts, count], dtype=np.int32),
                np.concatenate(sources),
            )

    def _receive_near(self, values: Any, owners: np.ndarray, active: np.ndarray) -> Any:
        cp = self._cupy
        nm = n_modes(self.lmax_out)
        out = cp.zeros((len(owners), nm), dtype=self.accum_dtype)
        free_bytes = cupy_allocator_memory_info(cp)["effective_free_bytes"]
        budget = min(
            _NEAR_RECEIVE_MAX_BYTES,
            max(
                _NEAR_RECEIVE_MIN_BYTES,
                int(free_bytes * _NEAR_RECEIVE_FRACTION_OF_EFFECTIVE_FREE),
            ),
        )
        # Displacement, source id, pair contribution, and up to one segment per pair.
        bytes_per_pair = (
            3 * (self.compute_dtype.itemsize // 2)
            + 3 * np.dtype(np.int32).itemsize
            + nm * self.accum_dtype.itemsize
        )
        pair_cap = max(1, budget // bytes_per_pair)
        positions = self._geometry.positions
        for destinations, offsets, sources in self._near_pairs(owners, pair_cap, active):
            # Expand owner ids only for Cartesian displacements. The reduction
            # consumes the segment metadata directly, not a second row list.
            pair_owners = np.repeat(owners[destinations], np.diff(offsets))
            delta = positions[pair_owners] - positions[sources]
            del pair_owners
            distances = np.linalg.norm(delta, axis=1)
            domain, tables = self._near_radials
            domain.validate(
                float(distances.min()), float(distances.max()), context="MLFMM exact-near reception"
            )
            contribution = self._near_pair_contributions(delta, sources, values, tables)
            # Each mode has one writer. Start with the previous batch's sum
            # so another query or a new batch boundary cannot change its order.
            _accumulate_near_pair_segments_kernel()(
                contribution,
                cp.asarray(destinations),
                cp.asarray(offsets),
                np.int32(nm),
                out,
                size=destinations.size * nm,
            )
            del contribution
        return out

    def visit_batches(
        self,
        coeffs: Any,
        targets: np.ndarray,
        callback: ReceivingCallback,
        *,
        batch_size: int = 128,
    ) -> None:
        """Visit target-query rows as their incoming leaf chunks become available.

        Callback rows index the requested query vector, preserving repeats even
        though leaf traversal need not follow query order. Callback values own
        their storage and remain valid after subsequent chunks and actions.
        """
        geometry = self._geometry
        targets = _receiving_targets(targets, len(geometry.positions), batch_size)
        if not len(targets):
            return
        cp = self._cupy
        device_output = is_cupy_array(coeffs)
        values = cp.asarray(coeffs, dtype=self.compute_dtype).reshape(
            len(geometry.positions), n_modes(self.lmax_in), 1
        )
        active = asnumpy(cp.any(values, axis=(1, 2)))
        query_leaves = geometry.particle_leaf[targets]
        order = np.argsort(query_leaves, kind="stable")
        leaves, starts, counts = np.unique(
            query_leaves[order], return_index=True, return_counts=True
        )
        rows_by_leaf = {
            int(leaf): order[start : start + count]
            for leaf, start, count in zip(leaves, starts, counts, strict=True)
        }

        def receive(incoming_directions: Any, leaf_ids: Any) -> None:
            host_ids = asnumpy(leaf_ids)
            parts = [rows_by_leaf[int(leaf)] for leaf in host_ids if int(leaf) in rows_by_leaf]
            if not parts:
                return
            queries = np.concatenate(parts)
            incoming_row_by_leaf = {int(leaf): row for row, leaf in enumerate(host_ids)}
            for start in range(0, len(queries), batch_size):
                rows = queries[start : start + batch_size]
                owners = targets[rows]
                owner_leaves = geometry.particle_leaf[owners]
                incoming_rows = cp.asarray(
                    [incoming_row_by_leaf[int(leaf)] for leaf in owner_leaves], dtype=cp.int32
                )
                delta = geometry.centres[owner_leaves] - geometry.positions[owners]
                received = cp.zeros((len(rows), n_modes(self.lmax_out), 1), dtype=cp.complex128)
                local_rows = cp.arange(len(rows), dtype=cp.int32)
                receive_particle_directions(
                    incoming_directions,
                    deltas=cp.asarray(delta),
                    indices=local_rows[:, None],
                    group_rows=local_rows,
                    incoming_rows=incoming_rows,
                    out=received,
                    basis=self._particle_basis,
                    directions=self._hierarchy.boundary.directions,
                    occupancy=1,
                    cupy=cp,
                    k=geometry.k.conjugate(),
                )
                total = self._receive_near(values, owners, active)
                total += received[:, :, 0].astype(self.accum_dtype, copy=False)
                callback(rows, total if device_output else asnumpy(total))

        hierarchy = self._hierarchy
        policy = self._policy
        _, plan, _, _ = _resolve_sampled_stream_plan(
            cp,
            hierarchy=hierarchy,
            nrhs=1,
            explicit_source_budget=policy.streamed_far_chunk_bytes_budget,
        )
        _apply_sampled_far(
            hierarchy,
            values,
            leaf_chunk_leaves=policy.leaf_chunk_leaves,
            streamed_far_chunk_bytes_budget=plan.source_outgoing_bytes_budget,
            streamed_far_frontier_bytes_budget=plan.frontier_bytes_budget,
            workspace=None,
            cupy=cp,
            stream_stats=None,
            receive=receive,
            selected_leaves=leaves,
        )

    def apply(self, coeffs: Any, targets: np.ndarray) -> Any:
        """Collect selected rows when a coefficient array is explicitly needed."""
        cp = self._cupy
        xp = cp if is_cupy_array(coeffs) else np
        result = xp.empty((len(targets), n_modes(self.lmax_out)), dtype=self.accum_dtype)

        def collect(rows, values):
            result[rows] = values

        self.visit_batches(coeffs, targets, collect)
        return result
