"""Bounded higher-order reception from a source-order CuPy MLFMM hierarchy."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

from pyceles._cupy_memory import cupy_allocator_memory_info
from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles._optional import asnumpy, import_cupy, is_cupy_array
from pyceles.core.indexing import index_vswf, iter_modes, n_modes
from pyceles.core.translation import RadialLUT

from .mlfmm import MLFMMCouplingOperator
from .mlfmm_cupy import (
    _SINGLE_LEVEL_LEAF_OTF_FRACTION_OF_EFFECTIVE_FREE,
    _SINGLE_LEVEL_LEAF_OTF_MAX_BYTES,
    _SINGLE_LEVEL_LEAF_OTF_MIN_BYTES,
    CuPyHostLeafTranslationTablesData,
    CuPyMLFMMHostCachePolicy,
    _apply_multilevel_far,
    _apply_single_level_far,
    _build_host_leaf_otf_payload,
    _launch_leaf_otf_receive_fused,
    _leaf_legendre_coefficients,
    _leaf_translation_blocks_from_pair_deltas,
    _resolve_multilevel_stream_runtime_plan,
    _resolve_stream_bytes_budget,
    _split_complex_table_transposed,
    _upload_leaf_translation_tables,
    prepare_mlfmm_cupy_coupling,
)
from .mode_metadata import rectangular_translation_data
from .reception import ReceivingCallback, _receiving_targets


class CuPyMLFMMRegularReception:
    """Receive at an independent order without increasing the source hierarchy.

    ``visit_batches`` consumes streamed incoming leaf states immediately. It
    never allocates a particle-sized higher-order field. Only leaf-neighbour
    particle pairs enter exact-near reception; no all-pairs fallback is used.
    """

    def __init__(
        self,
        coupling: MLFMMCouplingOperator,
        *,
        lmax_out: int,
        accum_dtype: npt.DTypeLike,
        host_cache_policy: CuPyMLFMMHostCachePolicy | None = None,
    ) -> None:
        if lmax_out < 1:
            raise ValueError("lmax_out must be positive")
        self.lmax_out = int(lmax_out)
        self.lmax_in = int(coupling.lmax)
        self.compute_dtype, self.accum_dtype = resolve_compute_accum_dtypes(
            compute_dtype=coupling.near_dtype, accum_dtype=accum_dtype
        )
        self._cupy, _ = import_cupy()
        self._gpu = prepare_mlfmm_cupy_coupling(coupling, host_cache_policy=host_cache_policy)
        operators = (
            coupling.single_level if coupling.single_level is not None else coupling.multilevel
        )
        if operators is None:
            raise ValueError("MLFMM reception requires a sampled hierarchy")
        partition = operators.partition
        # Keep leaf geometry, not all particle-index lists of the CPU hierarchy.
        self._leaves = partition.leaves
        self._positions = np.asarray(coupling.positions, dtype=float)
        self._centres = np.asarray([leaf.center for leaf in self._leaves], dtype=float)
        self._owner_leaf = np.empty(len(self._positions), dtype=np.int32)
        for leaf in self._leaves:
            self._owner_leaf[leaf.particle_indices] = leaf.id
        neighbours: list[list[int]] = [[] for _ in self._leaves]
        for dst, src in partition.leaf_near_pairs:
            neighbours[dst].append(src)
            if dst != src:
                neighbours[src].append(dst)
        self._neighbours = tuple(np.asarray(items, dtype=np.int32) for items in neighbours)
        if coupling.single_level is not None:
            self._box_order = int(coupling.single_level.box_order)
        else:
            assert coupling.multilevel is not None
            self._box_order = int(
                coupling.multilevel.levels[coupling.multilevel.leaf_level].box_order
            )
        _, leaf_tables = _build_host_leaf_otf_payload(
            lmax=self.lmax_out,
            box_order=self._box_order,
            k=coupling.k,
            positions=self._positions,
            partition=partition,
            radial_lut=coupling.radial_lut,
            out_dtype=np.dtype(np.complex128),
        )
        self._receive_tables = _upload_leaf_translation_tables(leaf_tables, cupy=self._cupy)

        # Bound the Hankel table by near-box geometry, not the complete domain.
        # The diagonal half-size bound covers all particle pairs in those boxes.
        pairs = np.asarray(partition.leaf_near_pairs, dtype=np.intp).reshape(-1, 2)
        pair_distances = np.linalg.norm(
            self._centres[pairs[:, 0]] - self._centres[pairs[:, 1]], axis=1
        )
        half_sizes = np.asarray([leaf.half_size for leaf in self._leaves])
        radii_bound = np.sqrt(3) * (half_sizes[pairs[:, 0]] + half_sizes[pairs[:, 1]])
        self._near_lut = RadialLUT(
            max(self.lmax_out, self.lmax_in),
            coupling.k,
            float(np.max(pair_distances + radii_bound)),
            coupling.radial_lut.dr,
            dtype=self.compute_dtype,
        )
        self._near_tables = self._make_near_tables()
        self._near_scratch: dict[str, Any] = {}

    def _make_near_tables(self):
        """Reuse the rectangular leaf-block kernel with outgoing radial samples."""
        full = max(self.lmax_out, self.lmax_in)
        out_indices = np.asarray(
            [index_vswf(degree, m, tau, full) for tau, degree, m, _ in iter_modes(self.lmax_out)],
            dtype=np.int32,
        )
        in_indices = np.asarray(
            [index_vswf(degree, m, tau, full) for tau, degree, m, _ in iter_modes(self.lmax_in)],
            dtype=np.int32,
        )
        re_ab, im_ab, offsets, pmin, pcount, mout, min_ = rectangular_translation_data(
            full_order=full,
            out_mode_indices=out_indices,
            in_mode_indices=in_indices,
            out_dtype=self.compute_dtype,
        )
        real = np.float32 if self.compute_dtype == np.dtype(np.complex64) else np.float64
        re_h, im_h = _split_complex_table_transposed(self._near_lut.h, real_dtype=real)
        host_tables = CuPyHostLeafTranslationTablesData(
            full_order=full,
            nmodes_in=n_modes(self.lmax_in),
            nmodes_out=n_modes(self.lmax_out),
            nmodes_full=n_modes(full),
            out_mode_indices=out_indices,
            in_mode_indices=in_indices,
            mode_m_out=mout,
            mode_m_in=min_,
            pair_offset=offsets,
            pair_pmin=pmin,
            pair_pcount=pcount,
            legendre_coeffs=_leaf_legendre_coefficients(2 * full, real),
            compact_re_ab=re_ab,
            compact_im_ab=im_ab,
            re_j=re_h,
            im_j=im_h,
            inv_dr=self._near_lut._inv_dr,
            last_index=self._near_lut._last_index,
        )
        return _upload_leaf_translation_tables(
            host_tables, cupy=self._cupy, dtype=self.compute_dtype
        )

    def _near_pairs(
        self, owners: np.ndarray, pair_cap: int, active: np.ndarray
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Pack only queried rows' near sources, bounding pair metadata too."""
        sources, rows = [], []
        count = 0
        for row, owner in enumerate(owners):
            for source_leaf in self._neighbours[self._owner_leaf[owner]]:
                source_ids = self._leaves[source_leaf].particle_indices
                source_ids = source_ids[(source_ids != owner) & active[source_ids]]
                cursor = 0
                while cursor < len(source_ids):
                    take = min(pair_cap - count, len(source_ids) - cursor)
                    sources.append(source_ids[cursor : cursor + take])
                    rows.append(np.full(take, row, dtype=np.int32))
                    count += take
                    cursor += take
                    if count == pair_cap:
                        yield np.concatenate(rows), np.concatenate(sources)
                        sources, rows, count = [], [], 0
        if count:
            yield np.concatenate(rows), np.concatenate(sources)

    def _receive_near(self, values: Any, owners: np.ndarray, active: np.ndarray) -> Any:
        cp = self._cupy
        out = cp.zeros((len(owners), n_modes(self.lmax_out)), dtype=self.accum_dtype)
        free_bytes = cupy_allocator_memory_info(cp)["effective_free_bytes"]
        budget = _resolve_stream_bytes_budget(
            explicit_budget=self._gpu.host_cache_policy.leaf_otf_bytes_budget,
            free_bytes=int(free_bytes),
            fraction=_SINGLE_LEVEL_LEAF_OTF_FRACTION_OF_EFFECTIVE_FREE,
            minimum_bytes=_SINGLE_LEVEL_LEAF_OTF_MIN_BYTES,
            maximum_bytes=_SINGLE_LEVEL_LEAF_OTF_MAX_BYTES,
        )
        bytes_per_pair = (
            n_modes(self.lmax_out)
            * n_modes(self.lmax_in)
            * (self.compute_dtype.itemsize + self.accum_dtype.itemsize)
        )
        pair_cap = max(1, budget // bytes_per_pair)
        for rows, sources in self._near_pairs(owners, pair_cap, active):
            delta = self._positions[owners[rows]] - self._positions[sources]
            distances = np.linalg.norm(delta, axis=1)
            self._near_lut.validate_interval(float(distances.min()), float(distances.max()))
            blocks = _leaf_translation_blocks_from_pair_deltas(
                delta,
                tables=self._near_tables,
                pair_blocks_scratch=self._near_scratch,
                cupy=cp,
                dtype=self.compute_dtype,
            )
            contribution = cp.einsum(
                "pij,pj->pi",
                blocks.astype(self.accum_dtype, copy=False),
                values[sources, :, 0].astype(self.accum_dtype, copy=False),
            )
            unique, starts = np.unique(rows, return_index=True)
            # Packed pair rows are sorted. Segmented sums avoid unsupported or
            # nondeterministic complex atomics at repeated destination rows.
            out[cp.asarray(unique)] += cp.add.reduceat(contribution, cp.asarray(starts), axis=0)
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
        targets = _receiving_targets(targets, len(self._positions), batch_size)
        if not len(targets):
            return
        cp = self._cupy
        device_output = is_cupy_array(coeffs)
        values = cp.asarray(coeffs, dtype=self.compute_dtype).reshape(
            len(self._positions), n_modes(self.lmax_in), 1
        )
        active = asnumpy(cp.any(values, axis=(1, 2)))
        query_leaves = self._owner_leaf[targets]
        order = np.argsort(query_leaves, kind="stable")
        leaves, starts, counts = np.unique(
            query_leaves[order], return_index=True, return_counts=True
        )
        rows_by_leaf = {
            int(leaf): order[start : start + count]
            for leaf, start, count in zip(leaves, starts, counts, strict=True)
        }

        def receive(incoming_box: Any, leaf_ids: Any) -> None:
            host_ids = asnumpy(leaf_ids)
            parts = [rows_by_leaf[int(leaf)] for leaf in host_ids if int(leaf) in rows_by_leaf]
            if not parts:
                return
            queries = np.concatenate(parts)
            incoming_row_by_leaf = {int(leaf): row for row, leaf in enumerate(host_ids)}
            for start in range(0, len(queries), batch_size):
                rows = queries[start : start + batch_size]
                owners = targets[rows]
                owner_leaves = self._owner_leaf[owners]
                incoming_rows = cp.asarray(
                    [incoming_row_by_leaf[int(leaf)] for leaf in owner_leaves], dtype=cp.int32
                )
                delta = self._centres[owner_leaves] - self._positions[owners]
                received = cp.zeros((len(rows), n_modes(self.lmax_out), 1), dtype=cp.complex128)
                local_rows = cp.arange(len(rows), dtype=cp.int32)
                _launch_leaf_otf_receive_fused(
                    pair_deltas=cp.asarray(delta),
                    particle_indices=local_rows[:, None],
                    row_indices=local_rows,
                    incoming_rows=incoming_rows,
                    incoming=incoming_box,
                    out=received,
                    tables=self._receive_tables,
                    occupancy=1,
                    box_nm=n_modes(self._box_order),
                    nmodes=n_modes(self.lmax_out),
                    nrhs=1,
                    cupy=cp,
                    conjugate_radial=bool(self._gpu.k.imag),
                )
                total = self._receive_near(values, owners, active)
                total += received[:, :, 0].astype(self.accum_dtype, copy=False)
                callback(rows, total if device_output else asnumpy(total))

        gpu = self._gpu
        policy = gpu.host_cache_policy
        if gpu.prepared_data.single_level is not None:
            free_bytes = cupy_allocator_memory_info(cp)["effective_free_bytes"]
            budget = _resolve_stream_bytes_budget(
                explicit_budget=policy.leaf_otf_bytes_budget,
                free_bytes=int(free_bytes),
                fraction=_SINGLE_LEVEL_LEAF_OTF_FRACTION_OF_EFFECTIVE_FREE,
                minimum_bytes=_SINGLE_LEVEL_LEAF_OTF_MIN_BYTES,
                maximum_bytes=_SINGLE_LEVEL_LEAF_OTF_MAX_BYTES,
            )
            _apply_single_level_far(
                gpu.prepared_data,
                values,
                aggregation_adjoint_cache=gpu._aggregation_adjoint_cache,
                pair_blocks_scratch=gpu._leaf_otf_pair_blocks_scratch,
                leaf_otf_chunk_leaves=policy.leaf_otf_chunk_leaves,
                leaf_otf_bytes_budget=budget,
                workspace=None,
                cupy=cp,
                receive=receive,
            )
        else:
            multilevel = gpu.prepared_data.multilevel
            assert multilevel is not None
            source_budget = frontier_budget = 0
            if multilevel.leaf_apply_mode == "on_the_fly":
                _, plan, _, _ = _resolve_multilevel_stream_runtime_plan(
                    cp,
                    multilevel=multilevel,
                    nrhs=1,
                    explicit_source_budget=policy.streamed_far_chunk_bytes_budget,
                )
                source_budget = plan.source_outgoing_bytes_budget
                frontier_budget = plan.frontier_bytes_budget
            _apply_multilevel_far(
                gpu.prepared_data,
                values,
                aggregation_adjoint_cache=gpu._aggregation_adjoint_cache,
                pair_blocks_scratch=gpu._leaf_otf_pair_blocks_scratch,
                leaf_otf_chunk_leaves=policy.leaf_otf_chunk_leaves,
                leaf_otf_bytes_budget=None,
                streamed_far_chunk_bytes_budget=source_budget,
                streamed_far_frontier_bytes_budget=frontier_budget,
                workspace=None,
                cupy=cp,
                stream_stats=None,
                receive=receive,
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
