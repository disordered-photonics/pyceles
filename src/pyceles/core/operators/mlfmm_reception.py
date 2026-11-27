"""Higher-order selected reception from a solved-order MLFMM hierarchy."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import numpy.typing as npt

from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles.core.indexing import n_modes
from pyceles.core.translation import RadialLUT, translation_ab5_table, translation_block_rect

from .mlfmm import (
    MLFMMCouplingOperator,
    MLFMMSingleLevelOperators,
    _build_numpy_leaf_apply_groups_otf,
    _leaf_translation_blocks_from_pair_deltas,
    _multilevel_incoming_box,
    _single_level_incoming_box,
)
from .mode_metadata import mode_reverse_m_indices
from .reception import ReceivingCallback, _receiving_targets


class MLFMMRegularReception:
    """Receive selected regular coefficients without changing source truncation.

    Aggregation and multilevel propagation reuse the original source-order
    maps. Only particle reception and exact leaf-near translations use the
    requested output order. The hierarchy is traversed once per evaluation;
    target batches bound the additional receiving workspace.
    """

    def __init__(
        self,
        coupling: MLFMMCouplingOperator,
        *,
        lmax_out: int,
        accum_dtype: npt.DTypeLike,
    ) -> None:
        if lmax_out < 1:
            raise ValueError("lmax_out must be positive")
        self.coupling = coupling
        self.lmax_out = lmax_out
        _, self.accum_dtype = resolve_compute_accum_dtypes(
            compute_dtype=coupling.near_dtype, accum_dtype=accum_dtype
        )
        operators = (
            coupling.single_level if coupling.single_level is not None else coupling.multilevel
        )
        if operators is None:
            raise ValueError("MLFMM reception requires a prepared sampled hierarchy")
        if not operators.leaf_groups and not operators.aggregation:
            # Geometry-only staging omits both source and receiver maps. A
            # compact source-order schedule suffices for the NumPy OTF path.
            operators = replace(
                operators,
                leaf_groups=_build_numpy_leaf_apply_groups_otf(
                    lmax=coupling.lmax,
                    positions=coupling.positions,
                    partition=operators.partition,
                ),
                leaf_apply_mode="on_the_fly",
            )
        self._operators = operators
        partition = self._operators.partition
        self._box_order = (
            self._operators.box_order
            if isinstance(self._operators, MLFMMSingleLevelOperators)
            else self._operators.levels[self._operators.leaf_level].box_order
        )
        self._particle_leaf = np.empty(len(coupling.positions), dtype=np.intp)
        self._centres = np.asarray([leaf.center for leaf in partition.leaves], dtype=float)
        for leaf in partition.leaves:
            self._particle_leaf[leaf.particle_indices] = leaf.id
        neighbours: list[set[int]] = [set() for _ in partition.leaves]
        for first, second in partition.leaf_near_pairs:
            neighbours[first].add(second)
            neighbours[second].add(first)
        self._near_leaves = tuple(tuple(sorted(items)) for items in neighbours)
        full_order = max(coupling.lmax, lmax_out)
        base = coupling.radial_lut
        self._near_lut = (
            base
            if base.lmax >= full_order
            else RadialLUT(
                full_order, coupling.k, float(base.r_grid[-1]), base.dr, dtype=base.dtype
            )
        )
        self._near_ab5 = translation_ab5_table(full_order, dtype=np.complex128)

    def _near_rows(
        self, outgoing: np.ndarray, active: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        coupling = self.coupling
        positions = coupling.positions
        result = np.zeros((len(targets), n_modes(self.lmax_out)), dtype=self.accum_dtype)
        partition = self._operators.partition
        for row, target in enumerate(targets):
            leaf_id = self._particle_leaf[target]
            for source_leaf in self._near_leaves[leaf_id]:
                for source in partition.leaves[source_leaf].particle_indices:
                    if source == target or not active[source]:
                        continue
                    delta = positions[target] - positions[source]
                    distance = float(np.linalg.norm(delta))
                    self._near_lut.validate_interval(distance, distance)
                    block = translation_block_rect(
                        self.lmax_out,
                        coupling.lmax,
                        coupling.k,
                        delta,
                        ab5=self._near_ab5,
                        radial_lut=self._near_lut,
                    )
                    # Match exact-near compute precision before widening the
                    # products to the requested accumulation precision.
                    block = block.astype(coupling.near_dtype, copy=False).astype(
                        self.accum_dtype, copy=False
                    )
                    result[row] += block @ outgoing[source]
        return result

    def iter_apply(
        self, coeffs: np.ndarray, targets: np.ndarray, *, batch_size: int = 128
    ) -> Iterator[tuple[slice, np.ndarray]]:
        """Traverse once, then yield independent selected-row receiving batches."""
        coupling = self.coupling
        targets = _receiving_targets(targets, len(coupling.positions), batch_size)
        source = np.asarray(coeffs).reshape(len(coupling.positions), n_modes(coupling.lmax))
        if not len(targets):
            return
        if isinstance(self._operators, MLFMMSingleLevelOperators):
            incoming = _single_level_incoming_box(
                lmax=coupling.lmax,
                k=coupling.k,
                positions=coupling.positions,
                x=source,
                operators=self._operators,
                radial_lut=coupling.radial_lut,
                far_out_dtype=np.dtype(coupling.far_dtype),
            )
        else:
            incoming = _multilevel_incoming_box(
                lmax=coupling.lmax,
                k=coupling.k,
                positions=coupling.positions,
                x=source,
                operators=self._operators,
                radial_lut=coupling.radial_lut,
                far_out_dtype=np.dtype(coupling.far_dtype),
            )
        near_source = np.asarray(source, dtype=coupling.near_dtype).astype(
            self.accum_dtype, copy=False
        )
        active = np.any(near_source != 0, axis=1)
        for start in range(0, len(targets), batch_size):
            rows = slice(start, min(start + batch_size, len(targets)))
            selected = targets[rows]
            leaf_ids = self._particle_leaf[selected]
            blocks = _leaf_translation_blocks_from_pair_deltas(
                lmax_out=self._box_order,
                lmax_in=self.lmax_out,
                k=coupling.k,
                pair_deltas=self._centres[leaf_ids] - coupling.positions[selected],
                radial_lut=coupling.radial_lut,
                dtype=np.dtype(coupling.far_dtype),
            )
            local = incoming[leaf_ids]
            if coupling.k.imag == 0:
                # Conjugate the vectors rather than duplicating the much
                # larger translation tensor, as in the ordinary receiver.
                received = np.einsum("bmn,bm->bn", blocks, local.conj(), optimize=True)
                np.conjugate(received, out=received)
            else:
                # Physical reception is J_particle G.T J_box, not G.H, for
                # complex k. J reverses m within each (tau,l) block.
                received = np.einsum(
                    "bmn,bm->bn",
                    blocks,
                    local[:, mode_reverse_m_indices(self._box_order)],
                    optimize=True,
                )[:, mode_reverse_m_indices(self.lmax_out)]
            result = received.astype(self.accum_dtype, copy=False)
            result += self._near_rows(near_source, active, selected)
            yield rows, result

    def visit_batches(
        self,
        coeffs: np.ndarray,
        targets: np.ndarray,
        callback: ReceivingCallback,
        *,
        batch_size: int = 128,
    ) -> None:
        """Consume each selected batch without retaining receiving fields."""
        for rows, received in self.iter_apply(coeffs, targets, batch_size=batch_size):
            callback(rows, received)

    def apply(self, coeffs: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Return all requested rows as one independently owned result."""
        chunk = next(self.iter_apply(coeffs, targets, batch_size=max(1, np.size(targets))), None)
        if chunk is not None:
            return chunk[1]
        return np.zeros((0, n_modes(self.lmax_out)), dtype=self.accum_dtype)
