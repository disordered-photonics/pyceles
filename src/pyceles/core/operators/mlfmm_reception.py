"""Selected regular coefficients from a sampled MLFMM hierarchy."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles.core.indexing import n_modes
from pyceles.core.translation import RadialLUT, translation_ab5_table, translation_block_rect

from .mlfmm import (
    MLFMMCouplingOperator,
    MLFMMSingleLevelOperators,
    _multilevel_incoming_directions,
    _single_level_incoming_directions,
)
from .mlfmm_directional import receive_particle_directions, sampled_particle_basis
from .mlfmm_partition import leaf_near_distance_bound
from .reception import ReceivingCallback, _receiving_targets


def _near_reception_radial_lut(
    coupling: MLFMMCouplingOperator,
    lmax_out: int,
    *,
    dtype: npt.DTypeLike,
) -> RadialLUT:
    """Share adequate radial samples, otherwise extend only leaf-near work.

    A different storage dtype needs its own finite-prefix guard. In
    particular, narrowing double-precision samples during upload would not
    preserve the representable-radius bound of a complex64 receiving table.
    """
    full_order = max(coupling.lmax, lmax_out)
    base = coupling.radial_lut
    if base.lmax >= full_order and base.dtype == np.dtype(dtype):
        return base
    return RadialLUT(
        full_order,
        coupling.k,
        min(float(base.r_grid[-1]), leaf_near_distance_bound(coupling.resolved_plan.partition)),
        base.dr,
        interpolation=base.interpolation,
        dtype=dtype,
    )


class MLFMMRegularReception:
    """Receive selected regular coefficients without changing source truncation.

    Particle radiation patterns and multilevel propagation retain the source
    truncation. Reception contracts the incoming angular fields at the
    requested output order, with exact translations for leaf-near pairs. The
    hierarchy is traversed once per evaluation; target batches bound the
    additional receiving workspace.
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
        self._operators = operators
        partition = self._operators.partition
        self._grid = (
            self._operators.grid
            if isinstance(self._operators, MLFMMSingleLevelOperators)
            else self._operators.levels[self._operators.leaf_level].grid
        )
        self._basis = (
            self._operators.particle_basis
            if lmax_out == coupling.lmax
            else sampled_particle_basis(lmax_out, self._grid.order)[1]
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
        self._near_lut = _near_reception_radial_lut(
            coupling, lmax_out, dtype=coupling.radial_lut.dtype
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
            incoming = _single_level_incoming_directions(
                k=coupling.k,
                x=source,
                operators=self._operators,
                far_out_dtype=np.dtype(coupling.far_dtype),
            )
        else:
            incoming = _multilevel_incoming_directions(
                k=coupling.k,
                x=source,
                operators=self._operators,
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
            # The sampled translator already owns quadrature weights.
            # Conjugating k selects physical G(conj(k)).H reception.
            received = receive_particle_directions(
                incoming,
                self._centres[leaf_ids] - coupling.positions[selected],
                leaf_ids,
                self._basis,
                self._grid.directions,
                k=np.conj(coupling.k),
            )[:, :, 0]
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
