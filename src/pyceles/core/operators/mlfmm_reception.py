"""Selected regular coefficients from a sampled MLFMM hierarchy."""

from __future__ import annotations

from collections.abc import Iterator
from functools import cached_property

import numpy as np
import numpy.typing as npt

from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles.core.indexing import n_modes
from pyceles.core.translation import RadialLUT, translation_block_rect

from .mlfmm import (
    MLFMMSampledHierarchy,
    _sampled_incoming_directions,
)
from .mlfmm_directional import receive_particle_directions, sampled_particle_basis
from .mlfmm_partition import leaf_reception_schedule
from .mlfmm_radial import make_near_radial_lut
from .radial_policy import NativeRadialInterval
from .reception import ReceivingCallback, _receiving_targets


class _MLFMMReceptionGeometry:
    """Source geometry and near-leaf lookup for selected reception."""

    def __init__(
        self,
        hierarchy: MLFMMSampledHierarchy,
        *,
        lmax_out: int,
        lut_dr: float,
        radial_lut: RadialLUT | None,
    ) -> None:
        if lmax_out < 1:
            raise ValueError("lmax_out must be positive")
        if not np.isfinite(lut_dr) or lut_dr < 0:
            raise ValueError("lut_dr must be finite and nonnegative")
        if radial_lut is not None and radial_lut.k != hierarchy.k:
            raise ValueError("Radial table wavenumber must match the reception wavenumber.")
        self.positions = hierarchy.positions
        self.k = hierarchy.k
        self.partition = hierarchy.partition
        self.centres = np.asarray([leaf.center for leaf in self.partition.leaves])
        self.particle_leaf, self.near_leaves = leaf_reception_schedule(
            self.partition, n_particles=len(self.positions)
        )
        self.max_degree = hierarchy.source_order + lmax_out
        self.lut_dr = lut_dr
        self.radial_lut = radial_lut

    def make_radial_lut(self) -> RadialLUT:
        """Prepare double samples for this receiving order on first near use."""
        if self.radial_lut is not None:
            return self.radial_lut.with_storage(max_degree=self.max_degree, dtype=np.complex128)
        return make_near_radial_lut(
            self.positions, self.partition, k=self.k, max_degree=self.max_degree, dr=self.lut_dr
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
        hierarchy: MLFMMSampledHierarchy,
        *,
        lmax_out: int,
        compute_dtype: npt.DTypeLike,
        accum_dtype: npt.DTypeLike,
        lut_dr: float = 0.0,
        radial_lut: RadialLUT | None = None,
    ) -> None:
        self._geometry = _MLFMMReceptionGeometry(
            hierarchy, lmax_out=lmax_out, lut_dr=lut_dr, radial_lut=radial_lut
        )
        self.lmax_out = lmax_out
        self.compute_dtype, self.accum_dtype = resolve_compute_accum_dtypes(
            compute_dtype=compute_dtype, accum_dtype=accum_dtype
        )
        self.hierarchy = hierarchy
        self._grid = hierarchy.leaf_grid
        self._basis = (
            hierarchy.particle_basis
            if lmax_out == hierarchy.source_order
            else sampled_particle_basis(lmax_out, self._grid.order)[1]
        )

    @cached_property
    def _near_radials(self) -> tuple[RadialLUT, NativeRadialInterval]:
        wide = self._geometry.make_radial_lut()
        native = wide.with_storage(max_degree=wide.max_degree, dtype=self.compute_dtype)
        return wide, NativeRadialInterval.from_lut(native)

    def _near_rows(
        self, outgoing: np.ndarray, active: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        geometry = self._geometry
        positions = geometry.positions
        result = np.zeros((len(targets), n_modes(self.lmax_out)), dtype=self.accum_dtype)
        for row, target in enumerate(targets):
            leaf_id = geometry.particle_leaf[target]
            for source_leaf in geometry.near_leaves[leaf_id]:
                for source in geometry.partition.leaves[source_leaf].particle_indices:
                    if source == target or not active[source]:
                        continue
                    delta = positions[target] - positions[source]
                    distance = float(np.linalg.norm(delta))
                    lut, domain = self._near_radials
                    domain.validate(distance, distance, context="MLFMM exact-near reception")
                    block = translation_block_rect(
                        self.lmax_out,
                        self.hierarchy.source_order,
                        geometry.k,
                        delta,
                        radial_lut=lut,
                    )
                    # Match exact-near compute precision before widening the
                    # products to the requested accumulation precision.
                    block = block.astype(self.compute_dtype, copy=False).astype(
                        self.accum_dtype, copy=False
                    )
                    result[row] += block @ outgoing[source]
        return result

    def iter_apply(
        self, coeffs: np.ndarray, targets: np.ndarray, *, batch_size: int = 128
    ) -> Iterator[tuple[slice, np.ndarray]]:
        """Traverse once, then yield independent selected-row receiving batches."""
        geometry = self._geometry
        targets = _receiving_targets(targets, len(geometry.positions), batch_size)
        source = np.asarray(coeffs).reshape(
            len(geometry.positions), n_modes(self.hierarchy.source_order)
        )
        if not len(targets):
            return
        incoming = _sampled_incoming_directions(x=source[..., None], operators=self.hierarchy)
        near_source = np.asarray(source, dtype=self.compute_dtype).astype(
            self.accum_dtype, copy=False
        )
        active = np.any(near_source != 0, axis=1)
        for start in range(0, len(targets), batch_size):
            rows = slice(start, min(start + batch_size, len(targets)))
            selected = targets[rows]
            leaf_ids = geometry.particle_leaf[selected]
            # The sampled translator already owns quadrature weights.
            # Conjugating k selects physical G(conj(k)).H reception.
            received = receive_particle_directions(
                incoming,
                geometry.centres[leaf_ids] - geometry.positions[selected],
                leaf_ids,
                self._basis,
                self._grid.directions,
                k=geometry.k.conjugate(),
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
