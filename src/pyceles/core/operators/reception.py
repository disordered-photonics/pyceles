"""Selected finite-particle regular reception with independent input/output orders."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles._optional import asnumpy, import_cupy, is_cupy_array
from pyceles.core.geometry_bounds import (
    conservative_cross_set_max_distance,
    snapshot_particle_positions,
)
from pyceles.core.indexing import n_modes
from pyceles.core.radial import passive_wavenumber
from pyceles.core.translation import RadialLUT, translation_block_rect

from .coupling_pairwise_cupy import CuPyPairwiseCouplingOperator
from .radial_policy import NativeRadialInterval

ReceivingCallback = Callable[[slice | np.ndarray, Any], None]


class RegularReception(Protocol):
    """Selected regular coefficients with bounded, independently owned outputs."""

    def apply(self, coeffs: Any, targets: np.ndarray) -> Any: ...

    def visit_batches(
        self,
        coeffs: Any,
        targets: np.ndarray,
        callback: ReceivingCallback,
        *,
        batch_size: int = 128,
    ) -> None: ...


def _receiving_targets(targets: np.ndarray, count: int, batch_size: int) -> np.ndarray:
    """Validate selected rows consistently across receiving methods."""
    indices = np.asarray(targets)
    if indices.ndim != 1:
        raise ValueError("reception targets must be a one-dimensional index vector")
    if not indices.size:
        indices = np.empty(0, dtype=np.intp)
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("reception targets must contain integers")
    if np.any(indices < 0) or np.any(indices >= count):
        raise IndexError("reception targets must be valid particle indices")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return indices


class PairwiseRegularReception:
    """Reusable outgoing-to-regular reception at selected particle centres.

    Sources remain global; each selected target excludes only its own index.
    Target order and repeats are preserved. Geometry is snapshotted at
    construction; caller-owned coefficients are neither retained nor modified.
    With separate ``points``, target indices refer to that array and no source
    origin is omitted; such points must be distinct from the source centres.
    """

    def __init__(
        self,
        positions: np.ndarray,
        *,
        lmax_out: int,
        lmax_in: int,
        k: complex,
        lut_dr: float,
        compute_dtype: npt.DTypeLike,
        accum_dtype: npt.DTypeLike,
        backend: str = "numpy",
        points: np.ndarray | None = None,
    ) -> None:
        if backend not in {"numpy", "cupy"}:
            raise ValueError("backend must be 'numpy' or 'cupy'")
        if lmax_out < 1 or lmax_in < 1:
            raise ValueError("reception orders must be positive")
        if not np.isfinite(lut_dr) or lut_dr < 0:
            raise ValueError("lut_dr must be finite and nonnegative")
        self.positions = snapshot_particle_positions(positions)
        self.points = (
            self.positions if points is None else snapshot_particle_positions(points, name="points")
        )
        self._same_centres = points is None
        self.lmax_out, self.lmax_in = lmax_out, lmax_in
        self.k = passive_wavenumber(k)
        self.dr = 1e-2 / abs(self.k) if lut_dr == 0 else lut_dr
        self.compute_dtype, self.accum_dtype = resolve_compute_accum_dtypes(
            compute_dtype=compute_dtype, accum_dtype=accum_dtype
        )
        self.backend = backend
        self._tree: cKDTree | None = None
        self._prepared: (
            tuple[RadialLUT, NativeRadialInterval | None, CuPyPairwiseCouplingOperator | None]
            | None
        ) = None

    def _prepare(
        self, targets: np.ndarray
    ) -> tuple[RadialLUT, CuPyPairwiseCouplingOperator | None]:
        """Grow the shared grid to cover the selected target set."""
        if self._tree is None:
            self._tree = cKDTree(self.positions)
        points = self.points[targets]
        distances, _ = self._tree.query(points, k=[2] if self._same_centres else [1])
        lower = float(distances.min())
        upper = conservative_cross_set_max_distance(points, self.positions)
        prepared = self._prepared
        grow = prepared is None or upper > prepared[0].r_grid[-1]
        if grow:
            lut = RadialLUT(
                self.lmax_out + self.lmax_in,
                self.k,
                upper,
                self.dr,
                dtype=self.compute_dtype,
            )
            domain = NativeRadialInterval.from_lut(lut) if self.backend == "cupy" else None
            coupling = None
        else:
            assert prepared is not None
            lut, domain, coupling = prepared
        if domain is None:
            lut.validate_interval(lower, upper)
        else:
            domain.validate(lower, upper, context="Pairwise reception")
        if grow:
            if self.backend == "cupy":
                coupling = CuPyPairwiseCouplingOperator(
                    self.lmax_in,
                    self.k,
                    self.positions,
                    lut,
                    self.compute_dtype,
                    lmax_out=self.lmax_out,
                )
            self._prepared = lut, domain, coupling
        return lut, coupling

    def iter_apply(
        self, coeffs: Any, targets: np.ndarray, *, batch_size: int = 128
    ) -> Iterator[tuple[slice, Any]]:
        """Yield bounded selected-row chunks and upload source coefficients once.

        CuPy input on the CuPy backend keeps outputs on device. Host input
        returns host arrays, matching the pairwise operator's selected action.
        NumPy contracts rectangular blocks. CuPy fuses rectangular translation
        with the contraction.
        """
        targets = _receiving_targets(targets, len(self.points), batch_size)
        if not targets.size:
            return
        device_output = self.backend == "cupy" and is_cupy_array(coeffs)
        xp = import_cupy()[0] if self.backend == "cupy" else np
        values = xp.asarray(
            coeffs if self.backend == "cupy" else asnumpy(coeffs), dtype=self.compute_dtype
        )
        values = values.reshape(len(self.positions), n_modes(self.lmax_in))
        # No sources, or just the excluded self source, means no queries.
        # Do not prepare angular tables or a device operator for a zero action.
        if not len(self.positions) or (self._same_centres and len(self.positions) == 1):
            for start in range(0, len(targets), batch_size):
                rows = slice(start, min(start + batch_size, len(targets)))
                received = xp.zeros(
                    (len(targets[rows]), n_modes(self.lmax_out)), dtype=self.accum_dtype
                )
                yield rows, received if device_output else asnumpy(received)
            return
        lut, coupling = self._prepare(targets)
        if coupling is None:
            values = values.astype(self.accum_dtype, copy=False)
        for start in range(0, len(targets), batch_size):
            rows = slice(start, min(start + batch_size, len(targets)))
            selected = targets[rows]
            if coupling is not None:
                received = coupling._apply_gpu(
                    values.reshape(-1),
                    targets=selected if self._same_centres else None,
                    points=None if self._same_centres else self.points[selected],
                    accum_dtype=self.accum_dtype,
                )
                received = received.reshape(len(selected), n_modes(self.lmax_out))
                yield rows, received if device_output else asnumpy(received)
            else:
                received = np.zeros((len(selected), n_modes(self.lmax_out)), dtype=self.accum_dtype)
                for row, target in enumerate(selected):
                    for source in range(len(self.positions)):
                        if not self._same_centres or source != target:
                            block = translation_block_rect(
                                self.lmax_out,
                                self.lmax_in,
                                self.k,
                                self.points[target] - self.positions[source],
                                radial_lut=lut,
                                dtype=self.compute_dtype,
                            )
                            received[row] += (
                                block.astype(self.accum_dtype, copy=False) @ values[source]
                            )
                yield rows, received

    def apply(self, coeffs: Any, targets: np.ndarray) -> Any:
        """Return all requested rows as one independently owned result."""
        chunk = next(self.iter_apply(coeffs, targets, batch_size=max(1, np.size(targets))), None)
        if chunk is not None:
            return chunk[1]
        xp = import_cupy()[0] if self.backend == "cupy" and is_cupy_array(coeffs) else np
        return xp.zeros((0, n_modes(self.lmax_out)), dtype=self.accum_dtype)

    def visit_batches(
        self,
        coeffs: Any,
        targets: np.ndarray,
        callback: ReceivingCallback,
        *,
        batch_size: int = 128,
    ) -> None:
        """Consume selected regular fields without retaining receiving batches."""
        for rows, received in self.iter_apply(coeffs, targets, batch_size=batch_size):
            callback(rows, received)
