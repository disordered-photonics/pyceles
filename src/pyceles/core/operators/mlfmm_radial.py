"""Setup-only physical query contracts for the exact MLFMM near operator."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from pyceles.core.geometry_bounds import conservative_set_diameter
from pyceles.core.translation import RadialLUT

from .mlfmm_partition import MLFMMPartition, leaf_near_distance_bound


def _near_distance_batches(
    positions: np.ndarray, partition: MLFMMPartition
) -> Iterator[np.ndarray]:
    """Enumerate unordered leaf-near work in bounded particle-pair tiles.

    Reciprocal translations have the same radius. Self-leaf Cartesian products
    include both orientations but exclude only identical particle IDs.
    """
    cap = 65536
    sizes = np.asarray([leaf.particle_indices.size for leaf in partition.leaves], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    particles = np.concatenate([leaf.particle_indices for leaf in partition.leaves])
    for start in range(0, len(partition.leaf_near_pairs), cap):
        pairs = np.asarray(partition.leaf_near_pairs[start : start + cap], dtype=np.int64)
        first, second = pairs.T
        counts = sizes[first] * sizes[second]
        ends = np.cumsum(counts)
        starts = ends - counts
        for lo in range(0, int(ends[-1]), cap):
            ordinal = np.arange(lo, min(lo + cap, int(ends[-1])), dtype=np.int64)
            row = np.searchsorted(ends, ordinal, side="right")
            local = ordinal - starts[row]
            width = sizes[second[row]]
            i = particles[offsets[first[row]] + local // width]
            j = particles[offsets[second[row]] + local % width]
            distinct = i != j
            if np.any(distinct):
                delta = positions[i[distinct]] - positions[j[distinct]]
                yield np.linalg.norm(delta, axis=1)


@dataclass(frozen=True)
class NativeRadialInterval:
    """Conservative physical interval for the native real-precision lookup."""

    lower: float
    upper: float
    dtype: np.dtype

    @classmethod
    def from_lut(cls, lut: RadialLUT) -> NativeRadialInterval:
        """Enclose native radius/index rounding without emulating CUDA.

        Kernels narrow displacements (not absolute positions), form a squared
        norm, take a square root and multiply by the rounded inverse step.
        Keep these operations in a conservative normal range and allow for
        fused or unfused arithmetic. Guard padding and upper-end clamping
        tolerate one adjacent index interval of rounding at physical endpoints.
        This does not authorize physical queries into the padded prefix.
        """
        real = np.empty((), dtype=lut.dtype).real.dtype
        info = np.finfo(real)
        if not float(info.tiny) <= lut._inv_dr <= float(info.max):
            raise ValueError("MLFMM radial inverse spacing is outside the native normal range.")
        inverse = float(real.type(lut._inv_dr))
        margin = 16 * float(info.eps)
        first = int(lut._first_hankel_indices.max())
        lower = max(
            lut.minimum_hankel_radius,
            2 * np.sqrt(float(info.tiny)),
            (first - 1) / (inverse * (1 - margin)),
        )
        upper = min(
            float(lut.r_grid[-1]),
            np.sqrt(float(info.max)) / 2,
            min(lut._last_index + 1, np.iinfo(np.int32).max - 1) / (inverse * (1 + margin)),
        )
        return cls(float(lower), float(upper), lut.dtype)

    def contains(self, lower: float, upper: float) -> bool:
        return self.lower <= lower <= upper <= self.upper

    def validate(self, lower: float, upper: float) -> None:
        if not self.contains(lower, upper):
            raise ValueError(
                f"MLFMM exact-near radial query interval [{lower:.9g}, {upper:.9g}] "
                f"is outside the safely representable {self.dtype} lookup interval "
                f"[{self.lower:.9g}, {self.upper:.9g}] "
                "(including native index rounding). Choose a radial grid and "
                "compute precision that safely cover the exact-near radii."
            )


def validate_near_radial_queries(
    lut: RadialLUT, positions: np.ndarray, partition: MLFMMPartition
) -> None:
    """Certify the exact near schedule without an all-pairs distance array.

    A global nearest-neighbour lower bound and geometric upper bound suffice
    for ordinary setups. If either is inconclusive, inspect only actual near
    pairs: an unrelated far pair or a loose geometric bound cannot reject a
    configuration. No query means no interval to validate.
    """
    pts = np.asarray(positions, dtype=np.float64)
    if len(pts) < 2:
        return
    if not np.all(np.isfinite(pts)):
        raise ValueError("MLFMM near positions must be finite.")
    domain = NativeRadialInterval.from_lut(lut)
    distances, _ = cKDTree(pts).query(pts, k=[2])
    lower = float(distances.min())
    upper = min(conservative_set_diameter(pts), leaf_near_distance_bound(partition))
    if domain.contains(lower, upper):
        return
    for radii in _near_distance_batches(pts, partition):
        domain.validate(float(radii.min()), float(radii.max()))
