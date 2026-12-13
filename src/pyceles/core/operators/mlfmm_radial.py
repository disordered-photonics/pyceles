"""Setup-only physical query contracts for the exact MLFMM near operator."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy.spatial import cKDTree

from pyceles.core.geometry_bounds import conservative_set_diameter
from pyceles.core.translation import RadialLUT

from .mlfmm_partition import MLFMMPartition, leaf_near_distance_bound
from .radial_policy import NativeRadialInterval


def make_near_radial_lut(
    positions: np.ndarray,
    partition: MLFMMPartition,
    *,
    k: complex,
    max_degree: int,
    dr: float,
) -> RadialLUT:
    """Sample outgoing radial degrees on a grid covering the leaf-near geometry."""
    return RadialLUT(
        max_degree=max_degree,
        k=k,
        r_max=min(conservative_set_diameter(positions), leaf_near_distance_bound(partition)),
        dr=dr or 1e-2 / abs(k),
        dtype=np.complex128,
    )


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
        domain.validate(float(radii.min()), float(radii.max()), context="MLFMM exact-near")
