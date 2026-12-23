"""Uniform occupied-leaf partition helpers for pyceles MLFMM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyceles.core.geometry_bounds import finite_cartesian_positions

Array = np.ndarray


@dataclass(frozen=True)
class MLFMMBox:
    """One occupied box in the uniform MLFMM hierarchy."""

    id: int
    level: int
    grid_index: tuple[int, int, int]
    center: Array
    half_size: float
    particle_indices: Array
    max_radius: float

    @property
    def side_length(self) -> float:
        """Return the Cartesian side length of this occupied cube."""
        return 2.0 * float(self.half_size)


@dataclass(frozen=True)
class MLFMMPartition:
    """Canonical particle ownership and sparse near pairs at the leaf level."""

    root_center: Array
    root_half_size: float
    depth: int
    leaves: tuple[MLFMMBox, ...]
    leaf_near_pairs: tuple[tuple[int, int], ...]

    @property
    def root_side_length(self) -> float:
        """Return the root cube side length."""
        return 2.0 * float(self.root_half_size)

    @property
    def leaf_side_length(self) -> float:
        """Return the uniform leaf cube side length."""
        return self.root_side_length / (1 << self.depth)


def _validate_positions(positions: Array) -> Array:
    return finite_cartesian_positions(positions)


def _validate_radii(radii: Array, *, n_particles: int) -> Array:
    arr = np.asarray(radii, dtype=float).reshape(-1)
    if arr.size != n_particles:
        raise ValueError(
            "particle_circumscribing_radii must match positions.shape[0]. "
            f"Got {arr.size} vs {n_particles}."
        )
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("particle_circumscribing_radii must be finite and non-negative.")
    return arr


def root_cube(positions: Array) -> tuple[Array, float]:
    """Return the cubic root bounding box that encloses all particle centers."""

    pts = finite_cartesian_positions(positions)
    if pts.shape[0] == 0:
        return np.zeros((3,), dtype=float), 0.5

    mins = np.min(pts, axis=0)
    maxs = np.max(pts, axis=0)
    center = 0.5 * (mins + maxs)
    half_size = 0.5 * float(np.max(maxs - mins))
    # This relative padding also shifts interior subdivision planes. A
    # one-ulp expansion can round away during cell indexing, changing the
    # ownership of boundary-aligned particles under a change of units.
    # Only degenerate extents need a dimensional fallback.
    half_size = half_size * (1.0 + 1e-12) if half_size > 0 else 0.5
    return np.asarray(center, dtype=float), half_size


def uniform_box_coords(
    positions: Array,
    *,
    root_center: Array,
    root_half_size: float,
    depth: int,
) -> Array:
    """Map particle centers to one uniform-grid box coordinate per level."""

    pts = _validate_positions(positions)
    depth_i = int(depth)
    if depth_i < 0:
        raise ValueError(f"depth must be >= 0. Got {depth}.")
    cells_per_axis = 1 << depth_i
    mins = np.asarray(root_center, dtype=float) - float(root_half_size)
    cell_side = (2.0 * float(root_half_size)) / float(cells_per_axis)
    coords = np.floor((pts - mins[None, :]) / cell_side).astype(np.int64)
    return np.clip(coords, 0, cells_per_axis - 1)


def build_uniform_mlfmm_partition(
    positions: Array,
    *,
    particle_circumscribing_radii: Array,
    depth: int,
) -> MLFMMPartition:
    """Build the occupied leaves for one selected depth.

    Sampled ancestors are derived from the integer leaf coordinates by the
    far hierarchy builder; particle membership is needed only at the leaves.
    """

    pts = _validate_positions(positions)
    radii = _validate_radii(particle_circumscribing_radii, n_particles=pts.shape[0])
    depth_i = int(depth)
    if depth_i < 0:
        raise ValueError(f"depth must be >= 0. Got {depth}.")

    root_center, root_half_size = root_cube(pts)
    coords = uniform_box_coords(
        pts,
        root_center=root_center,
        root_half_size=root_half_size,
        depth=depth_i,
    )
    cells_per_axis = 1 << depth_i
    cell_side = (2.0 * float(root_half_size)) / float(cells_per_axis)
    half_size = 0.5 * cell_side
    mins = np.asarray(root_center, dtype=float) - float(root_half_size)

    coord_to_indices: dict[tuple[int, int, int], list[int]] = {}
    for particle_index, coord in enumerate(coords):
        key = (int(coord[0]), int(coord[1]), int(coord[2]))
        coord_to_indices.setdefault(key, []).append(int(particle_index))

    leaves: list[MLFMMBox] = []
    for box_id, key in enumerate(sorted(coord_to_indices)):
        particle_indices = np.asarray(coord_to_indices[key], dtype=np.int64)
        center = mins + (np.asarray(key, dtype=float) + 0.5) * cell_side
        leaves.append(
            MLFMMBox(
                id=box_id,
                level=depth_i,
                grid_index=key,
                center=np.asarray(center, dtype=float),
                half_size=float(half_size),
                particle_indices=particle_indices,
                max_radius=float(np.max(radii[particle_indices])) if particle_indices.size else 0.0,
            )
        )
    leaf_near_pairs = build_leaf_near_pairs(leaves)
    return MLFMMPartition(
        root_center=np.asarray(root_center, dtype=float),
        root_half_size=float(root_half_size),
        depth=depth_i,
        leaves=tuple(leaves),
        leaf_near_pairs=leaf_near_pairs,
    )


def build_leaf_near_pairs(
    leaves: tuple[MLFMMBox, ...] | list[MLFMMBox],
) -> tuple[tuple[int, int], ...]:
    """Enumerate unordered Chebyshev-near leaf pairs with the 27-cell stencil.

    Far interactions belong to the sampled operators' per-level offset batches,
    not the partition; no quadratic global far-pair list is constructed.
    """

    leaves_seq = tuple(leaves)
    if not leaves_seq:
        return ()

    coord_to_leaf: dict[tuple[int, int, int], int] = {}
    for i, leaf in enumerate(leaves_seq):
        coord_to_leaf[leaf.grid_index] = int(i)

    near_pairs: list[tuple[int, int]] = []
    for i, leaf in enumerate(leaves_seq):
        xi, yi, zi = leaf.grid_index
        near_pairs.append((i, i))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    j = coord_to_leaf.get((xi + dx, yi + dy, zi + dz))
                    if j is None or int(j) <= i:
                        continue
                    near_pairs.append((i, int(j)))

    return tuple(near_pairs)


def leaf_reception_schedule(
    partition: MLFMMPartition, *, n_particles: int
) -> tuple[Array, tuple[Array, ...]]:
    """Map target particles to leaves and list their exact-near source leaves.

    The canonical unordered pairs are emitted in increasing first/second
    order, with one self pair per leaf. Expanding reciprocity therefore gives
    increasing, duplicate-free neighbours without another sort or set.
    Both receiving backends use these host-only indices.
    """
    if len(partition.leaves) > np.iinfo(np.int32).max + 1:
        raise ValueError("MLFMM leaf IDs do not fit int32.")
    particle_leaf = np.empty(n_particles, dtype=np.int32)
    neighbours: list[list[int]] = [[] for _ in partition.leaves]
    for leaf in partition.leaves:
        particle_leaf[leaf.particle_indices] = leaf.id
    for first, second in partition.leaf_near_pairs:
        neighbours[first].append(second)
        if first != second:
            neighbours[second].append(first)
    return particle_leaf, tuple(np.asarray(row, dtype=np.int32) for row in neighbours)


def validate_leaf_size_floor(
    partition: MLFMMPartition,
    *,
    leaf_size_radius_factor: float = 4.0,
) -> None:
    """Reject occupied leaves that are too small for local circumscribing radii."""

    factor = float(leaf_size_radius_factor)
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError(
            f"leaf_size_radius_factor must be finite and > 0. Got {leaf_size_radius_factor!r}."
        )

    for leaf in partition.leaves:
        min_side = factor * float(leaf.max_radius)
        if leaf.side_length < min_side:
            raise ValueError(
                "Uniform MLFMM leaf size floor violated for occupied leaf "
                f"{leaf.grid_index} at depth {leaf.level}: "
                f"leaf_side={leaf.side_length:.6g} < {factor:.6g} * "
                f"max_radius_in_leaf={leaf.max_radius:.6g}."
            )


def leaf_near_distance_bound(partition: MLFMMPartition) -> float:
    """Bound centre-to-centre distances for every leaf-near particle pair.

    Each occupied cube contributes its full circumscribing radius. This is a
    geometric radial-table bound, independent of angular truncation estimates.
    """
    if not partition.leaf_near_pairs:
        return 0.0
    # All leaves have one side length and near offsets have components in
    # {-1, 0, 1}. Use integer offsets rather than subtracting absolute centres.
    # The largest squared offset is at most three; stop as soon as it occurs.
    coords = np.asarray([leaf.grid_index for leaf in partition.leaves], dtype=np.int64)
    max_offset_squared = 0
    pair_batch_size = 65536
    for start in range(0, len(partition.leaf_near_pairs), pair_batch_size):
        pairs = np.asarray(
            partition.leaf_near_pairs[start : start + pair_batch_size], dtype=np.intp
        )
        offsets = coords[pairs[:, 0]] - coords[pairs[:, 1]]
        max_offset_squared = max(max_offset_squared, int(np.max(np.sum(offsets * offsets, axis=1))))
        if max_offset_squared == 3:
            break
    return float(partition.leaf_side_length * (np.sqrt(max_offset_squared) + np.sqrt(3.0)))


__all__ = [
    "MLFMMBox",
    "MLFMMPartition",
    "build_leaf_near_pairs",
    "build_uniform_mlfmm_partition",
    "leaf_near_distance_bound",
    "root_cube",
    "uniform_box_coords",
    "validate_leaf_size_floor",
]
