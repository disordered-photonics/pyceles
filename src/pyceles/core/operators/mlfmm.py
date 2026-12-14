"""Plan-resolution helpers for the pyceles-native MLFMM coupling backend."""

from __future__ import annotations

import math
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from itertools import pairwise, product
from time import perf_counter
from typing import Literal

import numpy as np
from tqdm.auto import tqdm

from pyceles._arrays import expose_read_only_view
from pyceles.core.geometry_bounds import (
    conservative_set_diameter,
    finite_cartesian_positions,
    snapshot_particle_positions,
)
from pyceles.core.indexing import n_modes, particle_states
from pyceles.core.radial import passive_wavenumber, sph_hankel1
from pyceles.core.translation import (
    RadialLUT,
    translation_ab5_table,
    translation_block,
)

from .base import CouplingOperator
from .coupling_pairwise import PairwiseCouplingOperator
from .mlfmm_directional import (
    MLFMMDirectionalGrid,
    directional_grid,
    directional_transfer,
    emit_particle_directions,
    receive_particle_directions,
    sampled_particle_basis,
)
from .mlfmm_partition import (
    MLFMMBox,
    MLFMMPartition,
    build_uniform_mlfmm_partition,
    root_cube,
    uniform_box_coords,
    validate_leaf_size_floor,
)
from .mlfmm_radial import make_near_radial_lut, validate_near_radial_queries
from .mlfmm_transfer import DirectionalTransfer, apply_directional_transfer

MLFMMStage = Literal["direct", "single_level", "multilevel"]
COMPLEX128_DTYPE = np.dtype(np.complex128)
_FIRST_FAR_LEVEL = 2
_DEFAULT_MLFMM_ACCURACY_LEVEL = 3
_DEFAULT_MLFMM_ORDER_ADDITIVE = 2
_DEFAULT_MLFMM_ANGULAR_GRID_FACTOR = 1.0
# Linear heuristic mapping accuracy level to the small-ka order floor.
_ROKHLIN_MINIMUM_ORDER_FLOOR = 3
_ROKHLIN_MINIMUM_ORDER_SLOPE = 5.5
_ROKHLIN_MINIMUM_ORDER_INTERCEPT = -3.9


@dataclass(frozen=True)
class MLFMMOptions:
    """Hierarchy and accuracy controls for sampled MLFMM.

    Occupancy and depth determine the boxes; their actual size is constrained
    by particle support. ``accuracy_level`` and ``order_additive`` select one
    translation cutoff from the face diagonal and the small-box order floor.
    They are not independent error certificates. ``angular_grid_factor`` refines the
    sampled spectrum. Adjacent levels use global Fourier/polar resampling.
    Every far-ownership level from two through the leaves is included.
    """

    max_leaf_particles: int = 8
    max_depth: int = 12
    leaf_size_radius_factor: float = 4.0
    accuracy_level: int = _DEFAULT_MLFMM_ACCURACY_LEVEL
    order_additive: int = _DEFAULT_MLFMM_ORDER_ADDITIVE
    collect_stream_stats: bool = False
    angular_grid_factor: float = _DEFAULT_MLFMM_ANGULAR_GRID_FACTOR


@dataclass(frozen=True)
class MLFMMResolvedPlan:
    """Structured runtime metadata for the resolved MLFMM stage and partition."""

    depth_from_occupancy: int
    depth_from_size_floor: int
    max_depth: int
    max_leaf_particles: int
    leaf_size_radius_factor: float
    partition: MLFMMPartition

    @property
    def selected_depth(self) -> int:
        return self.partition.depth

    @property
    def stage(self) -> MLFMMStage:
        return select_mlfmm_stage(self.partition.depth)

    @property
    def root_side_length(self) -> float:
        return self.partition.root_side_length

    @property
    def leaf_side_length(self) -> float:
        return self.partition.leaf_side_length

    @property
    def max_global_radius(self) -> float:
        return max((leaf.max_radius for leaf in self.partition.leaves), default=0.0)

    @property
    def occupied_leaf_count(self) -> int:
        return len(self.partition.leaves)

    @property
    def max_particles_per_leaf(self) -> int:
        return max((leaf.particle_indices.size for leaf in self.partition.leaves), default=0)

    def summary(self) -> dict[str, int | float | str]:
        """Return a compact stage/partition summary in the canonical MLFMM vocabulary."""

        return {
            "stage": str(self.stage),
            "selected_depth": int(self.selected_depth),
            "depth_from_occupancy": int(self.depth_from_occupancy),
            "depth_from_size_floor": int(self.depth_from_size_floor),
            "occupied_leaf_count": int(self.occupied_leaf_count),
            "max_particles_per_leaf": int(self.max_particles_per_leaf),
            "root_side_length": float(self.root_side_length),
            "leaf_side_length": float(self.leaf_side_length),
            "max_global_radius": float(self.max_global_radius),
        }


@dataclass(frozen=True)
class MLFMMLeafApplyGroup:
    """Leaf membership and physical centre offsets, grouped by occupancy."""

    occupancy: int
    leaf_ids: np.ndarray
    particle_indices: np.ndarray
    pair_deltas: np.ndarray


@dataclass(frozen=True)
class MLFMMLevelOperators:
    """Prepared sampled HF data for one active hierarchy level.

    Each fixed-offset source/target batch is strictly increasing in both ids.
    """

    level: int
    coords: np.ndarray
    translator_order: int
    grid: MLFMMDirectionalGrid
    far_offset_batches: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]
    offset_diagonals: dict[tuple[int, int, int], np.ndarray]


@dataclass(frozen=True)
class MLFMMTransferOperators:
    """Sampled parent/child transfers grouped by child-to-parent shift.

    Each shift's child and parent ids are strictly increasing. Across shifts,
    child ids form a disjoint cover of the child level. A phase describes the
    child-to-parent displacement for its octant. The reverse displacement
    is the child-to-parent displacement of the opposite octant.
    """

    child_level: int
    parent_level: int
    interpolation: DirectionalTransfer
    anterpolation: DirectionalTransfer
    batches_by_shift: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]
    phase_by_octant: dict[tuple[int, int, int], np.ndarray]


@dataclass(frozen=True)
class MLFMMSampledHierarchy:
    """Sampled far operator and its source geometry."""

    positions: np.ndarray
    k: complex
    partition: MLFMMPartition
    source_order: int
    levels: dict[int, MLFMMLevelOperators]
    particle_basis: np.ndarray
    transfers: tuple[MLFMMTransferOperators, ...]
    leaf_groups: tuple[MLFMMLeafApplyGroup, ...]

    @property
    def leaf_level(self) -> int:
        return self.partition.depth

    @property
    def hf_start_level(self) -> int:
        return next(iter(self.levels))

    @property
    def leaf_grid(self) -> MLFMMDirectionalGrid:
        return self.levels[self.leaf_level].grid


@dataclass
class MLFMMCouplingOperator:
    """Prepared NumPy MLFMM coupling operator with structured stage metadata.

    Exact near work and the sampled hierarchy share the resolved leaf partition.

    Precision policy:
    - `near_dtype` follows the requested operator compute precision.
    - Sampled-far translation, transport and reception use complex128.
    - `dtype` controls the public coupling output dtype.
    """

    hierarchy: MLFMMSampledHierarchy
    radial_lut: RadialLUT
    resolved_plan: MLFMMResolvedPlan
    dtype: np.dtype = COMPLEX128_DTYPE
    near_dtype: np.dtype = COMPLEX128_DTYPE
    cache_translation_blocks: bool = False
    _exact_block_cache: dict[tuple[int, int], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if self.hierarchy.partition is not self.resolved_plan.partition:
            raise ValueError("MLFMM sampled operators must share the resolved leaf partition.")
        _validate_near_radial_source(self.radial_lut, lmax=self.lmax, k=self.k)
        # The reference builds near translation blocks from double samples.
        # Certify the same guarded radial domain as the requested device
        # precision without changing the reference's block arithmetic.
        self.radial_lut = self.radial_lut.with_storage(
            max_degree=self.radial_lut.max_degree, dtype=np.complex128
        )
        native_lut = self.radial_lut.with_storage(max_degree=2 * self.lmax, dtype=self.near_dtype)
        validate_near_radial_queries(native_lut, self.positions, self.hierarchy.partition)
        if self.cache_translation_blocks and self._exact_block_cache is None:
            self._exact_block_cache = {}

    @property
    def lmax(self) -> int:
        return self.hierarchy.source_order

    @property
    def k(self) -> complex:
        return self.hierarchy.k

    @property
    def positions(self) -> np.ndarray:
        return self.hierarchy.positions

    def _apply(self, x: np.ndarray, *, adjoint: bool) -> np.ndarray:
        y_near, y_far = apply_sampled_mlfmm(
            x=x,
            operators=self.hierarchy,
            radial_lut=self.radial_lut,
            near_dtype=self.near_dtype,
            block_cache=self._exact_block_cache,
            adjoint=adjoint,
        )
        return _combine_near_far_outputs(y_near, y_far, out_dtype=np.dtype(self.dtype))

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply the prepared MLFMM coupling operator `W`."""
        return self._apply(x, adjoint=False)

    def apply_adjoint(self, x: np.ndarray) -> np.ndarray:
        """Apply the Hermitian adjoint of the prepared MLFMM coupling ``W``."""
        return self._apply(x, adjoint=True)

    def populate(self, *, show_progress: bool = False) -> None:
        """Optionally precompute exact near blocks used by the current partition."""

        del show_progress
        if not self.cache_translation_blocks:
            return
        if self._exact_block_cache is None:
            self._exact_block_cache = {}
        _populate_exact_leaf_near_cache(
            lmax=int(self.lmax),
            k=self.k,
            positions=self.positions,
            partition=self.resolved_plan.partition,
            radial_lut=self.radial_lut,
            block_cache=self._exact_block_cache,
        )

    def plan_summary(self) -> dict[str, int | float | str]:
        """Return the canonical resolved-plan summary for this prepared operator."""

        return self.resolved_plan.summary()

    def hierarchy_diagnostics(self) -> dict[str, object]:
        """Return stage-aware hierarchy diagnostics using the CuPy-aligned vocabulary.

        The NumPy path remains free to execute with different storage choices,
        but it should describe resolved MLFMM structure in the same conceptual
        terms as the CuPy path so backend comparisons stay interpretable.
        """

        hierarchy = self.hierarchy
        levels = hierarchy.levels.values()
        return {
            "stage": self.resolved_plan.stage,
            "source_order": hierarchy.source_order,
            "leaf_level": hierarchy.leaf_level,
            "hf_start_level": hierarchy.hf_start_level,
            "transfer_edges": [
                {"child_level": transfer.child_level, "parent_level": transfer.parent_level}
                for transfer in hierarchy.transfers
            ],
            "levels": {
                "n_levels": len(levels),
                "translator_orders": [level.translator_order for level in levels],
                "grid_orders": [level.grid.order for level in levels],
                "direction_counts": sorted({len(level.grid.directions) for level in levels}),
                "levels": [
                    {
                        "level": level.level,
                        "n_boxes": len(level.coords),
                        "translator_order": level.translator_order,
                        "grid_order": level.grid.order,
                        "n_directions": len(level.grid.directions),
                        "far_offset_count": len(level.far_offset_batches),
                    }
                    for level in levels
                ],
            },
        }

    def memory_diagnostics(self) -> dict[str, object]:
        """Return stage-aware NumPy memory and state diagnostics."""

        return _sampled_memory_diagnostics(
            lmax=self.lmax,
            n_particles=len(self.positions),
            near_dtype=np.dtype(self.near_dtype),
            plan_summary=self.plan_summary(),
            operators=self.hierarchy,
        )


def _validate_positions_and_radii(
    positions: np.ndarray,
    particle_circumscribing_radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pts = finite_cartesian_positions(positions)
    radii = np.asarray(particle_circumscribing_radii, dtype=float).reshape(-1)
    if radii.size != pts.shape[0]:
        raise ValueError(
            "particle_circumscribing_radii must match positions.shape[0]. "
            f"Got {radii.size} vs {pts.shape[0]}."
        )
    if not np.all(np.isfinite(radii)) or np.any(radii < 0.0):
        raise ValueError("particle_circumscribing_radii must be finite and non-negative.")
    return pts, radii


def select_mlfmm_stage(depth: int) -> MLFMMStage:
    """Map resolved depth to direct, single-level, or multilevel MLFMM.

    Depth 0-1 stays on the exact pairwise path, depth 2 activates one occupied
    leaf level, and deeper trees activate the multilevel high-frequency
    hierarchy.
    """

    depth_i = int(depth)
    if depth_i < _FIRST_FAR_LEVEL:
        return "direct"
    if depth_i == _FIRST_FAR_LEVEL:
        return "single_level"
    return "multilevel"


def _depth_from_occupancy(
    positions: np.ndarray,
    *,
    root_center: np.ndarray,
    root_half_size: float,
    max_leaf_particles: int,
    max_depth: int,
) -> int:
    target = max(1, int(max_leaf_particles))
    max_depth_i = int(max_depth)
    for candidate in range(max_depth_i + 1):
        coords = uniform_box_coords(
            positions,
            root_center=root_center,
            root_half_size=root_half_size,
            depth=candidate,
        )
        if coords.shape[0] == 0:
            return candidate
        _, counts = np.unique(coords, axis=0, return_counts=True)
        if counts.size == 0 or int(np.max(counts)) <= target:
            return candidate
    return max_depth_i


def _depth_from_global_size_floor(
    *,
    root_side_length: float,
    max_global_radius: float,
    leaf_size_radius_factor: float,
    max_depth: int,
) -> int:
    max_depth_i = int(max_depth)
    min_leaf_side = float(leaf_size_radius_factor) * float(max_global_radius)
    depth = max_depth_i
    while depth > 0 and (float(root_side_length) / float(1 << depth)) < min_leaf_side:
        depth -= 1
    return depth


def resolve_mlfmm_plan(
    positions: np.ndarray,
    *,
    particle_circumscribing_radii: np.ndarray,
    options: MLFMMOptions | None = None,
) -> MLFMMResolvedPlan:
    """Resolve the MLFMM stage/depth policy and build the occupied-box hierarchy.

    The selected depth is the shallower of the occupancy-driven depth and the
    circumscribing-radius leaf-size floor, so exact-near and sampled-far work
    on the same valid partition.
    """

    pts, radii = _validate_positions_and_radii(positions, particle_circumscribing_radii)
    resolved_options = MLFMMOptions() if options is None else options

    if int(resolved_options.max_leaf_particles) < 1:
        raise ValueError("MLFMMOptions.max_leaf_particles must be >= 1.")
    if int(resolved_options.max_depth) < 0:
        raise ValueError("MLFMMOptions.max_depth must be >= 0.")
    if (
        not np.isfinite(float(resolved_options.leaf_size_radius_factor))
        or float(resolved_options.leaf_size_radius_factor) <= 0.0
    ):
        raise ValueError("MLFMMOptions.leaf_size_radius_factor must be finite and > 0.")
    _angular_grid_order(1, resolved_options.angular_grid_factor)
    if int(resolved_options.accuracy_level) < 1:
        raise ValueError("MLFMMOptions.accuracy_level must be >= 1.")

    root_center, root_half_size = root_cube(pts)
    root_side_length = 2.0 * float(root_half_size)
    max_global_radius = float(np.max(radii)) if radii.size else 0.0

    depth_from_occupancy = _depth_from_occupancy(
        pts,
        root_center=root_center,
        root_half_size=root_half_size,
        max_leaf_particles=int(resolved_options.max_leaf_particles),
        max_depth=int(resolved_options.max_depth),
    )
    depth_from_size_floor = _depth_from_global_size_floor(
        root_side_length=root_side_length,
        max_global_radius=max_global_radius,
        leaf_size_radius_factor=float(resolved_options.leaf_size_radius_factor),
        max_depth=int(resolved_options.max_depth),
    )
    selected_depth = min(
        int(depth_from_occupancy),
        int(depth_from_size_floor),
        int(resolved_options.max_depth),
    )
    partition = build_uniform_mlfmm_partition(
        pts,
        particle_circumscribing_radii=radii,
        depth=selected_depth,
    )
    # Direct stages use particle-to-particle translations, not box expansions.
    # Enforce the leaf-size constraint only when a sampled stage is selected.
    if select_mlfmm_stage(selected_depth) != "direct":
        validate_leaf_size_floor(
            partition,
            leaf_size_radius_factor=float(resolved_options.leaf_size_radius_factor),
        )

    return MLFMMResolvedPlan(
        depth_from_occupancy=int(depth_from_occupancy),
        depth_from_size_floor=int(depth_from_size_floor),
        max_depth=int(resolved_options.max_depth),
        max_leaf_particles=int(resolved_options.max_leaf_particles),
        leaf_size_radius_factor=float(resolved_options.leaf_size_radius_factor),
        partition=partition,
    )


def estimate_rokhlin_order(ka: float, *, accuracy: int = 3) -> int:
    """Estimate the sampled translation cutoff from size parameter `ka`.

    The size-dependent order growth is bounded below by the linear heuristic
    ``max(3, ceil(5.5 * accuracy - 3.9))``. This maps the positive ordinal
    `accuracy` setting to a small-box minimum order; it does not specify a
    guaranteed number of correct decimal digits. The optional additive offset
    is applied by :func:`translation_order_rokhlin_like` to this same order estimate;
    it is not a separate error estimate.
    """

    acc = int(accuracy)
    if acc < 1:
        raise ValueError(f"accuracy must be >= 1. Got {accuracy!r}.")
    minimum_order = max(
        _ROKHLIN_MINIMUM_ORDER_FLOOR,
        math.ceil(_ROKHLIN_MINIMUM_ORDER_SLOPE * acc + _ROKHLIN_MINIMUM_ORDER_INTERCEPT),
    )
    ka_abs = abs(float(ka))
    order = math.floor(ka_abs + 1.8 * (acc ** (2.0 / 3.0)) * (ka_abs ** (1.0 / 3.0)))
    return int(max(order, minimum_order))


def translation_order_rokhlin_like(
    *,
    particle_lmax: int,
    k: complex,
    box_half_size: float,
    accuracy: int = 3,
    additive: int = 2,
) -> int:
    """Estimate the cutoff using the face diagonal at every active level.

    The face diagonal is an effective size for this accuracy policy, not a
    bound on all three-dimensional offsets. Partitioning, physical phases and radial table
    support retain their actual geometric lengths.
    """

    face_diagonal = math.sqrt(2.0) * 2.0 * float(box_half_size)
    base = estimate_rokhlin_order(abs(k) * face_diagonal, accuracy=int(accuracy)) + int(additive)
    return int(max(int(particle_lmax), base))


def _leaf_coordinates(partition: MLFMMPartition) -> np.ndarray:
    """Return canonical integer leaf coordinates in leaf-id order."""

    coords = []
    previous = None
    for expected_id, leaf in enumerate(partition.leaves):
        if leaf.id != expected_id or (previous is not None and leaf.grid_index <= previous):
            raise ValueError(
                "MLFMM leaves must have contiguous ids in increasing coordinate order."
            )
        coords.append(leaf.grid_index)
        previous = leaf.grid_index
    return np.asarray(coords, dtype=np.int64).reshape(-1, 3)


_BOX_COORDINATE_DTYPE = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])


def _far_offset_batches(
    coords: np.ndarray,
) -> dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]:
    """Find occupied far pairs with neighbouring parents, grouped by offset.

    Each axis of the child offset is in [-3, 3]. Exclude the near stencil and
    keep an edge only when the translated box exists and its parent touches
    the source parent. A fixed offset preserves both sorted box orders.
    Opposite offsets borrow the same index rows in reverse order. Batch
    order follows the first destination/source pair.
    """
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    if len(coords) > np.iinfo(np.int32).max + 1:
        raise ValueError("MLFMM occupied box count exceeds native int32 indexing.")
    extents = tuple(int(span) for span in np.ptp(coords, axis=0))
    sizes = tuple(span + 7 for span in extents)
    strides = None
    if math.prod(sizes) <= np.iinfo(np.int64).max:
        # Pad each axis by three cells per side so offsetting a key cannot
        # cross a row boundary. The keys have the same ordering as the boxes.
        strides = np.array([sizes[1] * sizes[2], sizes[2], 1], dtype=np.int64)
        keys = (coords - coords.min(axis=0) + 3) @ strides
    else:
        # Very widely separated sparse boxes can exceed a packed key's range.
        keys = coords.view(_BOX_COORDINATE_DTYPE).reshape(-1)

    parents = coords // 2
    batches: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    stencil = (range(-min(extent, 3), min(extent, 3) + 1) for extent in extents)
    for dx, dy, dz in product(*stencil):
        offset = (dx, dy, dz)
        if offset <= (0, 0, 0) or max(abs(dx), abs(dy), abs(dz)) <= 1:
            continue
        shifted = (
            (coords + offset).view(_BOX_COORDINATE_DTYPE).reshape(-1)
            if strides is None
            else keys + np.dot(offset, strides)
        )
        rows = np.minimum(np.searchsorted(keys, shifted), len(keys) - 1)
        source = np.flatnonzero(keys[rows] == shifted)
        target = rows[source]
        admissible = np.all(np.abs(parents[target] - parents[source]) <= 1, axis=1)
        if np.any(admissible):
            src = expose_read_only_view(source[admissible].astype(np.int32))
            dst = expose_read_only_view(target[admissible].astype(np.int32))
            batches[offset] = src, dst
            batches[-dx, -dy, -dz] = dst, src
    return dict(sorted(batches.items(), key=lambda item: (item[1][1][0], item[1][0][0])))


def _offset_delta_from_half_size(half_size: float, offset: tuple[int, int, int]) -> np.ndarray:
    """Return the physical center shift for one relative box offset."""

    return 2.0 * float(half_size) * np.asarray(offset, dtype=float)


def _angular_grid_order(base_order: int, factor: float) -> int:
    """Refine angular samples without changing the Hankel cutoff."""
    value = float(factor)
    if not np.isfinite(value) or value < 1.0:
        raise ValueError("angular_grid_factor must be finite and >= 1.")
    return int(np.ceil(int(base_order) * value))


def _sampled_rokhlin_translator(
    delta: np.ndarray,
    *,
    k: complex,
    truncation_order: int,
    directions: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Return the weighted sampled Rokhlin translator for one box offset."""

    tr = np.asarray(delta, dtype=float).reshape(3)
    radius = float(np.linalg.norm(tr))
    if radius == 0.0:
        return np.asarray(weights, dtype=np.complex128)
    cosines = np.asarray(directions, dtype=float) @ (tr / radius)
    orders = np.arange(int(truncation_order) + 1, dtype=int)
    hankel = sph_hankel1(orders, complex(k) * radius)
    legendre = np.polynomial.legendre.legvander(cosines, int(truncation_order))
    coeffs = (2.0 * orders + 1.0) * (1j**orders) * hankel
    transfer = np.asarray(legendre @ coeffs, dtype=np.complex128)
    peak = float(np.max(np.abs(transfer), initial=0.0))
    # Minimal dynamic-range screen, not a requested-accuracy certificate.
    # The high-order terms must not bury even the lowest outgoing harmonic.
    if not np.isfinite(peak) or (
        abs(hankel[0]) > 0 and np.finfo(np.float64).eps * peak >= abs(hankel[0])
    ):
        raise ValueError(
            "Sampled MLFMM Hankel dynamic range exceeds sampled-far precision "
            f"(order={int(truncation_order)}, |k*r|={abs(complex(k) * radius):.6g}). "
            "Use pairwise coupling or larger leaf boxes."
        )
    return np.asarray(transfer * np.asarray(weights, dtype=float), dtype=np.complex128)


def _reciprocal_offset_diagonals(
    offsets: Iterator[tuple[int, int, int]],
    *,
    half_size: float,
    k: complex,
    truncation_order: int,
    grid: MLFMMDirectionalGrid,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Evaluate one translator per reciprocal pair on the canonical angular grid.

    The antipodal map is a half-turn in azimuth and a reversal in polar
    index. Gauss--Legendre weights are symmetric, so the *weighted*
    translator for -delta is the permuted translator for delta, not its
    conjugate. Keep both contiguous arrays for the existing apply kernels.
    """
    diagonals: dict[tuple[int, int, int], np.ndarray] = {}
    for offset in offsets:
        dx, dy, dz = offset
        opposite = (-dx, -dy, -dz)
        reverse = diagonals.get(opposite)
        if reverse is None:
            diagonal = _sampled_rokhlin_translator(
                _offset_delta_from_half_size(half_size, offset),
                k=k,
                truncation_order=truncation_order,
                directions=grid.directions,
                weights=grid.weights,
            )
        else:
            diagonal = np.roll(
                reverse.reshape(grid.alpha.size, grid.beta.size)[:, ::-1],
                grid.alpha.size // 2,
                axis=0,
            ).reshape(-1)
        diagonals[offset] = diagonal
    return diagonals


def _leaf_apply_groups_nbytes(
    leaf_groups: tuple[MLFMMLeafApplyGroup, ...],
) -> dict[str, int]:
    """Return physical leaf geometry and index storage."""
    pair_delta_bytes = sum(group.pair_deltas.nbytes for group in leaf_groups)
    index_bytes = sum(
        group.leaf_ids.nbytes + group.particle_indices.nbytes for group in leaf_groups
    )
    return {
        "pair_delta_bytes": int(pair_delta_bytes),
        "index_bytes": int(index_bytes),
        "persistent_total_bytes": int(pair_delta_bytes + index_bytes),
    }


def _far_offset_index_bytes(
    offset_batches: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
) -> int:
    """Return grouped offset index bytes for one same-level schedule."""

    arrays = {id(indices): indices for batch in offset_batches.values() for indices in batch}
    return sum(indices.nbytes for indices in arrays.values())


def _opposite_octant(octant: tuple[int, int, int]) -> tuple[int, int, int]:
    x, y, z = octant
    return 1 - x, 1 - y, 1 - z


def _transfer_phase_octants(octants: Collection[tuple[int, int, int]]) -> set[tuple[int, int, int]]:
    return set(octants) | {_opposite_octant(octant) for octant in octants}


def _transfer_schedule_nbytes(transfers: tuple[MLFMMTransferOperators, ...]) -> dict[str, int]:
    """Return packed transfer bytes split by maps, phases, and grouped indices."""

    map_bytes = 0
    seen_maps: set[int] = set()
    phase_bytes = 0
    batch_index_bytes = 0
    for transfer in transfers:
        # The downward factors and repeated same-grid edges share host storage.
        if id(transfer.interpolation) not in seen_maps:
            map_bytes += transfer.interpolation.nbytes
            seen_maps.add(id(transfer.interpolation))
        for child_idx, parent_idx in transfer.batches_by_shift.values():
            batch_index_bytes += int(np.asarray(child_idx, dtype=np.int64).nbytes)
            batch_index_bytes += int(np.asarray(parent_idx, dtype=np.int64).nbytes)
        for phase in transfer.phase_by_octant.values():
            phase_bytes += int(np.asarray(phase, dtype=np.complex128).nbytes)
    return {
        "map_bytes": int(map_bytes),
        "phase_bytes": int(phase_bytes),
        "batch_index_bytes": int(batch_index_bytes),
        "persistent_total_bytes": int(map_bytes + phase_bytes + batch_index_bytes),
    }


def _directional_grid_nbytes(grid: MLFMMDirectionalGrid) -> int:
    return int(
        np.asarray(grid.alpha, dtype=np.float64).nbytes
        + np.asarray(grid.beta, dtype=np.float64).nbytes
        + np.asarray(grid.beta_weights, dtype=np.float64).nbytes
        + np.asarray(grid.directions, dtype=np.float64).nbytes
        + np.asarray(grid.weights, dtype=np.float64).nbytes
        + np.asarray(grid.reflection_permutation, dtype=np.int64).nbytes
    )


def _sampled_memory_diagnostics(
    *,
    lmax: int,
    n_particles: int,
    near_dtype: np.dtype,
    plan_summary: dict[str, int | float | str],
    operators: MLFMMSampledHierarchy,
) -> dict[str, object]:
    """Report prepared storage and the resident traversal's directional payload.

    Workspace figures describe one RHS and exclude transient array-library
    contractions, gathered rows and particle output. They are representation
    estimates, not process-wide peaks.
    """
    levels = operators.levels.values()
    level_bytes = tuple(
        len(level.coords) * 2 * len(level.grid.directions) * COMPLEX128_DTYPE.itemsize
        for level in levels
    )
    grids = {id(level.grid): level.grid for level in levels}

    # The outgoing hierarchy is complete at the first M2L. On descent,
    # already consumed outgoing levels are released and only the old and
    # new incoming level coexist during the downward transfer.
    outgoing_bytes = sum(level_bytes)
    remaining_outgoing = outgoing_bytes
    incoming_peak = level_bytes[0]
    directional_peak = remaining_outgoing + incoming_peak
    for parent_bytes, child_bytes in pairwise(level_bytes):
        remaining_outgoing -= parent_bytes
        incoming_pair_bytes = parent_bytes + child_bytes
        incoming_peak = max(incoming_peak, incoming_pair_bytes)
        directional_peak = max(directional_peak, remaining_outgoing + incoming_pair_bytes)
    transfer_bytes = _transfer_schedule_nbytes(operators.transfers)
    return {
        "stage": plan_summary["stage"],
        "plan_summary": dict(plan_summary),
        "leaf_apply": {
            "group_count": len(operators.leaf_groups),
            "occupancies": [group.occupancy for group in operators.leaf_groups],
            **_leaf_apply_groups_nbytes(operators.leaf_groups),
        },
        "workspace_bytes": {
            "nrhs_reference": 1,
            "near_total_bytes_estimate": int(
                n_particles * n_modes(lmax) * np.dtype(near_dtype).itemsize
            ),
            "outgoing_hierarchy_bytes": int(outgoing_bytes),
            "incoming_adjacent_levels_peak_bytes": int(incoming_peak),
            "resident_directional_peak_bytes_estimate": int(directional_peak),
        },
        "prepared_bytes": {
            "particle_basis_bytes": int(operators.particle_basis.nbytes),
            "directional_grid_bytes": sum(
                _directional_grid_nbytes(grid) for grid in grids.values()
            ),
            "same_level_offset_index_bytes": sum(
                _far_offset_index_bytes(level.far_offset_batches) for level in levels
            ),
            "same_level_offset_diagonal_bytes": sum(
                array.nbytes for level in levels for array in level.offset_diagonals.values()
            ),
            "transfer_map_bytes": transfer_bytes["map_bytes"],
            "transfer_phase_bytes": transfer_bytes["phase_bytes"],
            "transfer_batch_index_bytes": transfer_bytes["batch_index_bytes"],
        },
    }


def _group_leaves_by_occupancy(partition: MLFMMPartition) -> tuple[tuple[MLFMMBox, ...], ...]:
    """Return occupied leaves grouped by uniform particle occupancy."""

    leaves = partition.leaves
    grouped: dict[int, list[MLFMMBox]] = {}
    for expected_id, leaf in enumerate(leaves):
        if int(leaf.id) != expected_id:
            raise ValueError(
                "Leaf ids must be contiguous in [0, n_leaves) for grouped NumPy leaf apply. "
                f"Missing leaf id {expected_id}."
            )
        occupancy = int(np.asarray(leaf.particle_indices, dtype=np.int64).reshape(-1).size)
        if occupancy <= 0:
            raise ValueError(f"leaf {expected_id} has non-positive occupancy {occupancy}.")
        grouped.setdefault(occupancy, []).append(leaf)
    return tuple(tuple(grouped[occupancy]) for occupancy in sorted(grouped))


def _build_leaf_apply_groups(
    *,
    positions: np.ndarray,
    partition: MLFMMPartition,
) -> tuple[MLFMMLeafApplyGroup, ...]:
    """Group immutable leaf membership and physical centre displacements."""

    positions_arr = np.asarray(positions, dtype=float).reshape(-1, 3)
    groups: list[MLFMMLeafApplyGroup] = []
    for leaves in _group_leaves_by_occupancy(partition):
        occupancy = int(leaves[0].particle_indices.size)
        leaf_ids = np.asarray([int(leaf.id) for leaf in leaves], dtype=np.int64)
        particle_indices = np.empty((len(leaves), occupancy), dtype=np.int64)
        pair_deltas = np.empty((len(leaves), occupancy, 3), dtype=np.float64)
        for local_idx, leaf in enumerate(leaves):
            particle_idx = np.asarray(leaf.particle_indices, dtype=np.int64).reshape(-1)
            particle_indices[local_idx] = particle_idx
            pair_deltas[local_idx] = (
                np.asarray(leaf.center, dtype=np.float64).reshape(1, 3)
                - positions_arr[particle_idx]
            )
        for array in (leaf_ids, particle_indices, pair_deltas):
            array.flags.writeable = False
        groups.append(
            MLFMMLeafApplyGroup(
                occupancy=occupancy,
                leaf_ids=leaf_ids,
                particle_indices=particle_indices,
                pair_deltas=np.ascontiguousarray(pair_deltas, dtype=np.float64),
            )
        )
    return tuple(groups)


def _combine_near_far_outputs(
    y_near: np.ndarray, y_far: np.ndarray, *, out_dtype: np.dtype
) -> np.ndarray:
    """Sum near and far values in complex128 into an independent result."""
    result = np.empty(y_far.shape, dtype=out_dtype)
    np.add(y_far, y_near, out=result, dtype=np.complex128)
    return result


def _aggregate_leaf_directions(
    *,
    k: complex,
    x: np.ndarray,
    operators: MLFMMSampledHierarchy,
) -> np.ndarray:
    states = np.asarray(x, dtype=np.complex128)
    grid = operators.leaf_grid
    # Canonical occupancy groups cover every leaf exactly once.
    result = np.empty(
        (len(operators.partition.leaves), 2, len(grid.directions), states.shape[-1]),
        dtype=np.complex128,
    )
    for group in operators.leaf_groups:
        for row, leaf_id in enumerate(group.leaf_ids):
            result[leaf_id] = emit_particle_directions(
                states[group.particle_indices[row]],
                group.pair_deltas[row],
                operators.particle_basis,
                grid.directions,
                k=k,
            )
    return result


def _receive_leaf_directions(
    *,
    k: complex,
    incoming: np.ndarray,
    operators: MLFMMSampledHierarchy,
) -> np.ndarray:
    n_particles = sum(group.particle_indices.size for group in operators.leaf_groups)
    grid = operators.leaf_grid
    # Every particle belongs to one leaf and receives a complete coefficient row.
    result = np.empty(
        (n_particles, n_modes(operators.source_order), incoming.shape[-1]), dtype=np.complex128
    )
    for group in operators.leaf_groups:
        for row, leaf_id in enumerate(group.leaf_ids):
            result[group.particle_indices[row]] = receive_particle_directions(
                incoming,
                group.pair_deltas[row],
                np.full(group.occupancy, leaf_id),
                operators.particle_basis,
                grid.directions,
                k=k,
            )
    return result


def _iter_exact_near_particle_pairs(partition: MLFMMPartition) -> Iterator[tuple[int, int]]:
    """Yield directed (target, source) particle pairs in leaf-pair order."""
    for a, b in partition.leaf_near_pairs:
        for i in partition.leaves[a].particle_indices:
            for j in partition.leaves[b].particle_indices:
                if i == j:
                    continue
                yield int(i), int(j)
                if a != b:
                    yield int(j), int(i)


def _exact_leaf_near_blocks(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    partition: MLFMMPartition,
    radial_lut: RadialLUT | None,
    block_cache: dict[tuple[int, int], np.ndarray] | None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Share exact-near ownership and unrounded blocks between all CPU actions."""
    ab5 = translation_ab5_table(int(lmax), dtype=np.complex128)
    positions = np.asarray(positions, dtype=float)
    for i, j in _iter_exact_near_particle_pairs(partition):
        key = (i, j)
        block = block_cache.get(key) if block_cache is not None else None
        if block is None:
            block = translation_block(
                int(lmax), k, positions[i] - positions[j], ab5=ab5, radial_lut=radial_lut
            )
            if block_cache is not None:
                block_cache[key] = block
        yield i, j, block


def _exact_leaf_near_apply(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    x: np.ndarray,
    partition: MLFMMPartition,
    radial_lut: RadialLUT | None,
    dtype: np.dtype,
    block_cache: dict[tuple[int, int], np.ndarray] | None = None,
    adjoint: bool = False,
) -> np.ndarray:
    """Apply the exact leaf-near operator to (particle, mode, RHS) states."""
    arr = np.asarray(x, dtype=dtype)
    if adjoint:
        arr = np.conjugate(arr)
    y = np.zeros_like(arr, dtype=dtype)
    for i, j, block in _exact_leaf_near_blocks(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        radial_lut=radial_lut,
        block_cache=block_cache,
    ):
        wij = np.asarray(block, dtype=dtype)
        if adjoint:
            # Conjugate the product, not the complete translation block.
            y[j] += np.conjugate(wij.T @ arr[i])
        else:
            y[i] += wij @ arr[j]
    return y


def _populate_exact_leaf_near_cache(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    partition: MLFMMPartition,
    radial_lut: RadialLUT | None,
    block_cache: dict[tuple[int, int], np.ndarray],
) -> None:
    """Populate cached exact leaf-near translation blocks without a matvec pass."""
    for _ in _exact_leaf_near_blocks(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        radial_lut=radial_lut,
        block_cache=block_cache,
    ):
        pass


def _accumulate_same_level_far(
    incoming: np.ndarray,
    outgoing: np.ndarray,
    operators: MLFMMLevelOperators,
    *,
    adjoint: bool,
) -> None:
    """Apply fixed-offset M2L batches into existing incoming rows."""
    for offset, (source, target) in operators.far_offset_batches.items():
        diagonal = operators.offset_diagonals[offset]
        if adjoint:
            source, target = target, source
            diagonal = diagonal.conj()
        # A fixed spatial offset maps each source to a unique target row.
        incoming[target] += outgoing[source] * diagonal[None, None, :, None]


def build_sampled_mlfmm_hierarchy(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    partition: MLFMMPartition,
    translator_order: int | None = None,
    minimum_grid_order: int | None = None,
    options: MLFMMOptions | None = None,
    show_progress: bool = False,
) -> MLFMMSampledHierarchy:
    """Build the sampled HF hierarchy over occupied boxes at active levels.

    The hierarchy stores only occupied boxes, together with same-level far
    batches and parent/child transfer operators for the upward and downward
    sampled passes. Every far ownership level from level 2 through the leaves
    is included. Depth is controlled by the partition, never by skipping work.
    """

    if partition.depth < _FIRST_FAR_LEVEL or not partition.leaves:
        raise ValueError("A sampled hierarchy requires occupied leaves at depth two or deeper.")
    options = MLFMMOptions() if options is None else options
    k = passive_wavenumber(k)
    positions = snapshot_particle_positions(positions)
    leaf_level = partition.depth
    # Root children cannot be far from one another; ownership starts at level 2.
    coords_by_level = {leaf_level: _leaf_coordinates(partition)}
    parents_by_level: dict[int, np.ndarray] = {}
    for child_level in range(leaf_level, _FIRST_FAR_LEVEL, -1):
        # Unique parent coordinates are lexicographically ordered. The inverse
        # map gives each child's parent row in that same canonical ordering.
        parents, inverse = np.unique(coords_by_level[child_level] // 2, axis=0, return_inverse=True)
        coords_by_level[child_level - 1] = parents
        parents_by_level[child_level] = inverse.reshape(-1)

    levels: dict[int, MLFMMLevelOperators] = {}
    level_range = range(_FIRST_FAR_LEVEL, leaf_level + 1)
    level_progress = (
        tqdm(level_range, desc="[MLFMM] build levels", unit="level") if show_progress else None
    )
    minimum = 0 if minimum_grid_order is None else int(minimum_grid_order)
    for level in level_progress if level_progress is not None else level_range:
        coords = coords_by_level[level]
        half_size = float(partition.root_half_size) / float(1 << level)
        level_order = (
            max(
                minimum,
                translation_order_rokhlin_like(
                    particle_lmax=lmax,
                    k=k,
                    box_half_size=half_size,
                    accuracy=options.accuracy_level,
                    additive=options.order_additive,
                ),
            )
            if translator_order is None
            else int(translator_order)
        )
        level_grid_order = _angular_grid_order(
            max(lmax, level_order, minimum), options.angular_grid_factor
        )
        grid = directional_grid(level_grid_order)
        if level_progress is not None:
            level_progress.set_postfix_str(f"L{level}: far schedule", refresh=True)
        far_offset_batches = _far_offset_batches(coords)

        if level_progress is not None:
            level_progress.set_postfix_str(
                f"L{level}: translators order={level_order} offsets={len(far_offset_batches)}",
                refresh=True,
            )
        offset_diagonals = _reciprocal_offset_diagonals(
            iter(far_offset_batches),
            half_size=half_size,
            k=k,
            truncation_order=level_order,
            grid=grid,
        )
        if level_progress is not None:
            level_progress.set_postfix_str(f"L{level}: done", refresh=False)
        levels[level] = MLFMMLevelOperators(
            level=level,
            coords=coords,
            translator_order=level_order,
            grid=grid,
            far_offset_batches=far_offset_batches,
            offset_diagonals=offset_diagonals,
        )

    transfers: list[MLFMMTransferOperators] = []
    for child_level in range(_FIRST_FAR_LEVEL + 1, leaf_level + 1):
        parent_level = child_level - 1
        child = levels[child_level]
        parent = levels[parent_level]
        interpolation = directional_transfer(
            child.grid.order,
            parent.grid.order,
        )
        anterpolation = interpolation.transpose()
        octants, first, membership = np.unique(
            child.coords % 2, axis=0, return_index=True, return_inverse=True
        )
        batches: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        for octant in np.argsort(first):
            x, y, z = octants[octant]
            children = np.flatnonzero(membership == octant)
            batches[int(x), int(y), int(z)] = children, parents_by_level[child_level][children]

        phase_by_octant: dict[tuple[int, int, int], np.ndarray] = {}
        child_half_size = partition.root_half_size / (1 << child_level)
        for octant in _transfer_phase_octants(batches.keys()):
            # Parent minus child centre, from the exact integer octant.
            # Do not subtract two large absolute physical coordinates.
            delta = (1 - 2 * np.asarray(octant, dtype=float)) * child_half_size
            phase_by_octant[octant] = np.asarray(
                np.exp(1j * complex(k) * (parent.grid.directions @ delta)),
                dtype=np.complex128,
            )
        transfers.append(
            MLFMMTransferOperators(
                child_level=child_level,
                parent_level=parent_level,
                interpolation=interpolation,
                anterpolation=anterpolation,
                batches_by_shift=batches,
                phase_by_octant=phase_by_octant,
            )
        )

    _, particle_basis = sampled_particle_basis(lmax, levels[leaf_level].grid.order)
    return MLFMMSampledHierarchy(
        positions=positions,
        k=k,
        partition=partition,
        source_order=lmax,
        levels=levels,
        particle_basis=particle_basis,
        transfers=tuple(transfers),
        leaf_groups=_build_leaf_apply_groups(positions=positions, partition=partition),
    )


def _aggregate_parent_directions(
    child: np.ndarray,
    parent_level: MLFMMLevelOperators,
    transfer: MLFMMTransferOperators,
    *,
    adjoint: bool,
) -> np.ndarray:
    """Perform upward aggregation, or the adjoint of downward transfer."""
    parent = np.zeros(
        (len(parent_level.coords), 2, len(parent_level.grid.directions), child.shape[-1]),
        dtype=np.complex128,
    )
    for shift, (child_ids, parent_ids) in transfer.batches_by_shift.items():
        phase = (
            transfer.phase_by_octant[_opposite_octant(shift)].conj()
            if adjoint
            else transfer.phase_by_octant[shift]
        )
        mapped = apply_directional_transfer(child[child_ids], transfer.interpolation)
        mapped *= phase[None, None, :, None]
        # A fixed child shift contributes at most once to each parent row.
        parent[parent_ids] += mapped
    return parent


def _disaggregate_child_directions(
    parent: np.ndarray,
    child_level: MLFMMLevelOperators,
    transfer: MLFMMTransferOperators,
    *,
    adjoint: bool,
) -> np.ndarray:
    """Perform downward propagation into a child level with exact coverage."""
    child = np.empty(
        (len(child_level.coords), 2, len(child_level.grid.directions), parent.shape[-1]),
        dtype=np.complex128,
    )
    for shift, (child_ids, parent_ids) in transfer.batches_by_shift.items():
        phase = (
            transfer.phase_by_octant[shift].conj()
            if adjoint
            else transfer.phase_by_octant[_opposite_octant(shift)]
        )
        shifted = parent[parent_ids]
        shifted *= phase[None, None, :, None]
        child[child_ids] = apply_directional_transfer(shifted, transfer.anterpolation)
    return child


def _propagate_sampled_directions(
    leaf_values: np.ndarray, operators: MLFMMSampledHierarchy, *, adjoint: bool = False
) -> np.ndarray:
    """Apply the resident sampled hierarchy or its exact algebraic reverse."""
    outgoing = [leaf_values]
    for transfer in reversed(operators.transfers):
        outgoing.append(
            _aggregate_parent_directions(
                outgoing[-1], operators.levels[transfer.parent_level], transfer, adjoint=adjoint
            )
        )

    # Transfers begin at the first active high-frequency level. Its outgoing
    # state is the root of this compact stack and has no incoming parent term.
    incoming = np.zeros_like(outgoing[-1])
    _accumulate_same_level_far(
        incoming,
        outgoing.pop(),
        operators.levels[operators.hf_start_level],
        adjoint=adjoint,
    )
    for transfer in operators.transfers:
        level = operators.levels[transfer.child_level]
        incoming = _disaggregate_child_directions(incoming, level, transfer, adjoint=adjoint)
        _accumulate_same_level_far(incoming, outgoing.pop(), level, adjoint=adjoint)
    return incoming


def _sampled_incoming_directions(
    *,
    x: np.ndarray,
    operators: MLFMMSampledHierarchy,
    adjoint: bool = False,
) -> np.ndarray:
    """Return weighted leaf channels for the sampled action or its adjoint."""
    outgoing = _aggregate_leaf_directions(
        k=operators.k.conjugate() if adjoint else operators.k, x=x, operators=operators
    )
    return _propagate_sampled_directions(outgoing, operators, adjoint=adjoint)


def apply_sampled_mlfmm(
    *,
    x: np.ndarray,
    operators: MLFMMSampledHierarchy,
    radial_lut: RadialLUT | None = None,
    near_dtype: np.dtype | type[np.complexfloating] | type[np.complex128] = COMPLEX128_DTYPE,
    block_cache: dict[tuple[int, int], np.ndarray] | None = None,
    adjoint: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return separate near/far actions in the input's linear-system shape."""
    values = np.asarray(x)
    positions, k = operators.positions, operators.k
    states = particle_states(values, len(positions), operators.source_order)
    if states.shape[-1] == 0:
        return (
            np.empty(values.shape, dtype=near_dtype),
            np.empty(values.shape, dtype=np.complex128),
        )
    y_near = _exact_leaf_near_apply(
        lmax=operators.source_order,
        k=k,
        positions=positions,
        x=states,
        partition=operators.partition,
        radial_lut=radial_lut,
        dtype=np.dtype(near_dtype),
        block_cache=block_cache,
        adjoint=adjoint,
    )
    incoming = _sampled_incoming_directions(x=states, operators=operators, adjoint=adjoint)
    y_far = _receive_leaf_directions(
        k=k if adjoint else complex(k).conjugate(), incoming=incoming, operators=operators
    )
    return y_near.reshape(values.shape), y_far.reshape(values.shape)


def _validate_near_radial_source(lut: RadialLUT, *, lmax: int, k: complex) -> None:
    if lut.max_degree < 2 * lmax:
        raise ValueError("MLFMM radial table must cover the requested order.")
    if lut.k != complex(k):
        raise ValueError("MLFMM radial table wavenumber must match the coupling wavenumber.")


def _report_mlfmm_plan(plan: MLFMMResolvedPlan, started: float) -> None:
    occupancies = [leaf.particle_indices.size for leaf in plan.partition.leaves]
    minimum = min(occupancies, default=0)
    median = int(np.median(occupancies)) if occupancies else 0
    maximum = max(occupancies, default=0)
    tqdm.write(
        "[MLFMM] plan "
        f"stage={plan.stage} depth={plan.selected_depth} leaves={len(occupancies)} "
        f"leaf_occ_min/med/max={minimum}/{median}/{maximum} "
        f"elapsed_s={perf_counter() - started:.2f}"
    )


def _direct_mlfmm_radial_lut(
    positions: np.ndarray,
    partition: MLFMMPartition,
    *,
    lmax: int,
    k: complex,
    dr: float,
    dtype: np.dtype,
    radial_lut: RadialLUT | None = None,
) -> RadialLUT | None:
    """Prepare and certify all nonself queries of a resolved direct plan."""
    if len(positions) < 2:
        return radial_lut
    if radial_lut is None:
        radial_lut = RadialLUT(
            max_degree=2 * lmax,
            k=k,
            r_max=conservative_set_diameter(positions),
            dr=dr or 1e-2 / abs(k),
            dtype=dtype,
        )
    else:
        _validate_near_radial_source(radial_lut, lmax=lmax, k=k)
        radial_lut = radial_lut.with_storage(max_degree=2 * lmax, dtype=dtype)
    validate_near_radial_queries(radial_lut, positions, partition)
    return radial_lut


def _prepare_sampled_mlfmm_coupling(
    positions: np.ndarray,
    plan: MLFMMResolvedPlan,
    *,
    lmax: int,
    k: complex,
    options: MLFMMOptions,
    dr: float,
    dtype: np.dtype,
    radial_lut: RadialLUT | None = None,
    cache_translation_blocks: bool = False,
    minimum_grid_order: int | None = None,
    show_progress: bool = False,
) -> MLFMMCouplingOperator:
    """Prepare the sampled coupling from an already resolved leaf partition."""
    if radial_lut is None:
        radial_lut = make_near_radial_lut(
            positions, plan.partition, k=k, max_degree=2 * lmax, dr=dr
        )
    hierarchy = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        options=options,
        minimum_grid_order=minimum_grid_order,
        show_progress=show_progress,
    )
    return MLFMMCouplingOperator(
        hierarchy=hierarchy,
        radial_lut=radial_lut,
        resolved_plan=plan,
        dtype=dtype,
        near_dtype=dtype,
        cache_translation_blocks=cache_translation_blocks,
    )


def prepare_mlfmm_coupling(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    particle_circumscribing_radii: np.ndarray,
    radial_lut: RadialLUT | None = None,
    radial_lut_dr: float | None = None,
    ab5: np.ndarray | None = None,
    options: MLFMMOptions | None = None,
    dtype: np.dtype | type[np.complexfloating] | type[np.complex128] = np.complex128,
    cache_translation_blocks: bool = False,
    show_progress: bool = False,
    minimum_grid_order: int | None = None,
) -> CouplingOperator:
    """Prepare the native NumPy MLFMM coupling operator or direct fallback.

    The resolved stage is determined from the uniform-depth occupied-box plan.
    If the geometry resolves to the direct stage, this helper returns the
    canonical pairwise coupling backend directly instead of wrapping it in an
    MLFMM object.

    For non-direct MLFMM stages, sampled-far operators are always prepared in
    complex128 while exact-near interactions keep the requested compute dtype.
    Radial samples retain double precision and cover only the resolved near
    interactions. Physical near queries must fit the guarded radial domain
    of the requested compute precision. ``radial_lut_dr`` selects their spacing
    (zero or None uses ``1e-2 / abs(k)``); an explicit ``radial_lut`` supplies
    its own grid and interpolation policy.
    """

    t_prepare_start = perf_counter()
    k = passive_wavenumber(k)
    out_dtype = np.dtype(dtype)
    pts = np.asarray(positions, dtype=float)
    radii = np.asarray(particle_circumscribing_radii, dtype=float)
    if radial_lut is not None and radial_lut_dr is not None:
        raise ValueError("Provide either radial_lut or radial_lut_dr, not both.")
    dr_user = 0.0 if radial_lut_dr is None else float(radial_lut_dr)
    if not np.isfinite(dr_user) or dr_user < 0.0:
        raise ValueError(f"radial_lut_dr must be finite and >= 0, got {dr_user}.")
    resolved_options = MLFMMOptions() if options is None else options
    resolved = resolve_mlfmm_plan(
        pts,
        particle_circumscribing_radii=radii,
        options=resolved_options,
    )
    if show_progress:
        _report_mlfmm_plan(resolved, t_prepare_start)
    out: CouplingOperator
    t_stage_start = perf_counter()
    if resolved.stage == "direct":
        radial_lut = _direct_mlfmm_radial_lut(
            pts,
            resolved.partition,
            lmax=int(lmax),
            k=k,
            dr=dr_user,
            dtype=out_dtype,
            radial_lut=radial_lut,
        )
        ab5_table: np.ndarray | None = None
        if len(pts) > 1:
            ab5_table = (
                np.asarray(ab5, dtype=out_dtype)
                if ab5 is not None
                else translation_ab5_table(int(lmax), dtype=out_dtype)
            )
        out = PairwiseCouplingOperator(
            lmax=int(lmax),
            k=k,
            positions=pts,
            ab5=ab5_table,
            radial_lut=radial_lut,
            dtype=out_dtype,
            cache_translation_blocks=bool(cache_translation_blocks),
        )
    else:
        out = _prepare_sampled_mlfmm_coupling(
            pts,
            resolved,
            lmax=int(lmax),
            k=k,
            options=resolved_options,
            dr=dr_user,
            dtype=out_dtype,
            radial_lut=radial_lut,
            cache_translation_blocks=bool(cache_translation_blocks),
            minimum_grid_order=minimum_grid_order,
            show_progress=bool(show_progress),
        )
    if show_progress:
        tqdm.write(
            f"[MLFMM] prepare stage={resolved.stage} elapsed_s={perf_counter() - t_stage_start:.2f}"
        )
        tqdm.write(f"[MLFMM] prepare total elapsed_s={perf_counter() - t_prepare_start:.2f}")
    return out


__all__ = [
    "MLFMMCouplingOperator",
    "MLFMMLevelOperators",
    "MLFMMOptions",
    "MLFMMResolvedPlan",
    "MLFMMSampledHierarchy",
    "MLFMMStage",
    "MLFMMTransferOperators",
    "apply_sampled_mlfmm",
    "build_sampled_mlfmm_hierarchy",
    "estimate_rokhlin_order",
    "prepare_mlfmm_coupling",
    "resolve_mlfmm_plan",
    "select_mlfmm_stage",
    "translation_order_rokhlin_like",
]
