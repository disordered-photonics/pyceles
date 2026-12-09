"""Plan-resolution helpers for the pyceles-native MLFMM coupling backend."""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from tqdm.auto import tqdm

from pyceles.core.geometry_bounds import conservative_set_diameter
from pyceles.core.indexing import n_modes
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
    leaf_near_distance_bound,
    root_cube,
    uniform_box_coords,
    validate_leaf_size_floor,
)
from .mlfmm_transfer import DirectionalTransfer, apply_directional_transfer

MLFMMStage = Literal["direct", "single_level", "multilevel"]
COMPLEX128_DTYPE = np.dtype(np.complex128)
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
    translation cutoff from face size and the small-box order floor. They are
    not independent error certificates. ``angular_grid_factor`` refines the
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

    stage: MLFMMStage
    selected_depth: int
    depth_from_occupancy: int
    depth_from_size_floor: int
    max_depth: int
    max_leaf_particles: int
    leaf_size_radius_factor: float
    root_side_length: float
    leaf_side_length: float
    max_global_radius: float
    occupied_leaf_count: int
    max_particles_per_leaf: int
    partition: MLFMMPartition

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
class MLFMMSingleLevelOperators:
    """Sampled far interactions over one occupied leaf level.

    Each fixed-offset source/target batch is strictly increasing in both ids.
    """

    partition: MLFMMPartition
    source_order: int
    translator_order: int
    grid_order: int
    grid: MLFMMDirectionalGrid
    particle_basis: np.ndarray
    leaf_cell_coords: dict[int, tuple[int, int, int]]
    far_offset_batches: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]
    offset_diagonals: dict[tuple[int, int, int], np.ndarray]
    leaf_groups: tuple[MLFMMLeafApplyGroup, ...]


@dataclass(frozen=True)
class MLFMMLevelOperators:
    """Prepared sampled HF data for one occupied multilevel hierarchy level.

    Each fixed-offset source/target batch is strictly increasing in both ids.
    """

    level: int
    coords: np.ndarray
    centers: np.ndarray
    parent_indices: np.ndarray
    children: tuple[np.ndarray, ...]
    translator_order: int
    grid_order: int
    grid: MLFMMDirectionalGrid
    far_offset_batches: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]
    offset_diagonals: dict[tuple[int, int, int], np.ndarray]


@dataclass(frozen=True)
class MLFMMTransferOperators:
    """Sampled parent/child transfers grouped by child-to-parent shift.

    Each shift's child and parent ids are strictly increasing. Across shifts,
    child ids form a disjoint cover of the child level.
    """

    child_level: int
    parent_level: int
    interpolation: DirectionalTransfer
    anterpolation: DirectionalTransfer
    batches_by_shift: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]
    phase_up_by_shift: dict[tuple[int, int, int], np.ndarray]
    phase_down_by_shift: dict[tuple[int, int, int], np.ndarray]


@dataclass(frozen=True)
class MLFMMMultilevelOperators:
    """Sampled hierarchy with direct particle boundaries at its leaf grid."""

    partition: MLFMMPartition
    source_order: int
    levels: tuple[MLFMMLevelOperators, ...]
    particle_basis: np.ndarray
    transfers: tuple[MLFMMTransferOperators, ...]
    leaf_level: int
    hf_start_level: int
    hf_end_level: int
    leaf_groups: tuple[MLFMMLeafApplyGroup, ...]


@dataclass
class MLFMMCouplingOperator:
    """Prepared NumPy MLFMM coupling operator with structured stage metadata.

    The near part stays exact on the resolved leaf partition. The far part is
    applied through either a single occupied-leaf sampled level or a multilevel
    occupied-box hierarchy, depending on the resolved stage.

    Precision policy:
    - `near_dtype` follows the requested operator compute precision.
    - `far_dtype` is fixed to complex128 for the sampled-far hierarchy.
    - `dtype` controls the public coupling output dtype.
    """

    lmax: int
    k: complex
    positions: np.ndarray
    radial_lut: RadialLUT
    resolved_plan: MLFMMResolvedPlan
    dtype: np.dtype = COMPLEX128_DTYPE
    near_dtype: np.dtype = COMPLEX128_DTYPE
    far_dtype: np.dtype = COMPLEX128_DTYPE
    cache_translation_blocks: bool = False
    single_level: MLFMMSingleLevelOperators | None = None
    multilevel: MLFMMMultilevelOperators | None = None
    _exact_block_cache: dict[tuple[int, int], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if self.resolved_plan.stage == "single_level" and self.single_level is None:
            raise ValueError("single_level operators are required for single-level MLFMM coupling.")
        if self.resolved_plan.stage == "multilevel" and self.multilevel is None:
            raise ValueError("multilevel operators are required for multilevel MLFMM coupling.")
        if self.resolved_plan.stage == "direct":
            raise ValueError("MLFMMCouplingOperator is not used for the direct stage.")
        if np.dtype(self.far_dtype) != np.dtype(np.complex128):
            raise ValueError(
                "MLFMM sampled-far path requires `far_dtype=complex128` for stability."
            )
        if self.cache_translation_blocks and self._exact_block_cache is None:
            self._exact_block_cache = {}

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply the prepared MLFMM coupling operator `W`."""

        if self.resolved_plan.stage == "single_level":
            if self.single_level is None:
                raise RuntimeError("Internal error: single-level operators are missing.")
            near_dtype = np.dtype(self.near_dtype)
            far_dtype = np.dtype(self.far_dtype)
            y_near, y_far = apply_single_level_mlfmm(
                lmax=int(self.lmax),
                k=self.k,
                positions=self.positions,
                x=x,
                operators=self.single_level,
                radial_lut=self.radial_lut,
                near_dtype=near_dtype,
                far_dtype=far_dtype,
                block_cache=self._exact_block_cache,
            )
            y_total = np.asarray(y_near, dtype=far_dtype) + np.asarray(y_far, dtype=far_dtype)
            return np.asarray(y_total, dtype=self.dtype)
        if self.resolved_plan.stage == "multilevel":
            if self.multilevel is None:
                raise RuntimeError("Internal error: multilevel operators are missing.")
            near_dtype = np.dtype(self.near_dtype)
            far_dtype = np.dtype(self.far_dtype)
            y_near, y_far = apply_multilevel_mlfmm(
                lmax=int(self.lmax),
                k=self.k,
                positions=self.positions,
                x=x,
                operators=self.multilevel,
                radial_lut=self.radial_lut,
                near_dtype=near_dtype,
                far_dtype=far_dtype,
                block_cache=self._exact_block_cache,
            )
            y_total = np.asarray(y_near, dtype=far_dtype) + np.asarray(y_far, dtype=far_dtype)
            return np.asarray(y_total, dtype=self.dtype)
        raise RuntimeError(f"Unsupported MLFMM stage {self.resolved_plan.stage!r}.")

    def apply_adjoint(self, x: np.ndarray) -> np.ndarray:
        """Apply the Hermitian adjoint of the prepared MLFMM coupling ``W``."""

        near_dtype = np.dtype(self.near_dtype)
        far_dtype = np.dtype(self.far_dtype)
        if self.resolved_plan.stage == "single_level":
            if self.single_level is None:
                raise RuntimeError("Internal error: single-level operators are missing.")
            y_near, y_far = _apply_single_level_mlfmm_adjoint(
                lmax=int(self.lmax),
                k=self.k,
                positions=self.positions,
                x=x,
                operators=self.single_level,
                radial_lut=self.radial_lut,
                near_dtype=near_dtype,
                far_dtype=far_dtype,
                block_cache=self._exact_block_cache,
            )
        elif self.resolved_plan.stage == "multilevel":
            if self.multilevel is None:
                raise RuntimeError("Internal error: multilevel operators are missing.")
            y_near, y_far = _apply_multilevel_mlfmm_adjoint(
                lmax=int(self.lmax),
                k=self.k,
                positions=self.positions,
                x=x,
                operators=self.multilevel,
                radial_lut=self.radial_lut,
                near_dtype=near_dtype,
                far_dtype=far_dtype,
                block_cache=self._exact_block_cache,
            )
        else:
            raise RuntimeError(f"Unsupported MLFMM stage {self.resolved_plan.stage!r}.")
        return np.asarray(
            np.asarray(y_near, dtype=far_dtype) + np.asarray(y_far, dtype=far_dtype),
            dtype=self.dtype,
        )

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

        stage = str(self.resolved_plan.stage)
        if stage == "single_level":
            if self.single_level is None:
                raise RuntimeError("Internal error: single-level operators are missing.")
            grid = self.single_level.grid
            return {
                "stage": stage,
                "leaf_level": int(self.resolved_plan.selected_depth),
                "hf_start_level": int(self.resolved_plan.selected_depth),
                "hf_end_level": int(self.resolved_plan.selected_depth),
                "transfer_edges": [],
                "levels": {
                    "n_levels": 1,
                    "translator_orders": [int(self.single_level.translator_order)],
                    "grid_orders": [int(self.single_level.grid_order)],
                    "direction_counts": [int(grid.directions.shape[0])],
                    "levels": [
                        {
                            "level": int(self.resolved_plan.selected_depth),
                            "n_boxes": len(self.single_level.leaf_cell_coords),
                            "translator_order": int(self.single_level.translator_order),
                            "grid_order": int(self.single_level.grid_order),
                            "n_directions": int(grid.directions.shape[0]),
                            "parity_from_hf_start": 0,
                        }
                    ],
                },
            }
        if stage == "multilevel":
            if self.multilevel is None:
                raise RuntimeError("Internal error: multilevel operators are missing.")
            levels = self.multilevel.levels
            hf_start_level = int(self.multilevel.hf_start_level)
            return {
                "stage": stage,
                "leaf_level": int(self.multilevel.leaf_level),
                "hf_start_level": int(self.multilevel.hf_start_level),
                "hf_end_level": int(self.multilevel.hf_end_level),
                "transfer_edges": [
                    {
                        "child_level": int(transfer.child_level),
                        "parent_level": int(transfer.parent_level),
                    }
                    for transfer in self.multilevel.transfers
                ],
                "levels": {
                    "n_levels": len(levels),
                    "translator_orders": [int(level.translator_order) for level in levels],
                    "grid_orders": [int(level.grid_order) for level in levels],
                    "direction_counts": sorted(
                        {int(level.grid.directions.shape[0]) for level in levels}
                    ),
                    "levels": [
                        {
                            "level": int(level.level),
                            "n_boxes": int(level.coords.shape[0]),
                            "translator_order": int(level.translator_order),
                            "grid_order": int(level.grid_order),
                            "n_directions": int(level.grid.directions.shape[0]),
                            "parity_from_hf_start": int((int(level.level) - hf_start_level) % 2),
                        }
                        for level in levels
                    ],
                },
            }
        raise RuntimeError(f"Unsupported MLFMM stage {self.resolved_plan.stage!r}.")

    def memory_diagnostics(self) -> dict[str, object]:
        """Return stage-aware NumPy memory and state diagnostics."""

        stage = str(self.resolved_plan.stage)
        if stage == "single_level":
            if self.single_level is None:
                raise RuntimeError("Internal error: single-level operators are missing.")
            return _sampled_memory_diagnostics(
                lmax=int(self.lmax),
                n_particles=int(self.positions.shape[0]),
                near_dtype=np.dtype(self.near_dtype),
                far_dtype=np.dtype(self.far_dtype),
                plan_summary=self.plan_summary(),
                operators=self.single_level,
            )
        if stage == "multilevel":
            if self.multilevel is None:
                raise RuntimeError("Internal error: multilevel operators are missing.")
            return _sampled_memory_diagnostics(
                lmax=int(self.lmax),
                n_particles=int(self.positions.shape[0]),
                near_dtype=np.dtype(self.near_dtype),
                far_dtype=np.dtype(self.far_dtype),
                plan_summary=self.plan_summary(),
                operators=self.multilevel,
            )
        raise RuntimeError(f"Unsupported MLFMM stage {self.resolved_plan.stage!r}.")


def _validate_positions_and_radii(
    positions: np.ndarray,
    particle_circumscribing_radii: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(positions, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3). Got {pts.shape}.")
    radii = np.asarray(particle_circumscribing_radii, dtype=float).reshape(-1)
    if radii.size != pts.shape[0]:
        raise ValueError(
            "particle_circumscribing_radii must match positions.shape[0]. "
            f"Got {radii.size} vs {pts.shape[0]}."
        )
    if np.any(radii < 0.0):
        raise ValueError("particle_circumscribing_radii must be non-negative.")
    return pts, radii


def select_mlfmm_stage(depth: int) -> MLFMMStage:
    """Map resolved depth to direct, single-level, or multilevel MLFMM.

    Depth 0-1 stays on the exact pairwise path, depth 2 activates one occupied
    leaf level, and deeper trees activate the multilevel high-frequency
    hierarchy.
    """

    depth_i = int(depth)
    if depth_i <= 1:
        return "direct"
    if depth_i == 2:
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

    occupancies = np.asarray(
        [leaf.particle_indices.size for leaf in partition.leaves],
        dtype=np.int64,
    )
    leaf_side_length = partition.leaves[0].side_length if partition.leaves else root_side_length
    return MLFMMResolvedPlan(
        stage=select_mlfmm_stage(selected_depth),
        selected_depth=int(selected_depth),
        depth_from_occupancy=int(depth_from_occupancy),
        depth_from_size_floor=int(depth_from_size_floor),
        max_depth=int(resolved_options.max_depth),
        max_leaf_particles=int(resolved_options.max_leaf_particles),
        leaf_size_radius_factor=float(resolved_options.leaf_size_radius_factor),
        root_side_length=float(root_side_length),
        leaf_side_length=float(leaf_side_length),
        max_global_radius=float(max_global_radius),
        occupied_leaf_count=len(partition.leaves),
        max_particles_per_leaf=int(np.max(occupancies)) if occupancies.size else 0,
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
    """Estimate the cutoff using the same face size at every active level.

    The face is an effective size for this accuracy policy, not a bound on all
    three-dimensional offsets. Partitioning, physical phases and radial table
    support retain their actual geometric lengths.
    """

    face_length = math.sqrt(2.0) * 2.0 * float(box_half_size)
    base = estimate_rokhlin_order(abs(k) * face_length, accuracy=int(accuracy)) + int(additive)
    return int(max(int(particle_lmax), base))


def _leaf_cell_coords(partition: MLFMMPartition) -> dict[int, tuple[int, int, int]]:
    """Return integer leaf cell coordinates for one uniform occupied leaf level."""

    if not partition.leaves:
        return {}
    cell_size = 2.0 * float(partition.leaves[0].half_size)
    mins = np.asarray(partition.root_center, dtype=float) - float(partition.root_half_size)
    out: dict[int, tuple[int, int, int]] = {}
    for leaf in partition.leaves:
        scaled = np.rint((np.asarray(leaf.center) - mins) / cell_size - 0.5).astype(np.int64)
        out[int(leaf.id)] = (int(scaled[0]), int(scaled[1]), int(scaled[2]))
    return out


def _leaf_offset_batches(
    partition: MLFMMPartition,
    cell_coords: dict[int, tuple[int, int, int]],
) -> dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]:
    """Group directed far leaf interactions by relative offset.

    Partition construction intentionally omits explicit global far-pair storage
    to avoid quadratic host memory. Single-level plans have at most 64 leaves,
    so we rebuild far offsets locally from leaf coordinates here.
    """

    if not partition.leaves:
        return {}

    leaf_ids = np.asarray([int(leaf.id) for leaf in partition.leaves], dtype=np.int64)
    coords = np.asarray([cell_coords[int(leaf_id)] for leaf_id in leaf_ids], dtype=np.int64)
    local_batches = _coords_far_offset_batches(coords)
    return {
        offset: (
            np.ascontiguousarray(leaf_ids[np.asarray(src_local, dtype=np.int64)], dtype=np.int64),
            np.ascontiguousarray(leaf_ids[np.asarray(dst_local, dtype=np.int64)], dtype=np.int64),
        )
        for offset, (src_local, dst_local) in local_batches.items()
    }


def _coords_to_centers(
    coords: np.ndarray,
    *,
    root_center: np.ndarray,
    root_half_size: float,
    level: int,
) -> np.ndarray:
    """Map integer box coordinates at one level to physical centers."""

    mins = np.asarray(root_center, dtype=float) - float(root_half_size)
    cell_size = (2.0 * float(root_half_size)) / float(1 << int(level))
    return mins[None, :] + (np.asarray(coords, dtype=float) + 0.5) * cell_size


def _coords_far_offset_batches(
    coords: np.ndarray,
) -> dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]:
    """Group far box pairs by offset with increasing source and target ids."""

    coords_arr = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
    grouped: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for i in range(coords_arr.shape[0]):
        for j in range(i + 1, coords_arr.shape[0]):
            delta = coords_arr[j] - coords_arr[i]
            if int(np.max(np.abs(delta))) <= 1:
                continue
            offset = (int(delta[0]), int(delta[1]), int(delta[2]))
            grouped.setdefault(offset, []).append((i, j))
            reverse_offset = (-offset[0], -offset[1], -offset[2])
            grouped.setdefault(reverse_offset, []).append((j, i))
    return {
        offset: (
            np.asarray([pair[0] for pair in pairs], dtype=np.int64),
            np.asarray([pair[1] for pair in pairs], dtype=np.int64),
        )
        for offset, pairs in grouped.items()
    }


def _coords_near_neighbors(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return packed same-level occupied-box neighbors within one Chebyshev cell.

    The output is `(offsets, flat_indices)` where neighbors for destination box
    `i` are stored in `flat_indices[offsets[i]:offsets[i+1]]`.
    """

    coords_arr = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
    n_boxes = int(coords_arr.shape[0])
    offsets = np.zeros((n_boxes + 1,), dtype=np.int32)
    if n_boxes == 0:
        return offsets, np.zeros((0,), dtype=np.int32)

    lookup = {
        (int(coord[0]), int(coord[1]), int(coord[2])): int(idx)
        for idx, coord in enumerate(coords_arr)
    }
    flat_rows: list[np.ndarray] = []
    cursor = 0
    for dst, coord in enumerate(coords_arr):
        cx, cy, cz = int(coord[0]), int(coord[1]), int(coord[2])
        row: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    src = lookup.get((cx + dx, cy + dy, cz + dz))
                    if src is not None:
                        row.append(int(src))
        row_arr = np.asarray(sorted(row), dtype=np.int32)
        flat_rows.append(row_arr)
        cursor += int(row_arr.size)
        offsets[dst + 1] = int(cursor)
    flat = (
        np.concatenate(flat_rows, dtype=np.int32) if flat_rows else np.zeros((0,), dtype=np.int32)
    )
    return offsets, flat


def _build_multilevel_far_offset_batches(
    *,
    coords: np.ndarray,
    parent_indices: np.ndarray,
    near_neighbors: tuple[np.ndarray, np.ndarray],
    parent_near_neighbors: tuple[np.ndarray, np.ndarray],
    children_by_parent: tuple[np.ndarray, ...],
    progress_desc: str | None = None,
) -> dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]:
    """Group multilevel far pairs owned by this level only.

    Ownership follows the validated high-frequency hierarchy policy: a same-level
    interaction is handled at this level only when the source and target boxes
    are not near neighbors themselves, but their parents are near neighbors.
    This avoids double-counting the far field across multiple hierarchy levels.
    Lexicographic coordinates and fixed offsets make both index arrays strictly
    increasing within each batch.
    """

    coords_arr = np.asarray(coords, dtype=np.int64).reshape(-1, 3)
    if coords_arr.shape[0] == 0:
        return {}

    near_offsets, near_flat = near_neighbors
    parent_near_offsets, parent_near_flat = parent_near_neighbors
    grouped: dict[tuple[int, int, int], list[list[int]]] = {}
    dst_iter = (
        tqdm(range(coords_arr.shape[0]), desc=progress_desc, unit="box")
        if progress_desc is not None
        else range(coords_arr.shape[0])
    )
    for dst in dst_iter:
        parent = int(parent_indices[dst])
        if parent < 0:
            continue
        near_set = set(
            int(v) for v in near_flat[int(near_offsets[dst]) : int(near_offsets[dst + 1])].tolist()
        )
        candidates: set[int] = set()
        for near_parent in parent_near_flat[
            int(parent_near_offsets[parent]) : int(parent_near_offsets[parent + 1])
        ]:
            for src in children_by_parent[int(near_parent)]:
                src_i = int(src)
                if src_i == dst or src_i in near_set:
                    continue
                candidates.add(src_i)
        for src in sorted(candidates):
            offset = (
                int(coords_arr[dst, 0] - coords_arr[src, 0]),
                int(coords_arr[dst, 1] - coords_arr[src, 1]),
                int(coords_arr[dst, 2] - coords_arr[src, 2]),
            )
            batch = grouped.setdefault(offset, [[], []])
            batch[0].append(int(src))
            batch[1].append(int(dst))
    return {
        offset: (
            np.asarray(src, dtype=np.int64),
            np.asarray(dst, dtype=np.int64),
        )
        for offset, (src, dst) in grouped.items()
    }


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
    dtype: np.dtype,
) -> np.ndarray:
    """Return the weighted sampled Rokhlin translator for one box offset."""

    tr = np.asarray(delta, dtype=float).reshape(3)
    radius = float(np.linalg.norm(tr))
    if radius == 0.0:
        return np.asarray(weights, dtype=dtype)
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
        abs(hankel[0]) > 0 and np.finfo(dtype).eps * peak >= abs(hankel[0])
    ):
        raise ValueError(
            "Sampled MLFMM Hankel dynamic range exceeds sampled-far precision "
            f"(order={int(truncation_order)}, |k*r|={abs(complex(k) * radius):.6g}). "
            "Use pairwise coupling or larger leaf boxes."
        )
    return np.asarray(transfer * np.asarray(weights, dtype=float), dtype=dtype)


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


def _single_level_offset_index_bytes(
    offset_batches: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
) -> int:
    """Return grouped offset index bytes for one same-level schedule."""

    total = 0
    for src_idx, dst_idx in offset_batches.values():
        total += int(np.asarray(src_idx, dtype=np.int64).nbytes)
        total += int(np.asarray(dst_idx, dtype=np.int64).nbytes)
    return int(total)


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
        for phase in transfer.phase_up_by_shift.values():
            phase_bytes += int(np.asarray(phase, dtype=np.complex128).nbytes)
        for phase in transfer.phase_down_by_shift.values():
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
    far_dtype: np.dtype,
    plan_summary: dict[str, int | float | str],
    operators: MLFMMSingleLevelOperators | MLFMMMultilevelOperators,
) -> dict[str, object]:
    """Report direct-boundary storage and full NumPy hierarchy state sizes.

    Workspace figures describe one RHS and exclude transient array-library
    contractions. They are representation estimates, not process-wide peaks.
    """
    grids: tuple[MLFMMDirectionalGrid, ...]
    batches: tuple[dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]], ...]
    diagonals: tuple[dict[tuple[int, int, int], np.ndarray], ...]
    sizes: tuple[int, ...]
    if isinstance(operators, MLFMMSingleLevelOperators):
        grids = (operators.grid,)
        batches = (operators.far_offset_batches,)
        diagonals = (operators.offset_diagonals,)
        sizes = (len(operators.partition.leaves),)
        transfers: tuple[MLFMMTransferOperators, ...] = ()
        stage = "single_level"
    else:
        grids = tuple(level.grid for level in operators.levels)
        batches = tuple(level.far_offset_batches for level in operators.levels)
        diagonals = tuple(level.offset_diagonals for level in operators.levels)
        sizes = tuple(len(level.coords) for level in operators.levels)
        transfers = operators.transfers
        stage = "multilevel"
    directional_bytes = sum(
        size * 2 * len(grid.directions) * np.dtype(far_dtype).itemsize
        for size, grid in zip(sizes, grids, strict=True)
    )
    transfer_bytes = _transfer_schedule_nbytes(transfers)
    return {
        "stage": stage,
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
            "outgoing_hierarchy_bytes": int(directional_bytes),
            "incoming_hierarchy_bytes": int(directional_bytes),
            "full_far_hierarchy_bytes": int(2 * directional_bytes),
        },
        "prepared_bytes": {
            "particle_basis_bytes": int(operators.particle_basis.nbytes),
            "directional_grid_bytes": sum(
                _directional_grid_nbytes(grid)
                for grid in {id(grid): grid for grid in grids}.values()
            ),
            "same_level_offset_index_bytes": sum(
                _single_level_offset_index_bytes(x) for x in batches
            ),
            "same_level_offset_diagonal_bytes": sum(
                array.nbytes for mapping in diagonals for array in mapping.values()
            ),
            "transfer_map_bytes": transfer_bytes["map_bytes"],
            "transfer_phase_bytes": transfer_bytes["phase_bytes"],
            "transfer_batch_index_bytes": transfer_bytes["batch_index_bytes"],
        },
    }


def _group_leaves_by_occupancy(partition: MLFMMPartition) -> tuple[tuple[MLFMMBox, ...], ...]:
    """Return occupied leaves grouped by uniform particle occupancy."""

    leaves = tuple(sorted(partition.leaves, key=lambda leaf: int(leaf.id)))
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


def _particle_states(x: np.ndarray, n_particles: int, source_order: int) -> np.ndarray:
    """View particle coefficients with an explicit RHS axis."""
    nm = n_modes(source_order)
    values = np.asarray(x)
    if values.size % (n_particles * nm):
        raise ValueError("Coefficient shape does not match the prepared particles and degree.")
    return values.reshape(n_particles, nm, -1)


def _flatten_coupling_result(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Keep the coupling vector/matrix protocol while allowing particle-shaped inputs."""
    source = np.asarray(x)
    if source.ndim == 2 and source.shape[0] == values.shape[0] * values.shape[1]:
        return values.reshape(source.shape)
    if source.ndim == 3:
        return values.reshape(source.shape)
    return values.reshape(-1)


def _aggregate_leaf_directions(
    *,
    k: complex,
    x: np.ndarray,
    operators: MLFMMSingleLevelOperators | MLFMMMultilevelOperators,
) -> np.ndarray:
    n_particles = sum(group.particle_indices.size for group in operators.leaf_groups)
    states = _particle_states(
        np.asarray(x, dtype=np.complex128), n_particles, operators.source_order
    )
    grid = (
        operators.grid
        if isinstance(operators, MLFMMSingleLevelOperators)
        else operators.levels[operators.leaf_level].grid
    )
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
    operators: MLFMMSingleLevelOperators | MLFMMMultilevelOperators,
) -> np.ndarray:
    n_particles = sum(group.particle_indices.size for group in operators.leaf_groups)
    grid = (
        operators.grid
        if isinstance(operators, MLFMMSingleLevelOperators)
        else operators.levels[operators.leaf_level].grid
    )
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
) -> np.ndarray:
    """Apply exact interactions for leaf-near particle pairs only."""

    arr = _particle_states(np.asarray(x, dtype=dtype), np.asarray(positions).shape[0], lmax)
    y = np.zeros_like(arr, dtype=dtype)
    ab5 = translation_ab5_table(int(lmax), dtype=np.complex128)
    for a, b in partition.leaf_near_pairs:
        leaf_a = partition.leaves[a]
        leaf_b = partition.leaves[b]
        if a == b:
            for i in leaf_a.particle_indices:
                for j in leaf_a.particle_indices:
                    if int(i) == int(j):
                        continue
                    key = (int(i), int(j))
                    wij = block_cache.get(key) if block_cache is not None else None
                    if wij is None:
                        wij = translation_block(
                            int(lmax),
                            k,
                            np.asarray(positions[int(i)] - positions[int(j)], dtype=float),
                            ab5=ab5,
                            radial_lut=radial_lut,
                        )
                        if block_cache is not None:
                            block_cache[key] = wij
                    y[int(i)] += np.asarray(wij, dtype=dtype) @ arr[int(j)]
            continue
        for i in leaf_a.particle_indices:
            for j in leaf_b.particle_indices:
                key_ij = (int(i), int(j))
                wij = block_cache.get(key_ij) if block_cache is not None else None
                if wij is None:
                    wij = translation_block(
                        int(lmax),
                        k,
                        np.asarray(positions[int(i)] - positions[int(j)], dtype=float),
                        ab5=ab5,
                        radial_lut=radial_lut,
                    )
                    if block_cache is not None:
                        block_cache[key_ij] = wij
                key_ji = (int(j), int(i))
                wji = block_cache.get(key_ji) if block_cache is not None else None
                if wji is None:
                    wji = translation_block(
                        int(lmax),
                        k,
                        np.asarray(positions[int(j)] - positions[int(i)], dtype=float),
                        ab5=ab5,
                        radial_lut=radial_lut,
                    )
                    if block_cache is not None:
                        block_cache[key_ji] = wji
                y[int(i)] += np.asarray(wij, dtype=dtype) @ arr[int(j)]
                y[int(j)] += np.asarray(wji, dtype=dtype) @ arr[int(i)]
    return _flatten_coupling_result(y, x)


def _exact_leaf_near_adjoint_apply(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    x: np.ndarray,
    partition: MLFMMPartition,
    radial_lut: RadialLUT | None,
    dtype: np.dtype,
    block_cache: dict[tuple[int, int], np.ndarray] | None = None,
) -> np.ndarray:
    """Apply the Hermitian adjoint of the exact leaf-near interactions."""

    arr = _particle_states(np.asarray(x, dtype=dtype), np.asarray(positions).shape[0], lmax)
    arr_conj = np.conjugate(arr)
    y = np.zeros_like(arr, dtype=dtype)
    ab5 = translation_ab5_table(int(lmax), dtype=np.complex128)
    positions_arr = np.asarray(positions, dtype=float)

    def block(i: int, j: int) -> np.ndarray:
        key = (int(i), int(j))
        wij = block_cache.get(key) if block_cache is not None else None
        if wij is None:
            wij = translation_block(
                int(lmax),
                k,
                np.asarray(positions_arr[int(i)] - positions_arr[int(j)], dtype=float),
                ab5=ab5,
                radial_lut=radial_lut,
            )
            if block_cache is not None:
                block_cache[key] = wij
        return np.asarray(wij, dtype=dtype)

    for a, b in partition.leaf_near_pairs:
        leaf_a = partition.leaves[int(a)]
        leaf_b = partition.leaves[int(b)]
        for i in leaf_a.particle_indices:
            for j in leaf_b.particle_indices:
                if int(i) == int(j):
                    continue
                wij = block(int(i), int(j))
                # Forward contributes y[i] += W_ij x[j].  Its adjoint adds
                # W_ij^H x[i] to the source particle j.
                y[int(j)] += np.conjugate(wij.T @ arr_conj[int(i)])
                if int(a) != int(b):
                    wji = block(int(j), int(i))
                    y[int(i)] += np.conjugate(wji.T @ arr_conj[int(j)])
    return _flatten_coupling_result(y, x)


def _populate_exact_leaf_near_cache(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    partition: MLFMMPartition,
    radial_lut: RadialLUT | None,
    block_cache: dict[tuple[int, int], np.ndarray] | None,
) -> None:
    """Populate cached exact leaf-near translation blocks without a matvec pass."""

    if block_cache is None:
        return
    ab5 = translation_ab5_table(int(lmax), dtype=np.complex128)
    positions_arr = np.asarray(positions, dtype=float)
    for a, b in partition.leaf_near_pairs:
        leaf_a = partition.leaves[a]
        leaf_b = partition.leaves[b]
        if a == b:
            for i in leaf_a.particle_indices:
                for j in leaf_a.particle_indices:
                    if int(i) == int(j):
                        continue
                    key_ij = (int(i), int(j))
                    if key_ij not in block_cache:
                        block_cache[key_ij] = translation_block(
                            int(lmax),
                            k,
                            np.asarray(positions_arr[int(i)] - positions_arr[int(j)], dtype=float),
                            ab5=ab5,
                            radial_lut=radial_lut,
                        )
            continue
        for i in leaf_a.particle_indices:
            for j in leaf_b.particle_indices:
                key_ij = (int(i), int(j))
                if key_ij not in block_cache:
                    block_cache[key_ij] = translation_block(
                        int(lmax),
                        k,
                        np.asarray(positions_arr[int(i)] - positions_arr[int(j)], dtype=float),
                        ab5=ab5,
                        radial_lut=radial_lut,
                    )
                key_ji = (int(j), int(i))
                if key_ji not in block_cache:
                    block_cache[key_ji] = translation_block(
                        int(lmax),
                        k,
                        np.asarray(positions_arr[int(j)] - positions_arr[int(i)], dtype=float),
                        ab5=ab5,
                        radial_lut=radial_lut,
                    )


def build_single_level_mlfmm_operators(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    partition: MLFMMPartition,
    minimum_grid_order: int | None = None,
    translator_order: int | None = None,
    accuracy_level: int = _DEFAULT_MLFMM_ACCURACY_LEVEL,
    order_additive: int = _DEFAULT_MLFMM_ORDER_ADDITIVE,
    angular_grid_factor: float = _DEFAULT_MLFMM_ANGULAR_GRID_FACTOR,
    dtype: np.dtype | type[np.complexfloating] | type[np.complex128] = np.complex128,
) -> MLFMMSingleLevelOperators:
    """Prepare direct particle boundaries and sampled leaf-level translation."""
    if not partition.leaves:
        raise ValueError("single-level MLFMM requires at least one occupied leaf.")
    half_size = float(partition.leaves[0].half_size)
    order = (
        translation_order_rokhlin_like(
            particle_lmax=lmax,
            k=k,
            box_half_size=half_size,
            accuracy=accuracy_level,
            additive=order_additive,
        )
        if translator_order is None
        else int(translator_order)
    )
    # Requested receiving degree raises the representation floor as in the
    # ordinary source boundary; it is not truncated to the solved degree.
    minimum = 0 if minimum_grid_order is None else int(minimum_grid_order)
    if translator_order is None:
        order = max(order, minimum)
    grid_order = _angular_grid_order(max(lmax, order, minimum), angular_grid_factor)
    grid = directional_grid(grid_order)
    leaf_coords = _leaf_cell_coords(partition)
    batches = _leaf_offset_batches(partition, leaf_coords)
    diagonals = {
        offset: _sampled_rokhlin_translator(
            _offset_delta_from_half_size(half_size, offset),
            k=complex(k),
            truncation_order=order,
            directions=grid.directions,
            weights=grid.weights,
            dtype=np.dtype(dtype),
        )
        for offset in batches
    }
    _, basis = sampled_particle_basis(lmax, grid_order)
    return MLFMMSingleLevelOperators(
        partition=partition,
        source_order=lmax,
        translator_order=order,
        grid_order=grid_order,
        grid=grid,
        particle_basis=basis,
        leaf_cell_coords=leaf_coords,
        far_offset_batches=batches,
        offset_diagonals=diagonals,
        leaf_groups=_build_leaf_apply_groups(positions=positions, partition=partition),
    )


def _single_level_translate(
    values: np.ndarray, operators: MLFMMSingleLevelOperators, *, adjoint: bool = False
) -> np.ndarray:
    result = np.zeros_like(values)
    for offset, (source, target) in operators.far_offset_batches.items():
        diagonal = operators.offset_diagonals[offset]
        if adjoint:
            source, target = target, source
            diagonal = diagonal.conj()
        # A fixed spatial offset maps each source to a unique target row.
        result[target] += values[source] * diagonal[None, None, :, None]
    return result


def _single_level_incoming_directions(
    *,
    k: complex,
    x: np.ndarray,
    operators: MLFMMSingleLevelOperators,
    far_out_dtype: np.dtype = COMPLEX128_DTYPE,
) -> np.ndarray:
    """Return weighted physical incoming leaf channels, with an explicit RHS axis."""
    outgoing = _aggregate_leaf_directions(k=k, x=x, operators=operators)
    return np.asarray(_single_level_translate(outgoing, operators), dtype=far_out_dtype)


def apply_single_level_mlfmm(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    x: np.ndarray,
    operators: MLFMMSingleLevelOperators,
    radial_lut: RadialLUT | None = None,
    dtype: np.dtype | type[np.complexfloating] | type[np.complex128] = np.complex128,
    near_dtype: np.dtype | type[np.complexfloating] | type[np.complex128] | None = None,
    far_dtype: np.dtype | type[np.complexfloating] | type[np.complex128] | None = None,
    block_cache: dict[tuple[int, int], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact leaf-near interactions and sampled single-level far interactions."""
    near_out_dtype = np.dtype(dtype if near_dtype is None else near_dtype)
    far_out_dtype = np.dtype(dtype if far_dtype is None else far_dtype)
    y_near = _exact_leaf_near_apply(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        partition=operators.partition,
        radial_lut=radial_lut,
        dtype=near_out_dtype,
        block_cache=block_cache,
    )
    incoming = _single_level_incoming_directions(
        k=k,
        x=x,
        operators=operators,
        far_out_dtype=far_out_dtype,
    )
    y_far = _receive_leaf_directions(
        k=complex(k).conjugate(), incoming=incoming, operators=operators
    )
    return y_near, np.asarray(_flatten_coupling_result(y_far, x), dtype=far_out_dtype)


def build_multilevel_mlfmm_operators(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    partition: MLFMMPartition,
    translator_order: int | None = None,
    minimum_grid_order: int | None = None,
    accuracy_level: int = _DEFAULT_MLFMM_ACCURACY_LEVEL,
    order_additive: int = _DEFAULT_MLFMM_ORDER_ADDITIVE,
    angular_grid_factor: float = _DEFAULT_MLFMM_ANGULAR_GRID_FACTOR,
    dtype: np.dtype | type[np.complexfloating] | type[np.complex128] = np.complex128,
    show_progress: bool = False,
) -> MLFMMMultilevelOperators:
    """Build multilevel sampled HF operators over occupied boxes only.

    The hierarchy stores only occupied boxes, together with same-level far
    batches and parent/child transfer operators for the upward and downward
    sampled passes. Every far ownership level from level 2 through the leaves
    is included. Depth is controlled by the partition, never by skipping work.
    """

    if not partition.leaves:
        raise ValueError("multilevel MLFMM requires at least one occupied leaf.")
    out_dtype = np.dtype(dtype)
    leaf_level = int(partition.depth)
    hf_end_level = int(leaf_level)
    # Root children cannot be far from one another; ownership starts at level 2.
    hf_start_level = min(2, leaf_level)
    leaf_coords = _leaf_cell_coords(partition)
    coords_by_level: list[np.ndarray] = [
        np.zeros((0, 3), dtype=np.int64) for _ in range(leaf_level + 1)
    ]
    coords_by_level[leaf_level] = np.asarray(
        sorted({leaf_coords[int(leaf.id)] for leaf in partition.leaves}),
        dtype=np.int64,
    ).reshape(-1, 3)
    for level in range(leaf_level - 1, -1, -1):
        coords_by_level[level] = np.asarray(
            sorted({tuple((coord // 2).tolist()) for coord in coords_by_level[level + 1]}),
            dtype=np.int64,
        ).reshape(-1, 3)

    near_neighbors_by_level: list[tuple[np.ndarray, np.ndarray]] = []
    for level in range(len(coords_by_level)):
        near_neighbors_by_level.append(_coords_near_neighbors(coords_by_level[level]))

    levels: list[MLFMMLevelOperators] = []
    level_progress = (
        tqdm(range(leaf_level + 1), desc="[MLFMM] build levels", unit="level")
        if show_progress
        else None
    )
    level_iter = level_progress if level_progress is not None else range(leaf_level + 1)
    for level in level_iter:
        if level_progress is not None:
            level_progress.set_postfix_str(f"L{level}: topology", refresh=True)
        coords = coords_by_level[level]
        if level == 0:
            parent_indices = np.full((coords.shape[0],), -1, dtype=np.int64)
        else:
            parent_lookup = {
                tuple(int(v) for v in coords_by_level[level - 1][idx]): idx
                for idx in range(coords_by_level[level - 1].shape[0])
            }
            parent_indices = np.asarray(
                [
                    parent_lookup[(int(coord[0] // 2), int(coord[1] // 2), int(coord[2] // 2))]
                    for coord in coords
                ],
                dtype=np.int64,
            )
        if level < leaf_level:
            children_lists: list[list[int]] = [[] for _ in range(coords.shape[0])]
            next_parent_lookup = {
                tuple(int(v) for v in coords[idx]): idx for idx in range(coords.shape[0])
            }
            for child_idx, child_coord in enumerate(coords_by_level[level + 1]):
                parent_idx = next_parent_lookup[
                    (int(child_coord[0] // 2), int(child_coord[1] // 2), int(child_coord[2] // 2))
                ]
                children_lists[int(parent_idx)].append(int(child_idx))
            children = tuple(np.asarray(items, dtype=np.int64) for items in children_lists)
        else:
            children = tuple(np.zeros((0,), dtype=np.int64) for _ in range(coords.shape[0]))

        if level == 0:
            children_by_parent_current = tuple(np.zeros((0,), dtype=np.int64) for _ in range(1))
        else:
            parent_count = int(coords_by_level[level - 1].shape[0])
            current_children_lists: list[list[int]] = [[] for _ in range(parent_count)]
            for child_idx, parent_idx_raw in enumerate(parent_indices):
                parent_idx = int(parent_idx_raw)
                current_children_lists[parent_idx].append(int(child_idx))
            children_by_parent_current = tuple(
                np.asarray(items, dtype=np.int64) for items in current_children_lists
            )

        half_size = float(partition.root_half_size) / float(1 << level)
        active = hf_start_level <= level <= hf_end_level
        if active:
            level_order = (
                translation_order_rokhlin_like(
                    particle_lmax=int(lmax),
                    k=k,
                    box_half_size=half_size,
                    accuracy=int(accuracy_level),
                    additive=int(order_additive),
                )
                if translator_order is None
                else int(translator_order)
            )
            minimum = 0 if minimum_grid_order is None else int(minimum_grid_order)
            if translator_order is None:
                level_order = max(level_order, minimum)
            level_grid_order = _angular_grid_order(
                max(lmax, level_order, minimum), angular_grid_factor
            )
        else:
            level_order, level_grid_order = 0, 1
        grid = directional_grid(level_grid_order)
        if level == 0:
            far_offset_batches = {}
        else:
            if level_progress is not None:
                level_progress.set_postfix_str(f"L{level}: far schedule", refresh=True)
            far_offset_batches = _build_multilevel_far_offset_batches(
                coords=coords,
                parent_indices=parent_indices,
                near_neighbors=near_neighbors_by_level[level],
                parent_near_neighbors=near_neighbors_by_level[level - 1],
                children_by_parent=children_by_parent_current,
            )
        offset_diagonals: dict[tuple[int, int, int], np.ndarray] = {}
        if hf_start_level <= level <= hf_end_level:
            if level_progress is not None:
                level_progress.set_postfix_str(
                    f"L{level}: translators order={level_order} offsets={len(far_offset_batches)}",
                    refresh=True,
                )
            offset_diagonals = {
                offset: _sampled_rokhlin_translator(
                    _offset_delta_from_half_size(half_size, offset),
                    k=complex(k),
                    truncation_order=int(level_order),
                    directions=grid.directions,
                    weights=grid.weights,
                    dtype=out_dtype,
                )
                for offset in far_offset_batches
            }
        if level_progress is not None:
            level_progress.set_postfix_str(f"L{level}: done", refresh=False)
        levels.append(
            MLFMMLevelOperators(
                level=level,
                coords=coords,
                centers=_coords_to_centers(
                    coords,
                    root_center=np.asarray(partition.root_center, dtype=float),
                    root_half_size=float(partition.root_half_size),
                    level=level,
                ),
                parent_indices=parent_indices,
                children=children,
                translator_order=int(level_order),
                grid_order=level_grid_order,
                grid=grid,
                far_offset_batches=far_offset_batches
                if hf_start_level <= level <= hf_end_level
                else {},
                offset_diagonals=offset_diagonals,
            )
        )

    transfers: list[MLFMMTransferOperators] = []
    for child_level in range(max(1, hf_start_level + 1), hf_end_level + 1):
        parent_level = child_level - 1
        child = levels[child_level]
        parent = levels[parent_level]
        interpolation = directional_transfer(
            child.grid_order,
            parent.grid_order,
        )
        anterpolation = interpolation.transpose()
        grouped: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
        # Child ids are enumerated in coordinate order. A fixed octant shift
        # preserves that order for parent ids and assigns each child once.
        for child_idx, parent_idx in enumerate(child.parent_indices):
            shift = (
                int(child.coords[child_idx, 0] - 2 * parent.coords[int(parent_idx), 0]),
                int(child.coords[child_idx, 1] - 2 * parent.coords[int(parent_idx), 1]),
                int(child.coords[child_idx, 2] - 2 * parent.coords[int(parent_idx), 2]),
            )
            grouped.setdefault(shift, []).append((int(child_idx), int(parent_idx)))
        batches = {
            shift: (
                np.asarray([pair[0] for pair in pairs], dtype=np.int64),
                np.asarray([pair[1] for pair in pairs], dtype=np.int64),
            )
            for shift, pairs in grouped.items()
        }
        phase_up: dict[tuple[int, int, int], np.ndarray] = {}
        phase_down: dict[tuple[int, int, int], np.ndarray] = {}
        for shift, (child_indices, parent_indices) in batches.items():
            up_delta = np.asarray(
                parent.centers[int(parent_indices[0])] - child.centers[int(child_indices[0])],
                dtype=float,
            )
            phase_up[shift] = np.asarray(
                np.exp(1j * complex(k) * (parent.grid.directions @ up_delta)),
                dtype=out_dtype,
            )
            phase_down[shift] = np.asarray(
                np.exp(1j * complex(k) * (parent.grid.directions @ (-up_delta))),
                dtype=out_dtype,
            )
        transfers.append(
            MLFMMTransferOperators(
                child_level=child_level,
                parent_level=parent_level,
                interpolation=interpolation,
                anterpolation=anterpolation,
                batches_by_shift=batches,
                phase_up_by_shift=phase_up,
                phase_down_by_shift=phase_down,
            )
        )

    _, particle_basis = sampled_particle_basis(lmax, levels[leaf_level].grid_order)
    return MLFMMMultilevelOperators(
        partition=partition,
        source_order=lmax,
        levels=tuple(levels),
        particle_basis=particle_basis,
        transfers=tuple(transfers),
        leaf_level=leaf_level,
        hf_start_level=hf_start_level,
        hf_end_level=hf_end_level,
        leaf_groups=_build_leaf_apply_groups(positions=positions, partition=partition),
    )


def _propagate_multilevel_directions(
    leaf_values: np.ndarray, operators: MLFMMMultilevelOperators, *, adjoint: bool = False
) -> np.ndarray:
    """Apply the sampled hierarchy or its exact algebraic reverse."""
    values = [
        leaf_values
        if level.level == operators.leaf_level
        else np.zeros(
            (len(level.coords), 2, len(level.grid.directions), leaf_values.shape[-1]),
            dtype=np.complex128,
        )
        for level in operators.levels
    ]
    # For the reverse operator this is the adjoint of forward disaggregation.
    for transfer in reversed(operators.transfers):
        child = values[transfer.child_level]
        parent = values[transfer.parent_level]
        mapping = transfer.anterpolation.transpose() if adjoint else transfer.interpolation
        for shift, (child_ids, parent_ids) in transfer.batches_by_shift.items():
            phase = (
                transfer.phase_down_by_shift[shift].conj()
                if adjoint
                else transfer.phase_up_by_shift[shift]
            )
            mapped = apply_directional_transfer(child[child_ids], mapping)
            mapped *= phase[None, None, :, None]
            # Within one child shift, each parent receives at most one row.
            parent[parent_ids] += mapped
    incoming = [np.zeros_like(value) for value in values]
    for level_idx in range(operators.hf_start_level, operators.hf_end_level + 1):
        level = operators.levels[level_idx]
        for offset, (source, target) in level.far_offset_batches.items():
            diagonal = level.offset_diagonals[offset]
            if adjoint:
                source, target = target, source
                diagonal = diagonal.conj()
            # A fixed offset gives each target at most one contribution.
            incoming[level_idx][target] += values[level_idx][source] * diagonal[None, None, :, None]
    # For the reverse operator this is the adjoint of forward aggregation.
    for transfer in operators.transfers:
        parent = incoming[transfer.parent_level]
        child = incoming[transfer.child_level]
        mapping = transfer.interpolation.transpose() if adjoint else transfer.anterpolation
        for shift, (child_ids, parent_ids) in transfer.batches_by_shift.items():
            phase = (
                transfer.phase_up_by_shift[shift].conj()
                if adjoint
                else transfer.phase_down_by_shift[shift]
            )
            shifted = parent[parent_ids] * phase[None, None, :, None]
            # Each child row has one parent, while its existing M2L term must
            # be retained, so accumulate into the disjoint child selection.
            child[child_ids] += apply_directional_transfer(shifted, mapping)
    return incoming[operators.leaf_level]


def _multilevel_incoming_directions(
    *,
    k: complex,
    x: np.ndarray,
    operators: MLFMMMultilevelOperators,
    far_out_dtype: np.dtype = COMPLEX128_DTYPE,
) -> np.ndarray:
    """Return weighted physical incoming leaf channels, with an explicit RHS axis."""
    outgoing = _aggregate_leaf_directions(k=k, x=x, operators=operators)
    return np.asarray(_propagate_multilevel_directions(outgoing, operators), dtype=far_out_dtype)


def apply_multilevel_mlfmm(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    x: np.ndarray,
    operators: MLFMMMultilevelOperators,
    radial_lut: RadialLUT | None = None,
    dtype: np.dtype | type[np.complexfloating] | type[np.complex128] = np.complex128,
    near_dtype: np.dtype | type[np.complexfloating] | type[np.complex128] | None = None,
    far_dtype: np.dtype | type[np.complexfloating] | type[np.complex128] | None = None,
    block_cache: dict[tuple[int, int], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact near interactions and the sampled multilevel far hierarchy."""
    near_out_dtype = np.dtype(dtype if near_dtype is None else near_dtype)
    far_out_dtype = np.dtype(dtype if far_dtype is None else far_dtype)
    y_near = _exact_leaf_near_apply(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        partition=operators.partition,
        radial_lut=radial_lut,
        dtype=near_out_dtype,
        block_cache=block_cache,
    )
    incoming = _multilevel_incoming_directions(
        k=k,
        x=x,
        operators=operators,
        far_out_dtype=far_out_dtype,
    )
    y_far = _receive_leaf_directions(
        k=complex(k).conjugate(), incoming=incoming, operators=operators
    )
    return y_near, np.asarray(_flatten_coupling_result(y_far, x), dtype=far_out_dtype)


def _apply_single_level_mlfmm_adjoint(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    x: np.ndarray,
    operators: MLFMMSingleLevelOperators,
    radial_lut: RadialLUT | None,
    near_dtype: np.dtype,
    far_dtype: np.dtype,
    block_cache: dict[tuple[int, int], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    y_near = _exact_leaf_near_adjoint_apply(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        partition=operators.partition,
        radial_lut=radial_lut,
        dtype=near_dtype,
        block_cache=block_cache,
    )
    incoming_adjoint = _aggregate_leaf_directions(
        k=complex(k).conjugate(), x=x, operators=operators
    )
    outgoing_adjoint = _single_level_translate(incoming_adjoint, operators, adjoint=True)
    result = _receive_leaf_directions(k=k, incoming=outgoing_adjoint, operators=operators)
    return y_near, np.asarray(_flatten_coupling_result(result, x), dtype=far_dtype)


def _apply_multilevel_mlfmm_adjoint(
    *,
    lmax: int,
    k: complex,
    positions: np.ndarray,
    x: np.ndarray,
    operators: MLFMMMultilevelOperators,
    radial_lut: RadialLUT | None,
    near_dtype: np.dtype,
    far_dtype: np.dtype,
    block_cache: dict[tuple[int, int], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    y_near = _exact_leaf_near_adjoint_apply(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        partition=operators.partition,
        radial_lut=radial_lut,
        dtype=near_dtype,
        block_cache=block_cache,
    )
    incoming_adjoint = _aggregate_leaf_directions(
        k=complex(k).conjugate(), x=x, operators=operators
    )
    outgoing_adjoint = _propagate_multilevel_directions(incoming_adjoint, operators, adjoint=True)
    result = _receive_leaf_directions(k=k, incoming=outgoing_adjoint, operators=operators)
    return y_near, np.asarray(_flatten_coupling_result(result, x), dtype=far_dtype)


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
    interactions. ``radial_lut_dr`` selects their spacing (zero or None uses
    ``1e-2 / abs(k)``); an explicit ``radial_lut`` supplies its own policy.
    """

    t_prepare_start = perf_counter()
    k = passive_wavenumber(k)
    out_dtype = np.dtype(dtype)
    near_out_dtype = np.dtype(dtype)
    far_out_dtype = np.dtype(np.complex128)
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
    if radial_lut is None and (resolved.stage != "direct" or len(pts) > 1):
        r_max = conservative_set_diameter(pts)
        if resolved.stage != "direct":
            r_max = min(r_max, leaf_near_distance_bound(resolved.partition))
        radial_lut = RadialLUT(
            lmax=int(lmax),
            k=k,
            r_max=r_max,
            dr=1.0e-2 / abs(k) if dr_user == 0.0 else dr_user,
            dtype=out_dtype if resolved.stage == "direct" else np.complex128,
        )
    elif (
        resolved.stage != "direct"
        and radial_lut is not None
        and np.dtype(radial_lut.dtype) != np.dtype(np.complex128)
    ):
        # Preserve double-precision near samples while respecting an explicit
        # table's degree, extent, spacing and interpolation policy.
        radial_lut = RadialLUT(
            lmax=int(radial_lut.lmax),
            k=k,
            r_max=float(radial_lut.r_grid[-1]),
            dr=float(radial_lut.dr),
            interpolation=radial_lut.interpolation,
            dtype=np.complex128,
        )
    if show_progress:
        occupancies = np.asarray(
            [leaf.particle_indices.size for leaf in resolved.partition.leaves],
            dtype=np.int64,
        )
        occ_min = int(np.min(occupancies)) if occupancies.size else 0
        occ_med = int(np.median(occupancies)) if occupancies.size else 0
        occ_max = int(np.max(occupancies)) if occupancies.size else 0
        tqdm.write(
            "[MLFMM] plan "
            f"stage={resolved.stage} depth={resolved.selected_depth} "
            f"leaves={len(resolved.partition.leaves)} "
            f"leaf_occ_min/med/max={occ_min}/{occ_med}/{occ_max} "
            f"elapsed_s={perf_counter() - t_prepare_start:.2f}"
        )
    out: CouplingOperator
    if resolved.stage == "direct":
        t_stage_start = perf_counter()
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
        if show_progress:
            tqdm.write(
                f"[MLFMM] prepare stage=direct elapsed_s={perf_counter() - t_stage_start:.2f}"
            )
            tqdm.write(f"[MLFMM] prepare total elapsed_s={perf_counter() - t_prepare_start:.2f}")
        return out
    assert radial_lut is not None
    if resolved.stage == "single_level":
        t_stage_start = perf_counter()
        single_level = build_single_level_mlfmm_operators(
            lmax=int(lmax),
            k=k,
            positions=pts,
            partition=resolved.partition,
            accuracy_level=int(resolved_options.accuracy_level),
            order_additive=int(resolved_options.order_additive),
            angular_grid_factor=resolved_options.angular_grid_factor,
            minimum_grid_order=minimum_grid_order,
            dtype=far_out_dtype,
        )
        out = MLFMMCouplingOperator(
            lmax=int(lmax),
            k=k,
            positions=pts,
            radial_lut=radial_lut,
            resolved_plan=resolved,
            dtype=out_dtype,
            near_dtype=near_out_dtype,
            far_dtype=far_out_dtype,
            cache_translation_blocks=bool(cache_translation_blocks),
            single_level=single_level,
        )
        if show_progress:
            tqdm.write(
                f"[MLFMM] prepare stage=single_level elapsed_s={perf_counter() - t_stage_start:.2f}"
            )
            tqdm.write(f"[MLFMM] prepare total elapsed_s={perf_counter() - t_prepare_start:.2f}")
        return out
    t_stage_start = perf_counter()
    multilevel = build_multilevel_mlfmm_operators(
        lmax=int(lmax),
        k=k,
        positions=pts,
        partition=resolved.partition,
        accuracy_level=int(resolved_options.accuracy_level),
        order_additive=int(resolved_options.order_additive),
        angular_grid_factor=resolved_options.angular_grid_factor,
        minimum_grid_order=minimum_grid_order,
        dtype=far_out_dtype,
        show_progress=bool(show_progress),
    )
    out = MLFMMCouplingOperator(
        lmax=int(lmax),
        k=k,
        positions=pts,
        radial_lut=radial_lut,
        resolved_plan=resolved,
        dtype=out_dtype,
        near_dtype=near_out_dtype,
        far_dtype=far_out_dtype,
        cache_translation_blocks=bool(cache_translation_blocks),
        multilevel=multilevel,
    )
    if show_progress:
        tqdm.write(
            f"[MLFMM] prepare stage=multilevel elapsed_s={perf_counter() - t_stage_start:.2f}"
        )
        tqdm.write(f"[MLFMM] prepare total elapsed_s={perf_counter() - t_prepare_start:.2f}")
    return out


__all__ = [
    "MLFMMCouplingOperator",
    "MLFMMLevelOperators",
    "MLFMMMultilevelOperators",
    "MLFMMOptions",
    "MLFMMResolvedPlan",
    "MLFMMSingleLevelOperators",
    "MLFMMStage",
    "MLFMMTransferOperators",
    "apply_multilevel_mlfmm",
    "apply_single_level_mlfmm",
    "build_multilevel_mlfmm_operators",
    "build_single_level_mlfmm_operators",
    "estimate_rokhlin_order",
    "prepare_mlfmm_coupling",
    "resolve_mlfmm_plan",
    "select_mlfmm_stage",
    "translation_order_rokhlin_like",
]
