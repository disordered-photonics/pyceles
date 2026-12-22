"""CuPy repeated-apply data and kernels for CPU-built MLFMM plans.

CPU build/planning remains the single source of truth in `mlfmm.py`.
This module owns finite device preparation, leaf/exact-near operations,
workspace policy, and sampled hierarchy traversal. Spectral angular transfer
belongs to ``mlfmm_transfer_cupy``; direct particle boundary kernels belong
to ``mlfmm_leaf_cupy``. Neither depends on the hierarchy runtime.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import cache, partial
from typing import Any, Literal, cast

import numpy as np

from pyceles._cupy_memory import (
    CuPyAllocatorSnapshot,
    cupy_allocator_memory_info,
    cupy_allocator_snapshot,
    cupy_guarded_available_bytes,
)
from pyceles._optional import coerce_array, import_cupy
from pyceles.core.indexing import n_modes

from .mlfmm import (
    _FIRST_FAR_LEVEL,
    MLFMMCouplingOperator,
    MLFMMLeafApplyGroup,
    MLFMMSampledHierarchy,
    _opposite_octant,
    _transfer_phase_octants,
    select_mlfmm_stage,
)
from .mlfmm_directional import (
    _SAMPLED_DIRECTIONAL_CHANNELS,
    DirectionalGridShape,
)
from .mlfmm_leaf_cupy import (
    CuPyLeafBoundaryData,
    _upload_particle_basis,
    emit_particle_directions,
    receive_particle_directions,
)
from .mlfmm_partition import MLFMMPartition
from .mlfmm_transfer import DirectionalTransfer
from .mlfmm_transfer_cupy import (
    CuPyDirectionalTransfer,
    apply_directional_transfer,
    upload_directional_transfer,
)
from .mode_metadata import compact_translation_data
from .radial_cupy import pack_linear_radial_lut, validate_packed_radial_layout
from .translation_angular_cupy import (
    _TRANSLATION_LEGENDRE_COLUMN_SOURCE,
    _TRANSLATION_RADIAL_SUM_SOURCE,
    _translation_legendre_coefficients,
)

COMPLEX128_DTYPE = np.dtype(np.complex128)
_MIB = 1024**2

# Streamed CuPy MLFMM memory-policy constants.
#
# Automatic sampled streaming first applies a hard CuPy pool ceiling below
# physical device memory. Source/outgoing chunks and frontier incoming buffers
# then share one transient budget inside the remaining active headroom. The
# transient fraction is intentionally below 1.0 because the model does not
# include short-lived traversal temporaries such as search/filter/concatenate
# arrays or allocator fragmentation.
_STREAMED_FAR_TRANSIENT_FRACTION_OF_ACTIVE_HEADROOM = 0.86
_STREAMED_FAR_FRONTIER_FRACTION_OF_TRANSIENT = 0.67
_STREAMED_FAR_MIN_SOURCE_CHUNK_BYTES = 16 * _MIB
_STREAMED_FAR_MIN_FRONTIER_BYTES = 64 * _MIB

Offset3 = tuple[int, int, int]
CuPyMLFMMHostCacheRetention = Literal["full", "summary", "none"]


@dataclass(frozen=True)
class CuPyMLFMMHostCachePolicy:
    """Host retention and bounded sampled-hierarchy execution policy.

    ``host_cache_retention`` retains a full upload payload, only its summary,
    or neither. ``leaf_chunk_leaves`` limits one occupancy-grouped kernel
    launch. ``streamed_far_chunk_bytes_budget`` bounds source directional
    chunks and any per-apply outgoing leaf reservation; otherwise source and
    frontier budgets share guarded device headroom.
    Enable ``collect_stream_stats`` only when profiling traversal work.
    """

    host_cache_retention: CuPyMLFMMHostCacheRetention = "summary"
    leaf_chunk_leaves: int | None = None
    streamed_far_chunk_bytes_budget: int | None = None
    collect_stream_stats: bool = False


@dataclass(frozen=True)
class CuPyHostLevelData:
    """Compact host per-level payload for sampled translation upload."""

    level: int
    n_boxes: int
    translator_order: int
    grid: DirectionalGridShape
    far_offset_batches: dict[Offset3, tuple[np.ndarray, np.ndarray]]
    offset_diagonals: dict[Offset3, np.ndarray]


@dataclass(frozen=True)
class CuPyHostTransferData:
    """Compact host transfer payload with canonical interpolation map only."""

    child_level: int
    parent_level: int
    interpolation: DirectionalTransfer
    batches_by_shift: dict[Offset3, tuple[np.ndarray, np.ndarray]]
    phase_by_octant: dict[Offset3, np.ndarray]


@dataclass(frozen=True)
class CuPyHostSampledHierarchy:
    """Occupied hierarchy and one shared direct particle angular basis."""

    source_order: int
    particle_basis: np.ndarray
    directions: np.ndarray
    levels: dict[int, CuPyHostLevelData]
    transfers: tuple[CuPyHostTransferData, ...]
    leaf_level: int
    leaf_groups: tuple[MLFMMLeafApplyGroup, ...]


@dataclass(frozen=True)
class CuPyMLFMMHostCacheData:
    """Compact host-only payload for CuPy MLFMM preparation.

    The far payload contains geometry, one particle angular basis and sampled
    translations. Exact-near work retains its independent radial tables.
    """

    lmax: int
    k: complex
    stage: str
    near_dtype: np.dtype
    n_particles: int
    leaf_particle_offsets: np.ndarray
    leaf_particle_indices: np.ndarray
    near_positions_flat: np.ndarray
    near_dst_leaf_indices: np.ndarray
    near_src_leaf_indices: np.ndarray
    near_lut_re: np.ndarray
    near_lut_im: np.ndarray
    near_inv_dr: float
    near_last_index: int
    hierarchy: CuPyHostSampledHierarchy
    plan_summary: dict[str, int | float | str] | None = None


@dataclass(frozen=True)
class CuPyMLFMMPartitionData:
    """Host-side leaf-to-particle lookup used only during upload grouping."""

    leaf_particle_offsets_host: np.ndarray
    leaf_particle_indices_host: np.ndarray


@dataclass(frozen=True)
class CuPyOffsetBatchData:
    """Device copy of grouped source/target index batches for one relative offset.

    Grouped schedules are validated as strictly increasing during upload, so
    repeated apply can use monotone chunk partitioning and non-atomic kernels.
    """

    src_indices: Any
    dst_indices: Any


@dataclass(frozen=True)
class CuPyLeafApplyGroupData:
    """Geometry-only leaf schedule with uniform occupancy."""

    occupancy: int
    leaf_ids: Any
    particle_indices: Any
    pair_deltas: Any


@dataclass(frozen=True)
class CuPyM2LWeights:
    """Device diagonal and polar grid size when read in antipodal order."""

    values: Any
    antipodal_n_beta: int = 0


@dataclass(frozen=True)
class CuPyMLFMMLevelData:
    """Device sampled translation data for one occupied level."""

    level: int
    n_boxes: int
    translator_order: int
    grid: DirectionalGridShape
    far_offset_batches: dict[Offset3, CuPyOffsetBatchData]
    offset_diagonals: dict[Offset3, CuPyM2LWeights]
    transfer_scratch_directions: int = 0


@dataclass(frozen=True)
class CuPyMLFMMTransferData:
    """Device-ready parent/child transfer data for one adjacent level pair."""

    child_level: int
    parent_level: int
    map_up: CuPyDirectionalTransfer
    map_down: CuPyDirectionalTransfer
    batches_by_shift: dict[Offset3, CuPyOffsetBatchData]
    phase_by_octant: dict[Offset3, Any]

    @property
    def map_bytes(self) -> int:
        return self.map_up.nbytes


@dataclass(frozen=True)
class CuPyMLFMMNearPairData:
    """Device-ready exact-near schedule and translation tables."""

    near_dtype: np.dtype
    positions: Any
    leaf_particle_offsets: Any
    leaf_particle_indices: Any
    dst_leaf_indices: Any
    src_leaf_indices: Any
    lut_re: Any
    lut_im: Any
    inv_dr: float
    last_index: int
    legendre_coeffs: Any
    compact_re_ab: Any
    compact_im_ab: Any
    mode_m: Any
    pair_offset: Any
    pair_pmin: Any
    pair_pcount: Any


@dataclass(frozen=True)
class CuPyMLFMMSampledData:
    """Prepared sampled hierarchy and its direct particle boundary."""

    source_order: int
    boundary: CuPyLeafBoundaryData
    levels: dict[int, CuPyMLFMMLevelData]
    transfers: dict[int, CuPyMLFMMTransferData]
    leaf_level: int
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...]

    @property
    def hf_start_level(self) -> int:
        return next(iter(self.levels))

    @property
    def n_leaves(self) -> int:
        return self.levels[self.leaf_level].n_boxes


@dataclass(frozen=True)
class CuPyMLFMMPreparedData:
    """Top-level CuPy representation of a CPU-built MLFMM plan."""

    near_pairs: CuPyMLFMMNearPairData
    hierarchy: CuPyMLFMMSampledData

    @property
    def lmax(self) -> int:
        return self.hierarchy.source_order

    @property
    def k(self) -> complex:
        return self.hierarchy.boundary.k

    @property
    def stage(self) -> str:
        return select_mlfmm_stage(self.hierarchy.leaf_level)


@dataclass
class CuPyMLFMMFarWorkspace:
    """Particle accumulator; directional hierarchy states are streamed."""

    nrhs: int
    y_states: Any


@dataclass
class CuPyMLFMMNearWorkspace:
    """Reusable exact-near output buffer for one RHS width."""

    nrhs: int
    y_states: Any


@dataclass(frozen=True)
class _ExactLeafLaunchContext:
    """Device-specific launch invariants shared by central and image batches."""

    kernel: Any
    real_scalar_type: type[np.floating[Any]]
    threads: int
    max_grid_y: int
    max_grid_z: int


@dataclass(frozen=True)
class CuPyMLFMMFarWorkspaceKey:
    """Cache key for reusable sampled far workspaces."""

    nrhs: int
    n_particles: int
    nm: int


@dataclass(frozen=True)
class CuPyMLFMMNearWorkspaceKey:
    """Cache key for reusable exact-near workspaces."""

    nrhs: int
    n_particles: int
    nm: int
    n_leaf_pairs: int
    near_dtype: str


def _cupy_complex_dtype(dtype: np.dtype, *, cupy: Any) -> Any:
    dt = np.dtype(dtype)
    if dt == np.dtype(np.complex64):
        return cupy.complex64
    if dt == np.dtype(np.complex128):
        return cupy.complex128
    raise ValueError(f"Unsupported complex dtype {dt!r}.")


def _pack_index_lists(
    index_lists: tuple[np.ndarray, ...] | list[np.ndarray], *, n_particles: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pack particle rows after checking values and cumulative offsets."""
    lengths = np.asarray([values.size for values in index_lists], dtype=np.int64)
    offsets = np.empty(len(lengths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    if int(offsets[-1]) > np.iinfo(np.int32).max:
        raise ValueError("Packed MLFMM particle offsets do not fit int32.")
    flat = np.concatenate(index_lists) if index_lists else np.empty(0, dtype=np.int64)
    return offsets.astype(np.int32), _validated_host_indices(
        flat, n_rows=n_particles, name="leaf particle indices"
    )


def _validated_host_indices(indices: np.ndarray, *, n_rows: int, name: str) -> np.ndarray:
    """Check the original integer values before narrowing to device int32."""
    values = np.asarray(indices)
    if values.ndim != 1:
        raise ValueError(f"{name} must be a 1D index array.")
    if values.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer indices.")
    if not 0 <= n_rows <= np.iinfo(np.int32).max + 1:
        raise ValueError(f"{name} row count does not fit int32 indices.")
    if values.size and (int(values.min()) < 0 or int(values.max()) >= n_rows):
        raise ValueError(f"{name} index out of bounds for {n_rows} rows.")
    return np.ascontiguousarray(values, dtype=np.int32)


def _upload_sorted_index_batch(
    source_indices: np.ndarray,
    destination_indices: np.ndarray,
    *,
    cupy: Any,
    name: str,
    n_source_rows: int,
    n_destination_rows: int,
) -> CuPyOffsetBatchData:
    """Upload one strictly increasing source/destination schedule."""

    src = _validated_host_indices(source_indices, n_rows=n_source_rows, name=f"{name}.src")
    dst = _validated_host_indices(
        destination_indices, n_rows=n_destination_rows, name=f"{name}.dst"
    )
    if src.size != dst.size:
        raise ValueError(f"{name} source/target batch size mismatch: {src.size} vs {dst.size}.")
    src_sorted = bool(src.size < 2 or np.all(src[1:] > src[:-1]))
    dst_sorted = bool(dst.size < 2 or np.all(dst[1:] > dst[:-1]))
    if not src_sorted or not dst_sorted:
        raise ValueError(
            f"{name} source and destination indices must be strictly increasing "
            f"(src_sorted={src_sorted}, dst_sorted={dst_sorted})."
        )
    return CuPyOffsetBatchData(
        src_indices=cupy.asarray(src, dtype=cupy.int32),
        dst_indices=cupy.asarray(dst, dtype=cupy.int32),
    )


def _upload_offset_batches(
    batches: dict[Offset3, tuple[np.ndarray, np.ndarray]],
    *,
    cupy: Any,
    name: str,
    n_source_rows: int,
    n_destination_rows: int,
) -> dict[Offset3, CuPyOffsetBatchData]:
    """Upload grouped source/target batches and enforce strict ordering."""

    uploaded: dict[Offset3, CuPyOffsetBatchData] = {}
    for offset, (src, dst) in batches.items():
        dx, dy, dz = offset
        opposite = (-dx, -dy, -dz)
        reverse = uploaded.get(opposite)
        # Only borrow a genuinely shared, already validated pair. Independent
        # host-cache arrays still take the ordinary validation/upload path.
        if (
            reverse is not None
            and n_source_rows == n_destination_rows
            and src is batches[opposite][1]
            and dst is batches[opposite][0]
        ):
            uploaded[offset] = CuPyOffsetBatchData(reverse.dst_indices, reverse.src_indices)
        else:
            uploaded[offset] = _upload_sorted_index_batch(
                src,
                dst,
                cupy=cupy,
                name=f"{name}[{offset}]",
                n_source_rows=n_source_rows,
                n_destination_rows=n_destination_rows,
            )
    return uploaded


def _partition_from_host_cache(cache: CuPyMLFMMHostCacheData) -> CuPyMLFMMPartitionData:
    """Validate complete particle ownership before preparing native kernels."""
    n_particles = cache.n_particles
    offsets = _validated_host_indices(
        cache.leaf_particle_offsets, n_rows=n_particles + 1, name="leaf particle offsets"
    )
    indices = _validated_host_indices(
        cache.leaf_particle_indices, n_rows=n_particles, name="leaf particle indices"
    )
    if (
        offsets.size < 2
        or offsets[0] != 0
        or offsets[-1] != n_particles
        or indices.size != n_particles
        or np.any(offsets[1:] <= offsets[:-1])
    ):
        raise ValueError("Packed leaf particle offsets must delimit nonempty leaves exactly.")
    seen = np.zeros(n_particles, dtype=bool)
    seen[indices] = True
    if not seen.all():
        raise ValueError("Packed leaf partition must cover every particle exactly once.")
    if np.shape(cache.near_positions_flat) != (3 * n_particles,):
        raise ValueError("Near positions must be a flat array of three coordinates per particle.")
    return CuPyMLFMMPartitionData(
        leaf_particle_offsets_host=offsets,
        leaf_particle_indices_host=indices,
    )


def _copy_batches_host(
    batches: dict[Offset3, tuple[np.ndarray, np.ndarray]],
) -> dict[Offset3, tuple[np.ndarray, np.ndarray]]:
    """Pack host batches without narrowing invalid ids into valid int32 rows."""

    n_rows = int(np.iinfo(np.int32).max) + 1
    out: dict[Offset3, tuple[np.ndarray, np.ndarray]] = {}
    for key, (src, dst) in batches.items():
        out[key] = (
            _validated_host_indices(src, n_rows=n_rows, name=f"batch[{key}].src"),
            _validated_host_indices(dst, n_rows=n_rows, name=f"batch[{key}].dst"),
        )
    return out


def _build_host_sampled_hierarchy(hierarchy: MLFMMSampledHierarchy) -> CuPyHostSampledHierarchy:
    """Build the compact upload view for the sampled hierarchy."""
    return CuPyHostSampledHierarchy(
        source_order=hierarchy.source_order,
        particle_basis=hierarchy.particle_basis,
        directions=hierarchy.leaf_grid.directions,
        levels={
            level.level: CuPyHostLevelData(
                level=level.level,
                n_boxes=len(level.coords),
                translator_order=level.translator_order,
                grid=DirectionalGridShape.from_grid(level.grid),
                far_offset_batches=_copy_batches_host(level.far_offset_batches),
                offset_diagonals={
                    key: np.ascontiguousarray(value, dtype=np.complex128)
                    for key, value in level.offset_diagonals.items()
                },
            )
            for level in hierarchy.levels.values()
        },
        transfers=tuple(
            CuPyHostTransferData(
                child_level=transfer.child_level,
                parent_level=transfer.parent_level,
                interpolation=transfer.interpolation,
                batches_by_shift=_copy_batches_host(transfer.batches_by_shift),
                phase_by_octant=transfer.phase_by_octant,
            )
            for transfer in hierarchy.transfers
        ),
        leaf_level=hierarchy.leaf_level,
        leaf_groups=hierarchy.leaf_groups,
    )


def _resolve_host_cache_policy(
    policy: CuPyMLFMMHostCachePolicy | None,
) -> CuPyMLFMMHostCachePolicy:
    resolved = CuPyMLFMMHostCachePolicy() if policy is None else policy
    if resolved.host_cache_retention not in {"full", "summary", "none"}:
        raise ValueError("host_cache_retention must be 'full', 'summary', or 'none'.")
    for name in ("leaf_chunk_leaves", "streamed_far_chunk_bytes_budget"):
        value = getattr(resolved, name)
        if value is not None and int(value) <= 0:
            raise ValueError(f"CuPy MLFMM {name} must be positive when set.")
    return replace(
        resolved,
        leaf_chunk_leaves=None
        if resolved.leaf_chunk_leaves is None
        else int(resolved.leaf_chunk_leaves),
        streamed_far_chunk_bytes_budget=(
            None
            if resolved.streamed_far_chunk_bytes_budget is None
            else int(resolved.streamed_far_chunk_bytes_budget)
        ),
        collect_stream_stats=bool(resolved.collect_stream_stats),
    )


def _estimate_numpy_payload_bytes(obj: object) -> int:
    """Estimate bytes from NumPy payloads stored inside nested dataclasses/containers."""

    seen: set[int] = set()

    def _walk(value: object) -> int:
        if isinstance(value, np.ndarray):
            ident = id(value)
            if ident in seen:
                return 0
            seen.add(ident)
            return int(value.nbytes)
        if is_dataclass(value):
            ident = id(value)
            if ident in seen:
                return 0
            seen.add(ident)
            return int(sum(_walk(getattr(value, f.name)) for f in fields(value)))
        if isinstance(value, dict):
            ident = id(value)
            if ident in seen:
                return 0
            seen.add(ident)
            total = 0
            for key, item in value.items():
                total += _walk(key)
                total += _walk(item)
            return int(total)
        if isinstance(value, (tuple, list)):
            ident = id(value)
            if ident in seen:
                return 0
            seen.add(ident)
            return int(sum(_walk(item) for item in value))
        return 0

    return int(_walk(obj))


def _runtime_host_cache_summary(
    host_cache: CuPyMLFMMHostCacheData,
    *,
    policy: CuPyMLFMMHostCachePolicy,
) -> dict[str, object]:
    """Summarize retained upload data without pinning the host arrays."""
    return {
        "retention": policy.host_cache_retention,
        "retained": policy.host_cache_retention == "full",
        "leaf_chunk_leaves": policy.leaf_chunk_leaves,
        "streamed_far_chunk_bytes_budget": policy.streamed_far_chunk_bytes_budget,
        "collect_stream_stats": policy.collect_stream_stats,
        "numpy_payload_bytes_estimate": _estimate_numpy_payload_bytes(host_cache),
        "plan_summary": host_cache.plan_summary,
    }


def _build_mlfmm_cupy_host_cache(
    coupling: MLFMMCouplingOperator,
) -> CuPyMLFMMHostCacheData:
    """Build a compact host-only MLFMM payload from CPU reference operators."""

    near_dtype = np.dtype(coupling.near_dtype)
    real_dtype: type[np.floating[Any]] = (
        np.float32 if near_dtype == np.dtype(np.complex64) else np.float64
    )
    # The CPU coupling has already certified the native physical query domain.
    # Derive guarded storage from its double samples, not an unchecked cast of
    # the (possibly unrepresentable) singular prefix.
    native_lut = coupling.radial_lut.with_storage(max_degree=2 * coupling.lmax, dtype=near_dtype)
    near_lut_re, near_lut_im = pack_linear_radial_lut(
        native_lut, max_degree=2 * coupling.lmax, real_dtype=real_dtype
    )
    partition = coupling.resolved_plan.partition
    leaf_offsets, leaf_indices = _pack_index_lists(
        [leaf.particle_indices for leaf in partition.leaves], n_particles=len(coupling.positions)
    )
    dst_leaf_indices, src_leaf_indices = _build_exact_near_leaf_pair_schedule(partition)
    return CuPyMLFMMHostCacheData(
        lmax=int(coupling.lmax),
        k=complex(coupling.k),
        stage=str(coupling.resolved_plan.stage),
        near_dtype=np.dtype(coupling.near_dtype),
        n_particles=int(np.asarray(coupling.positions).shape[0]),
        leaf_particle_offsets=np.ascontiguousarray(leaf_offsets, dtype=np.int32),
        leaf_particle_indices=np.ascontiguousarray(leaf_indices, dtype=np.int32),
        # Preserve absolute geometry until the exact-near kernel forms each
        # displacement. Only that difference may be narrowed to near_dtype.
        near_positions_flat=np.ascontiguousarray(
            np.asarray(coupling.positions, dtype=np.float64).reshape(-1)
        ),
        near_dst_leaf_indices=np.ascontiguousarray(dst_leaf_indices, dtype=np.int32),
        near_src_leaf_indices=np.ascontiguousarray(src_leaf_indices, dtype=np.int32),
        near_lut_re=near_lut_re,
        near_lut_im=near_lut_im,
        near_inv_dr=float(native_lut._inv_dr),
        near_last_index=int(native_lut._last_index),
        hierarchy=_build_host_sampled_hierarchy(coupling.hierarchy),
        plan_summary=coupling.plan_summary(),
    )


def _upload_leaf_groups(
    groups: tuple[MLFMMLeafApplyGroup, ...],
    *,
    partition: CuPyMLFMMPartitionData,
    cupy: Any,
) -> tuple[CuPyLeafApplyGroupData, ...]:
    """Upload occupancy groups that match the packed canonical partition."""
    offsets = partition.leaf_particle_offsets_host
    particles = partition.leaf_particle_indices_host
    n_leaves = offsets.size - 1
    seen = np.zeros(n_leaves, dtype=bool)
    result = []
    for group in groups:
        ids = _validated_host_indices(group.leaf_ids, n_rows=n_leaves, name="leaf group ids")
        if (
            group.occupancy <= 0
            or group.particle_indices.shape != (len(ids), group.occupancy)
            or group.pair_deltas.shape != (len(ids), group.occupancy, 3)
        ):
            raise ValueError("Leaf geometry schedule dimensions are inconsistent.")
        indices = _validated_host_indices(
            group.particle_indices.reshape(-1),
            n_rows=particles.size,
            name="leaf group particle indices",
        ).reshape(len(ids), group.occupancy)
        deltas = np.ascontiguousarray(group.pair_deltas, dtype=np.float64).reshape(-1, 3)
        if len(ids) and np.any(ids[1:] <= ids[:-1]):
            raise ValueError("Leaf group ids must be strictly increasing.")
        if np.any(seen[ids]):
            raise ValueError("Leaf groups must cover every leaf exactly once.")
        if np.any(offsets[ids + 1] - offsets[ids] != group.occupancy):
            raise ValueError("Leaf group occupancy differs from the packed particle partition.")
        rows = offsets[ids, None] + np.arange(group.occupancy, dtype=np.int32)
        if not np.array_equal(indices, particles[rows]):
            raise ValueError("Leaf group particles differ from the packed particle partition.")
        seen[ids] = True
        result.append(
            CuPyLeafApplyGroupData(
                occupancy=group.occupancy,
                leaf_ids=cupy.asarray(ids),
                particle_indices=cupy.asarray(indices),
                pair_deltas=cupy.asarray(deltas),
            )
        )
    if not seen.all():
        raise ValueError("Leaf groups must cover every leaf exactly once.")
    return tuple(result)


def _validate_sampled_vectors(
    expected_keys: Collection[Offset3],
    vectors: dict[Offset3, np.ndarray],
    *,
    n_directions: int,
    name: str,
) -> None:
    """Require one correctly shaped angular vector per prepared schedule."""
    if set(expected_keys) != vectors.keys():
        raise ValueError(f"{name} keys must match the prepared schedule keys.")
    for key, vector in vectors.items():
        if np.shape(vector) != (n_directions,):
            raise ValueError(f"{name}[{key}] must have shape ({n_directions},).")


def _upload_leaf_boundary(
    *,
    grid: DirectionalGridShape,
    source_order: int,
    basis: np.ndarray,
    directions: np.ndarray,
    k: complex,
    cupy: Any,
) -> CuPyLeafBoundaryData:
    """Validate the packed angular boundary before native kernels read it."""
    if np.shape(directions) != (grid.n_directions, 3):
        raise ValueError("MLFMM leaf directions must match the angular grid and Cartesian axes.")
    return CuPyLeafBoundaryData(
        grid=grid,
        basis=_upload_particle_basis(basis, grid=grid, source_order=source_order, cupy=cupy),
        directions=cupy.asarray(directions, dtype=cupy.float64, order="C"),
        k=complex(k),
    )


def _upload_level(level: CuPyHostLevelData, *, cupy: Any) -> CuPyMLFMMLevelData:
    grid = level.grid
    _validate_sampled_vectors(
        level.far_offset_batches.keys(),
        level.offset_diagonals,
        n_directions=grid.n_directions,
        name=f"level[{level.level}].diagonals",
    )
    device_diagonals: dict[Offset3, CuPyM2LWeights] = {}
    for offset, diagonal in level.offset_diagonals.items():
        dx, dy, dz = offset
        opposite = (-dx, -dy, -dz)
        if grid.n_alpha % 2 == 0 and opposite in device_diagonals:
            previous = level.offset_diagonals[opposite].reshape(grid.n_alpha, grid.n_beta)
            antipodal = np.roll(previous[:, ::-1], grid.n_alpha // 2, axis=0).reshape(-1)
            if np.array_equal(diagonal, antipodal):
                device_diagonals[offset] = CuPyM2LWeights(
                    device_diagonals[opposite].values, grid.n_beta
                )
                continue
        device_diagonals[offset] = CuPyM2LWeights(
            cupy.asarray(np.ascontiguousarray(diagonal, dtype=np.complex128))
        )
    return CuPyMLFMMLevelData(
        level=level.level,
        n_boxes=level.n_boxes,
        translator_order=level.translator_order,
        grid=grid,
        far_offset_batches=_upload_offset_batches(
            level.far_offset_batches,
            cupy=cupy,
            name=f"level[{level.level}].far_offset_batches",
            n_source_rows=level.n_boxes,
            n_destination_rows=level.n_boxes,
        ),
        offset_diagonals=device_diagonals,
    )


def _validate_transfer_child_coverage(
    batches: dict[Offset3, tuple[np.ndarray, np.ndarray]], *, n_children: int
) -> None:
    """Every occupied child has exactly one parent, across all shifts."""

    if not 0 <= n_children <= np.iinfo(np.int32).max + 1:
        raise ValueError("MLFMM child row count does not fit int32 indices.")
    seen = np.zeros(n_children, dtype=bool)
    count = 0
    for shift, (children, _parents) in batches.items():
        ids = _validated_host_indices(children, n_rows=n_children, name=f"transfer[{shift}].child")
        if np.any(seen[ids]):
            raise ValueError("MLFMM transfer must cover each child exactly once.")
        seen[ids] = True
        count += ids.size
    if count != n_children or not seen.all():
        raise ValueError("MLFMM transfer must cover each child exactly once.")


def _upload_transfer(
    transfer: CuPyHostTransferData, *, levels: dict[int, CuPyMLFMMLevelData], cupy: Any
) -> CuPyMLFMMTransferData:
    """Upload physical spectral factors and preserve their exact transpose pairing."""
    if not (
        transfer.parent_level in levels
        and transfer.child_level in levels
        and transfer.child_level == transfer.parent_level + 1
    ):
        raise ValueError("MLFMM transfer must connect adjacent valid levels.")
    _validate_transfer_child_coverage(
        transfer.batches_by_shift, n_children=levels[transfer.child_level].n_boxes
    )
    child_grid = levels[transfer.child_level].grid
    parent_grid = levels[transfer.parent_level].grid
    _validate_sampled_vectors(
        _transfer_phase_octants(transfer.batches_by_shift.keys()),
        transfer.phase_by_octant,
        n_directions=parent_grid.n_directions,
        name=f"transfer[{transfer.child_level}].phase_by_octant",
    )
    # Compare both angular axes, not just their product: equal flattened
    # direction counts need not describe the same spectral factorization.
    interpolation = transfer.interpolation
    azimuth_shape = (parent_grid.n_alpha // 2, child_grid.n_alpha // 2)
    polar_shape = (parent_grid.n_beta, child_grid.n_beta)
    if (
        parent_grid.n_alpha % 2
        or child_grid.n_alpha % 2
        or interpolation.azimuth_symmetric.shape != azimuth_shape
        or interpolation.azimuth_antisymmetric.shape != azimuth_shape
        or interpolation.polar_cosine.shape != polar_shape
        or interpolation.polar_sine.shape != polar_shape
    ):
        raise ValueError("MLFMM transfer factors must match both adjacent angular grids.")
    map_up = upload_directional_transfer(transfer.interpolation, cupy=cupy)
    return CuPyMLFMMTransferData(
        child_level=transfer.child_level,
        parent_level=transfer.parent_level,
        map_up=map_up,
        map_down=map_up.transpose(),
        batches_by_shift=_upload_offset_batches(
            transfer.batches_by_shift,
            cupy=cupy,
            name=f"transfer[{transfer.child_level}].batches",
            n_source_rows=levels[transfer.child_level].n_boxes,
            n_destination_rows=levels[transfer.parent_level].n_boxes,
        ),
        phase_by_octant={
            octant: cupy.asarray(phase, dtype=cupy.complex128, order="C")
            for octant, phase in transfer.phase_by_octant.items()
        },
    )


def _upload_sampled_hierarchy(
    hierarchy: CuPyHostSampledHierarchy,
    partition: CuPyMLFMMPartitionData,
    *,
    k: complex,
    cupy: Any,
) -> CuPyMLFMMSampledData:
    if any(level.level != idx for idx, level in hierarchy.levels.items()):
        raise ValueError("MLFMM levels must be indexed by their level ids.")
    expected_levels = tuple(range(_FIRST_FAR_LEVEL, hierarchy.leaf_level + 1))
    if not expected_levels or tuple(hierarchy.levels) != expected_levels:
        raise ValueError("MLFMM sampled hierarchy level bounds are inconsistent.")
    if tuple(transfer.parent_level for transfer in hierarchy.transfers) != expected_levels[:-1]:
        raise ValueError("MLFMM sampled hierarchy requires one transfer per adjacent level pair.")
    n_leaves = int(partition.leaf_particle_offsets_host.size - 1)
    if hierarchy.levels[hierarchy.leaf_level].n_boxes != n_leaves:
        raise ValueError("MLFMM leaf level and partition row counts differ.")
    levels = {idx: _upload_level(level, cupy=cupy) for idx, level in hierarchy.levels.items()}
    transfers = {
        transfer.parent_level: _upload_transfer(transfer, levels=levels, cupy=cupy)
        for transfer in hierarchy.transfers
    }
    scratch_by_level: dict[int, int] = {}
    for transfer in transfers.values():
        scratch = max(transfer.map_up.scratch_size, transfer.map_down.scratch_size)
        for level in (transfer.child_level, transfer.parent_level):
            scratch_by_level[level] = max(scratch_by_level.get(level, 0), scratch)
    for idx, scratch in scratch_by_level.items():
        levels[idx] = replace(levels[idx], transfer_scratch_directions=scratch)
    return CuPyMLFMMSampledData(
        source_order=hierarchy.source_order,
        boundary=_upload_leaf_boundary(
            grid=levels[hierarchy.leaf_level].grid,
            source_order=hierarchy.source_order,
            basis=hierarchy.particle_basis,
            directions=hierarchy.directions,
            k=k,
            cupy=cupy,
        ),
        levels=levels,
        transfers=transfers,
        leaf_level=hierarchy.leaf_level,
        leaf_groups=_upload_leaf_groups(hierarchy.leaf_groups, partition=partition, cupy=cupy),
    )


def _build_exact_near_leaf_pair_schedule(
    partition: MLFMMPartition,
) -> tuple[np.ndarray, np.ndarray]:
    """Build directed exact-near leaf-pair schedule from the resolved partition."""

    dst_leaf_indices: list[int] = []
    src_leaf_indices: list[int] = []
    for a, b in partition.leaf_near_pairs:
        ia = int(a)
        ib = int(b)
        dst_leaf_indices.append(ia)
        src_leaf_indices.append(ib)
        if ia != ib:
            dst_leaf_indices.append(ib)
            src_leaf_indices.append(ia)
    return np.asarray(dst_leaf_indices, dtype=np.int32), np.asarray(
        src_leaf_indices, dtype=np.int32
    )


def _resolve_exact_near_static_tables_from_host_cache(
    cache: CuPyMLFMMHostCacheData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rebuild canonical exact-near static tables at their upload boundary."""

    near_dtype = np.dtype(cache.near_dtype)
    if near_dtype == np.dtype(np.complex64):
        real_dtype: np.dtype[Any] = np.dtype(np.float32)
    elif near_dtype == np.dtype(np.complex128):
        real_dtype = np.dtype(np.float64)
    else:
        raise ValueError(
            "CuPy MLFMM near path supports only complex64/complex128 near dtypes. "
            f"Got {near_dtype!r}."
        )
    # Static exact-near tables are intentionally omitted from host cache and
    # rebuilt on demand during upload.
    lmax = int(cache.lmax)
    (
        compact_re_ab_raw,
        compact_im_ab_raw,
        pair_offset_raw,
        pair_pmin_raw,
        pair_pcount_raw,
        mode_m,
        _,
    ) = compact_translation_data(lmax, lmax, np.dtype(np.complex128))
    legendre_coeffs_raw = _translation_legendre_coefficients(2 * lmax, dtype=real_dtype)
    return (
        np.ascontiguousarray(legendre_coeffs_raw, dtype=real_dtype),
        np.ascontiguousarray(compact_re_ab_raw, dtype=real_dtype),
        np.ascontiguousarray(compact_im_ab_raw, dtype=real_dtype),
        np.ascontiguousarray(mode_m, dtype=np.int32),
        np.ascontiguousarray(pair_offset_raw.reshape(-1), dtype=np.int32),
        np.ascontiguousarray(pair_pmin_raw.reshape(-1), dtype=np.int32),
        np.ascontiguousarray(pair_pcount_raw.reshape(-1), dtype=np.int32),
    )


def _upload_exact_near_pair_data_from_host_cache(
    cache: CuPyMLFMMHostCacheData, *, partition: CuPyMLFMMPartitionData, cupy: Any
) -> CuPyMLFMMNearPairData:
    """Upload exact-near leaf schedule and translation payload from host cache."""
    n_leaves = partition.leaf_particle_offsets_host.size - 1
    dst = _validated_host_indices(cache.near_dst_leaf_indices, n_rows=n_leaves, name="near dst")
    src = _validated_host_indices(cache.near_src_leaf_indices, n_rows=n_leaves, name="near src")
    if dst.size != src.size:
        raise ValueError("Near leaf pair source/target batch size mismatch.")

    near_dtype = np.dtype(cache.near_dtype)
    if near_dtype == np.dtype(np.complex64):
        cupy_real_dtype = cupy.float32
    elif near_dtype == np.dtype(np.complex128):
        cupy_real_dtype = cupy.float64
    else:
        raise ValueError(
            "CuPy MLFMM near path supports only complex64/complex128 near dtypes. "
            f"Got {near_dtype!r}."
        )
    validate_packed_radial_layout(
        cache.near_lut_re,
        cache.near_lut_im,
        max_degree=2 * cache.lmax,
        real_dtype=np.empty((), dtype=near_dtype).real.dtype,
        inv_dr=cache.near_inv_dr,
        last_index=cache.near_last_index,
    )
    (
        legendre_coeffs,
        compact_re_ab,
        compact_im_ab,
        mode_m,
        pair_offset,
        pair_pmin,
        pair_pcount,
    ) = _resolve_exact_near_static_tables_from_host_cache(cache)
    return CuPyMLFMMNearPairData(
        near_dtype=near_dtype,
        positions=cupy.asarray(
            np.ascontiguousarray(cache.near_positions_flat),
            dtype=cupy.float64,
            blocking=True,
        ),
        leaf_particle_offsets=cupy.asarray(
            partition.leaf_particle_offsets_host,
            dtype=cupy.int32,
            blocking=True,
        ),
        leaf_particle_indices=cupy.asarray(
            partition.leaf_particle_indices_host,
            dtype=cupy.int32,
            blocking=True,
        ),
        dst_leaf_indices=cupy.asarray(
            dst,
            dtype=cupy.int32,
            blocking=True,
        ),
        src_leaf_indices=cupy.asarray(
            src,
            dtype=cupy.int32,
            blocking=True,
        ),
        lut_re=cupy.asarray(
            np.ascontiguousarray(cache.near_lut_re),
            dtype=cupy_real_dtype,
            blocking=True,
        ),
        lut_im=cupy.asarray(
            np.ascontiguousarray(cache.near_lut_im),
            dtype=cupy_real_dtype,
            blocking=True,
        ),
        inv_dr=float(cache.near_inv_dr),
        last_index=int(cache.near_last_index),
        legendre_coeffs=cupy.asarray(
            np.ascontiguousarray(legendre_coeffs.reshape(-1)),
            dtype=cupy_real_dtype,
            blocking=True,
        ),
        compact_re_ab=cupy.asarray(
            np.ascontiguousarray(compact_re_ab.reshape(-1)),
            dtype=cupy_real_dtype,
            blocking=True,
        ),
        compact_im_ab=cupy.asarray(
            np.ascontiguousarray(compact_im_ab.reshape(-1)),
            dtype=cupy_real_dtype,
            blocking=True,
        ),
        mode_m=cupy.asarray(
            np.ascontiguousarray(mode_m, dtype=np.int32),
            dtype=cupy.int32,
            blocking=True,
        ),
        pair_offset=cupy.asarray(
            np.ascontiguousarray(pair_offset, dtype=np.int32),
            dtype=cupy.int32,
            blocking=True,
        ),
        pair_pmin=cupy.asarray(
            np.ascontiguousarray(pair_pmin, dtype=np.int32),
            dtype=cupy.int32,
            blocking=True,
        ),
        pair_pcount=cupy.asarray(
            np.ascontiguousarray(pair_pcount, dtype=np.int32),
            dtype=cupy.int32,
            blocking=True,
        ),
    )


def _reshape_unknowns_to_particle_modes(
    x: Any,
    *,
    n_particles: int,
    nm: int,
    dtype: np.dtype,
    cupy: Any,
) -> tuple[Any, bool]:
    """Reshape `(n*nm,)` or `(n*nm, nrhs)` unknowns to `(n, nm, nrhs)`."""

    arr = coerce_array(x, dtype=np.dtype(dtype), prefer_cupy=True)
    cupy_dtype = _cupy_complex_dtype(np.dtype(dtype), cupy=cupy)
    if arr.ndim == 1:
        if int(arr.size) != int(n_particles * nm):
            raise ValueError(
                f"MLFMM CuPy apply expected vector size {n_particles * nm}, got {int(arr.size)}."
            )
        # Leaf and near kernels use packed particle/mode/RHS indexing.
        # Contiguous inputs pass through without a copy.
        return cupy.ascontiguousarray(arr, dtype=cupy_dtype).reshape(n_particles, nm, 1), True
    if arr.ndim == 2:
        if int(arr.shape[0]) != int(n_particles * nm):
            raise ValueError(
                "MLFMM CuPy apply expected 2D unknowns with first dimension "
                f"{n_particles * nm}, got {tuple(int(v) for v in arr.shape)}."
            )
        return cupy.ascontiguousarray(arr, dtype=cupy_dtype).reshape(
            n_particles, nm, int(arr.shape[1])
        ), False
    raise ValueError(f"MLFMM CuPy apply expects 1D or 2D unknowns, got ndim={arr.ndim}.")


def _restore_unknown_shape(y: Any, *, squeezed: bool) -> Any:
    """Restore `(n, nm, nrhs)` output to original linear-system shape."""

    if squeezed:
        return y.reshape(-1)
    n_particles, nm, nrhs = (int(v) for v in y.shape)
    return y.reshape(n_particles * nm, nrhs)


def _combine_near_far_outputs(
    y_near: Any,
    y_far: Any,
    *,
    out_dtype: np.dtype,
    cupy: Any,
) -> Any:
    """Combine cached near/far accumulators into an independently owned result.

    Cached ``y_states`` must not escape as a live Krylov vector: the next
    action clears that buffer. The ufunc widens near values and narrows the
    sum per element, without a full promoted near temporary.
    """

    result = cupy.empty(y_far.shape, dtype=_cupy_complex_dtype(out_dtype, cupy=cupy))
    cupy.add(y_far, y_near, out=result, dtype=cupy.complex128)
    return result


@cache
def _exact_leaf_pairs_raw_kernel(lmax: int, near_dtype_name: str, adjoint: bool = False) -> Any:
    cupy, _ = import_cupy()
    lmax = int(lmax)
    near_dtype = np.dtype(near_dtype_name)
    if near_dtype == np.dtype(np.complex64):
        real_t = "float"
        complex_t = "complex<float>"
    elif near_dtype == np.dtype(np.complex128):
        real_t = "double"
        complex_t = "complex<double>"
    else:
        raise ValueError(
            "CuPy MLFMM near kernel supports only complex64/complex128 near dtypes. "
            f"Got {near_dtype!r}."
        )
    math = {
        "atan2": "atan2f" if real_t == "float" else "atan2",
        "floor": "floorf" if real_t == "float" else "floor",
        "hypot": "hypotf" if real_t == "float" else "hypot",
        "sincos": "sincosf" if real_t == "float" else "sincos",
        "sqrt": "sqrtf" if real_t == "float" else "sqrt",
    }
    n_orders = 2 * lmax + 1
    n_p_pdm = n_orders * (n_orders + 1) // 2
    n_phase = 2 * n_orders - 1
    kernel_name = "mlfmm_exact_leaf_pairs_adjoint" if adjoint else "mlfmm_exact_leaf_pairs"
    input_particle = "dst_particle_shared" if adjoint else "src_particle_shared"
    output_particle = "src_particle_shared" if adjoint else "dst_particle_shared"
    delta_m_expr = "m_out - mode_m[n_in]" if adjoint else "mode_m[n_in] - m_out"
    pair_index_expr = "n_in * nmodes + n_out" if adjoint else "n_out * nmodes + n_in"
    cross_offset = "scalar_modes * nmodes" if adjoint else "scalar_modes"
    imag_sign = "-" if adjoint else ""
    source = f"""
    #include <cupy/complex.cuh>
    {_TRANSLATION_LEGENDRE_COLUMN_SOURCE}
    {_TRANSLATION_RADIAL_SUM_SOURCE}

    __device__ {real_t} hankel_lookup_linear(
        const int p,
        const {real_t} r,
        const {real_t}* table,
        const {real_t} inv_dr,
        const int last_index
    ) {{
        if (r <= ({real_t})0.0) {{
            return table[p];
        }}
        {real_t} t = r * inv_dr;
        int i0 = (int){math["floor"]}(t);
        {real_t} frac = t - ({real_t})i0;
        if (i0 < 0) {{
            i0 = 0;
            frac = ({real_t})0.0;
        }}
        if (i0 >= last_index) {{
            i0 = last_index - 1;
            frac = ({real_t})1.0;
        }}
        const int base0 = i0 * {n_orders} + p;
        const int base1 = (i0 + 1) * {n_orders} + p;
        return (({real_t})1.0 - frac) * table[base0] + frac * table[base1];
    }}

    extern "C" __global__ void {kernel_name}(
        const int n_leaf_pairs,
        const int nmodes,
        const int nrhs,
        const double* positions,
        const int skip_identity,
        const int* dst_leaf_indices,
        const int* src_leaf_indices,
        const int* leaf_particle_offsets,
        const int* leaf_particle_indices,
        const {real_t}* re_h,
        const {real_t}* im_h,
        const {real_t} inv_dr,
        const int last_index,
        const {real_t}* legendre_coeffs,
        const {real_t}* re_ab,
        const {real_t}* im_ab,
        const int* mode_m,
        const int* pair_offset,
        const int* pair_pmin,
        const int* pair_pcount,
        const {complex_t}* x,
        {complex_t}* y
    ) {{
        const int n_out = blockIdx.x * blockDim.x + threadIdx.x;
        // Each lane owns both polarizations of one (l,m) output.
        const int scalar_modes = nmodes / 2;
        const long long pol_stride = (long long)scalar_modes * nrhs;
        const bool active = (n_out < scalar_modes);
        __shared__ {real_t} re_h_shared[{n_orders}];
        __shared__ {real_t} im_h_shared[{n_orders}];
        __shared__ {real_t} p_pdm_shared[{n_p_pdm}];
        __shared__ {real_t} cos_mphi_shared[{n_phase}];
        __shared__ {real_t} sin_mphi_shared[{n_phase}];
        __shared__ {real_t} r_shared;
        __shared__ {real_t} ct_shared;
        __shared__ {real_t} st_shared;
        __shared__ {real_t} phi_shared;
        __shared__ int dst_leaf_shared;
        __shared__ int src_leaf_shared;
        __shared__ int dst_particle_shared;
        __shared__ int src_particle_shared;

        const int m_out = active ? mode_m[n_out] : 0;
        for (int rhs = blockIdx.z; rhs < nrhs; rhs += gridDim.z) {{
            for (int leaf_pair_idx = blockIdx.y; leaf_pair_idx < n_leaf_pairs; leaf_pair_idx += gridDim.y) {{
                if (threadIdx.x == 0) {{
                    dst_leaf_shared = dst_leaf_indices[leaf_pair_idx];
                    src_leaf_shared = src_leaf_indices[leaf_pair_idx];
                }}
                __syncthreads();

                const int dst_start = leaf_particle_offsets[dst_leaf_shared];
                const int dst_end = leaf_particle_offsets[dst_leaf_shared + 1];
                const int src_start = leaf_particle_offsets[src_leaf_shared];
                const int src_end = leaf_particle_offsets[src_leaf_shared + 1];

                for (int dst_ptr = dst_start; dst_ptr < dst_end; ++dst_ptr) {{
                    const int dst_particle = leaf_particle_indices[dst_ptr];
                    for (int src_ptr = src_start; src_ptr < src_end; ++src_ptr) {{
                        const int src_particle = leaf_particle_indices[src_ptr];
                        if (
                            skip_identity != 0
                            && dst_leaf_shared == src_leaf_shared
                            && dst_particle == src_particle
                        ) {{
                            continue;
                        }}

                        if (threadIdx.x == 0) {{
                            dst_particle_shared = dst_particle;
                            src_particle_shared = src_particle;
                            const {real_t} x21 =
                                positions[3 * dst_particle_shared] - positions[3 * src_particle_shared];
                            const {real_t} y21 =
                                positions[3 * dst_particle_shared + 1] - positions[3 * src_particle_shared + 1];
                            const {real_t} z21 =
                                positions[3 * dst_particle_shared + 2] - positions[3 * src_particle_shared + 2];
                            r_shared = {math["sqrt"]}(x21 * x21 + y21 * y21 + z21 * z21);
                            ct_shared = z21 / r_shared;
                            st_shared = {math["hypot"]}(x21, y21) / r_shared;
                            phi_shared = {math["atan2"]}(y21, x21);
                        }}
                        __syncthreads();

                        for (int p = threadIdx.x; p < {n_orders}; p += blockDim.x) {{
                            re_h_shared[p] = hankel_lookup_linear(p, r_shared, re_h, inv_dr, last_index);
                            im_h_shared[p] = hankel_lookup_linear(p, r_shared, im_h, inv_dr, last_index);
                        }}
                        for (int m = threadIdx.x; m < {n_orders}; m += blockDim.x) {{
                            translation_legendre_column<{real_t}>(
                                m, {n_orders} - 1, ct_shared, st_shared,
                                legendre_coeffs, p_pdm_shared);
                        }}
                        for (int idx = threadIdx.x; idx < {n_phase}; idx += blockDim.x) {{
                            const int dm = idx - 2 * {lmax};
                            {math["sincos"]}(
                                ({real_t})dm * phi_shared,
                                &sin_mphi_shared[idx],
                                &cos_mphi_shared[idx]
                            );
                        }}
                        __syncthreads();

                        if (active) {{
                            {complex_t} m_sum(0, 0), n_sum(0, 0);
                            for (int n_in = 0; n_in < scalar_modes; ++n_in) {{
                                const int delta_m = {delta_m_expr};
                                const int phase_idx = delta_m + 2 * {lmax};
                                const int pair_a = {pair_index_expr};
                                const int pair_b = pair_a + {cross_offset};
                                const int dm = abs(delta_m);
                                const auto sum_a = translation_radial_sum(
                                    pair_a, dm, pair_offset, pair_pmin, pair_pcount,
                                    re_ab, p_pdm_shared, re_h_shared, im_h_shared);
                                const auto sum_b = translation_radial_sum(
                                    pair_b, dm, pair_offset, pair_pmin, pair_pcount,
                                    im_ab, p_pdm_shared, re_h_shared, im_h_shared);
                                const {real_t} c = cos_mphi_shared[phase_idx];
                                const {real_t} s = sin_mphi_shared[phase_idx];
                                // Rotate A and iB, then conjugate for the adjoint.
                                const {complex_t} a(
                                    sum_a.real() * c - sum_a.imag() * s,
                                    {imag_sign}(sum_a.real() * s + sum_a.imag() * c));
                                const {complex_t} b(
                                    -sum_b.imag() * c - sum_b.real() * s,
                                    {imag_sign}(-sum_b.imag() * s + sum_b.real() * c));
                                const long long i =
                                    ((long long){input_particle} * nmodes + n_in) * nrhs + rhs;
                                const {complex_t} xm = x[i], xn = x[i + pol_stride];
                                m_sum += a * xm + b * xn;
                                n_sum += b * xm + a * xn;
                            }}
                            const long long j =
                                ((long long){output_particle} * nmodes + n_out) * nrhs + rhs;
                            {real_t}* ym = reinterpret_cast<{real_t}*>(&y[j]);
                            {real_t}* yn = reinterpret_cast<{real_t}*>(&y[j + pol_stride]);
                            atomicAdd(ym, m_sum.real());
                            atomicAdd(ym + 1, m_sum.imag());
                            atomicAdd(yn, n_sum.real());
                            atomicAdd(yn + 1, n_sum.imag());
                        }}
                        __syncthreads();
                    }}
                }}
            }}
        }}
    }}
    """
    return cupy.RawKernel(source, kernel_name)


@cache
def _assign_unique_complex128_raw_kernel() -> Any:
    cupy, _ = import_cupy()
    source = r"""
    #include <cupy/complex.cuh>
    extern "C" __global__ void assign_unique_complex128(
        const long long n_pairs,
        const long long width,
        const int* dst,
        const complex<double>* values,
        complex<double>* out
    ) {
        const long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
        const long long total = n_pairs * width;
        for (long long i = tid; i < total; i += (long long)blockDim.x * (long long)gridDim.x) {
            const long long pair_idx = i / width;
            const long long lane = i - pair_idx * width;
            const long long out_row = dst[pair_idx];
            const long long out_idx = out_row * width + lane;
            out[out_idx] = values[i];
        }
    }
    """
    return cupy.RawKernel(source, "assign_unique_complex128")


@cache
def _weighted_add_unique_complex128_raw_kernel() -> Any:
    cupy, _ = import_cupy()
    source = r"""
    #include <cupy/complex.cuh>
    extern "C" __global__ void weighted_add_unique_complex128(
        const long long n_pairs,
        const long long n_dirs,
        const long long nrhs,
        const int* dst,
        const complex<double>* values,
        const complex<double>* weights,
        complex<double>* out
    ) {
        const long long width = 2LL * n_dirs * nrhs;
        const long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
        const long long total = n_pairs * width;
        for (long long i = tid; i < total; i += (long long)blockDim.x * (long long)gridDim.x) {
            const long long pair_idx = i / width;
            const long long lane = i - pair_idx * width;
            const long long chan_stride = n_dirs * nrhs;
            const long long chan = lane / chan_stride;
            const long long rem = lane - chan * chan_stride;
            const long long dir = rem / nrhs;
            const long long rhs = rem - dir * nrhs;
            const long long out_row = dst[pair_idx];
            const long long out_idx = ((out_row * 2LL + chan) * n_dirs + dir) * nrhs + rhs;
            out[out_idx] += values[i] * weights[dir];
        }
    }
    """
    return cupy.RawKernel(source, "weighted_add_unique_complex128")


@cache
def _weighted_gather_add_unique_complex128_raw_kernel(
    conjugate_weights: bool, antipodal: bool
) -> Any:
    cupy, _ = import_cupy()
    source = r"""
    #include <cupy/complex.cuh>
    extern "C" __global__ void weighted_gather_add_unique_complex128(
        const long long n_pairs,
        const long long n_dirs,
        const long long nrhs,
        const int n_beta,
        const int* src,
        const int* dst,
        const complex<double>* source_values,
        const complex<double>* weights,
        complex<double>* out
    ) {
        const long long width = 2LL * n_dirs * nrhs;
        const long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
        const long long total = n_pairs * width;
        for (long long i = tid; i < total; i += (long long)blockDim.x * (long long)gridDim.x) {
            const long long pair_idx = i / width;
            const long long lane = i - pair_idx * width;
            const long long chan_stride = n_dirs * nrhs;
            const long long chan = lane / chan_stride;
            const long long rem = lane - chan * chan_stride;
            const long long dir = rem / nrhs;
            const long long rhs = rem - dir * nrhs;
            const long long src_row = src[pair_idx];
            const long long dst_row = dst[pair_idx];
            const long long src_idx = ((src_row * 2LL + chan) * n_dirs + dir) * nrhs + rhs;
            const long long out_idx = ((dst_row * 2LL + chan) * n_dirs + dir) * nrhs + rhs;
    #ifdef ANTIPODAL_WEIGHTS
            const int polar = (int)dir % n_beta;
            const long long shift = dir < n_dirs / 2 ? n_dirs / 2 : -n_dirs / 2;
            const long long weight_dir = dir + shift + n_beta - 1 - 2 * polar;
    #else
            const long long weight_dir = dir;
    #endif
            complex<double> weight = weights[weight_dir];
    #ifdef CONJUGATE_WEIGHTS
            weight = complex<double>(weight.real(), -weight.imag());
    #endif
            out[out_idx] += source_values[src_idx] * weight;
        }
    }
    """
    options: tuple[str, ...] = ("-DCONJUGATE_WEIGHTS",) if conjugate_weights else ()
    if antipodal:
        options += ("-DANTIPODAL_WEIGHTS",)
    return cupy.RawKernel(source, "weighted_gather_add_unique_complex128", options=options)


def _assign_at_complex128(
    target: Any,
    indices: Any,
    values: Any,
    *,
    cupy: Any,
) -> None:
    """Assign unique destination rows from a prepared schedule on device."""

    idx = cupy.ascontiguousarray(indices, dtype=cupy.int32).reshape(-1)
    if int(idx.size) == 0:
        return
    tgt = cupy.asarray(target)
    if tgt.dtype != cupy.complex128 or not tgt.flags.c_contiguous:
        raise ValueError("Directional target must be C-contiguous complex128.")
    values_arr = cupy.asarray(values, dtype=cupy.complex128)
    if int(values_arr.shape[0]) != int(idx.size):
        raise ValueError(
            "Scatter assignment value batch count must match index count. "
            f"Got values={int(values_arr.shape[0])}, indices={int(idx.size)}."
        )
    if tgt.shape[1:] != values_arr.shape[1:]:
        raise ValueError("Scatter assignment target/value trailing-shape mismatch.")
    width = int(math.prod(values_arr.shape[1:]))
    if width <= 0:
        raise ValueError("Scatter assignment trailing width must be positive.")
    values_flat = cupy.ascontiguousarray(values_arr.reshape(int(idx.size), width))
    out_flat = tgt.reshape(int(tgt.shape[0]), width)

    kernel = _assign_unique_complex128_raw_kernel()
    threads = 256
    total = int(idx.size) * width
    blocks = max(1, (total + threads - 1) // threads)
    kernel(
        (int(blocks),),
        (threads,),
        (
            np.int64(int(idx.size)),
            np.int64(width),
            idx,
            values_flat,
            out_flat,
        ),
    )


def _weighted_add_at_complex128(
    target: Any,
    indices: Any,
    values: Any,
    weights: Any,
    *,
    cupy: Any,
) -> None:
    """Apply weighted additions for unique rows from a prepared schedule."""

    idx = cupy.ascontiguousarray(indices, dtype=cupy.int32).reshape(-1)
    if int(idx.size) == 0:
        return
    tgt = cupy.asarray(target)
    if tgt.dtype != cupy.complex128 or not tgt.flags.c_contiguous:
        raise ValueError("Directional target must be C-contiguous complex128.")
    vals = cupy.asarray(values, dtype=cupy.complex128)
    w = cupy.ascontiguousarray(weights, dtype=cupy.complex128).reshape(-1)
    if vals.ndim != 4 or int(vals.shape[0]) != int(idx.size):
        raise ValueError(
            "Weighted add-at expects values with shape (n_pairs, 2, ndir, nrhs). "
            f"Got {tuple(int(v) for v in vals.shape)} for n_pairs={int(idx.size)}."
        )
    if int(vals.shape[1]) != _SAMPLED_DIRECTIONAL_CHANNELS:
        raise ValueError(
            "Weighted add-at expects "
            f"{_SAMPLED_DIRECTIONAL_CHANNELS} directional channels, got {int(vals.shape[1])}."
        )
    if int(vals.shape[2]) != int(w.size):
        raise ValueError(
            "Weighted add-at direction count mismatch between values and weights: "
            f"{int(vals.shape[2])} vs {int(w.size)}."
        )
    if tuple(int(v) for v in tgt.shape[1:]) != (
        int(vals.shape[1]),
        int(vals.shape[2]),
        int(vals.shape[3]),
    ):
        raise ValueError(
            "Weighted add-at target/value trailing-shape mismatch: "
            f"target={tuple(int(v) for v in tgt.shape[1:])}, "
            f"values={tuple(int(v) for v in vals.shape[1:])}."
        )
    vals_flat = cupy.ascontiguousarray(vals.reshape(int(idx.size), -1))
    out_flat = tgt.reshape(-1)
    threads = 256
    total = int(vals_flat.size)
    blocks = max(1, (total + threads - 1) // threads)
    kernel = _weighted_add_unique_complex128_raw_kernel()
    kernel(
        (int(blocks),),
        (threads,),
        (
            np.int64(int(idx.size)),
            np.int64(int(w.size)),
            np.int64(int(vals.shape[3])),
            idx,
            vals_flat,
            w,
            out_flat,
        ),
    )


def _weighted_gather_add_complex128(
    target: Any,
    dst_indices: Any,
    source_values: Any,
    src_indices: Any,
    weights: CuPyM2LWeights,
    *,
    cupy: Any,
    conjugate_weights: bool = False,
) -> None:
    """Gather and add directional rows using a prepared index schedule."""

    src = cupy.ascontiguousarray(src_indices, dtype=cupy.int32).reshape(-1)
    dst = cupy.ascontiguousarray(dst_indices, dtype=cupy.int32).reshape(-1)
    if int(src.size) == 0:
        return
    if int(src.size) != int(dst.size):
        raise ValueError(
            "Weighted gather-add source/destination index count mismatch: "
            f"{int(src.size)} vs {int(dst.size)}."
        )
    src_arr = cupy.asarray(source_values, dtype=cupy.complex128)
    tgt = cupy.asarray(target)
    if tgt.dtype != cupy.complex128 or not tgt.flags.c_contiguous:
        raise ValueError("Directional target must be C-contiguous complex128.")
    w = cupy.ascontiguousarray(weights.values, dtype=cupy.complex128).reshape(-1)
    if not src_arr.flags.c_contiguous:
        raise ValueError("Directional source must be C-contiguous.")
    if src_arr.ndim != 4 or tgt.ndim != 4:
        raise ValueError(
            f"Weighted gather-add expects source shape (nbox, {_SAMPLED_DIRECTIONAL_CHANNELS}, ndir, nrhs), got source ndim={src_arr.ndim}, target ndim={tgt.ndim}."
        )
    if (
        int(src_arr.shape[1]) != _SAMPLED_DIRECTIONAL_CHANNELS
        or int(tgt.shape[1]) != _SAMPLED_DIRECTIONAL_CHANNELS
    ):
        raise ValueError(
            f"Weighted gather-add expects {_SAMPLED_DIRECTIONAL_CHANNELS} directional channels."
        )
    if int(src_arr.shape[2]) != int(w.size):
        raise ValueError(
            "Weighted gather-add direction count mismatch between source and weights: "
            f"{int(src_arr.shape[2])} vs {int(w.size)}."
        )
    if tuple(int(v) for v in tgt.shape[1:]) != tuple(int(v) for v in src_arr.shape[1:]):
        raise ValueError(
            "Weighted gather-add source/target trailing-shape mismatch: "
            f"source={tuple(int(v) for v in src_arr.shape[1:])}, "
            f"target={tuple(int(v) for v in tgt.shape[1:])}."
        )

    threads = 256
    total = int(src.size) * _SAMPLED_DIRECTIONAL_CHANNELS * int(w.size) * int(src_arr.shape[3])
    blocks = max(1, (total + threads - 1) // threads)
    n_beta = weights.antipodal_n_beta
    kernel = _weighted_gather_add_unique_complex128_raw_kernel(conjugate_weights, n_beta != 0)
    kernel(
        (int(blocks),),
        (threads,),
        (
            np.int64(int(src.size)),
            np.int64(int(w.size)),
            np.int64(int(src_arr.shape[3])),
            np.int32(n_beta),
            src,
            dst,
            src_arr.reshape(-1),
            w,
            tgt.reshape(-1),
        ),
    )


def _transfer_up_unique_complex128(
    target: Any,
    dst_indices: Any,
    source_values: Any,
    src_indices: Any,
    map_data: CuPyDirectionalTransfer,
    phase: Any,
    *,
    cupy: Any,
) -> None:
    """Apply the spectral upward map, then the origin-shift phase."""
    mapped = apply_directional_transfer(source_values[src_indices], map_data, cupy=cupy)
    _weighted_add_at_complex128(target, dst_indices, mapped, phase, cupy=cupy)


def _transfer_down_assign_complex128(
    target: Any,
    dst_indices: Any,
    source_values: Any,
    src_indices: Any,
    map_data: CuPyDirectionalTransfer,
    phase: Any,
    *,
    cupy: Any,
) -> None:
    """Assign child rows after the downward phase and transpose spectral map."""
    # Advanced indexing owns this chunk; phase it in place without retaining
    # both the gathered and shifted arrays. Native directional states are c128.
    shifted = cupy.asarray(source_values[src_indices], dtype=cupy.complex128)
    shifted *= phase[None, None, :, None]
    mapped = apply_directional_transfer(shifted, map_data, cupy=cupy)
    del shifted
    _assign_at_complex128(target, dst_indices, mapped, cupy=cupy)


def _transfer_down_adjoint_unique_complex128(
    target: Any,
    dst_indices: Any,
    source_values: Any,
    src_indices: Any,
    transfer: CuPyMLFMMTransferData,
    phase: Any,
    *,
    cupy: Any,
) -> None:
    """Reverse one downward transfer using its paired upward map.

    Directional interpolation weights are real and ``map_up == map_down.T``.
    Hence ``map_down.H == map_up`` and the reverse path can reuse the forward
    map without storing an adjoint-only representation.
    """

    phase_adj = cupy.conjugate(cupy.asarray(phase, dtype=cupy.complex128))
    _transfer_up_unique_complex128(
        target,
        dst_indices,
        source_values,
        src_indices,
        transfer.map_up,
        phase_adj,
        cupy=cupy,
    )


def _transfer_up_adjoint_assign_complex128(
    target: Any,
    dst_indices: Any,
    source_values: Any,
    src_indices: Any,
    transfer: CuPyMLFMMTransferData,
    phase: Any,
    *,
    cupy: Any,
) -> None:
    """Assign child adjoints using the Hermitian transpose of the upward map."""

    phase_adj = cupy.conjugate(cupy.asarray(phase, dtype=cupy.complex128))
    _transfer_down_assign_complex128(
        target,
        dst_indices,
        source_values,
        src_indices,
        transfer.map_down,
        phase_adj,
        cupy=cupy,
    )


def _leaf_chunk_count(
    *,
    n_group: int,
    chunk_leaves: int | None,
) -> int:
    """Limit one direct boundary launch in native leaf units."""

    if int(n_group) <= 0:
        return 1
    if chunk_leaves is None:
        return int(n_group)
    return max(1, min(int(n_group), int(chunk_leaves)))


def _leaf_chunk_summary(
    *,
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_chunk_leaves: int | None,
) -> dict[str, object] | None:
    """Summarize direct particle boundary launch sizes by leaf occupancy."""

    if not leaf_groups:
        return None
    resolved_by_occupancy: dict[str, int] = {}
    chunk_values: list[int] = []
    for group in leaf_groups:
        n_group = int(group.leaf_ids.shape[0])
        if n_group <= 0:
            continue
        resolved_chunk = _leaf_chunk_count(
            n_group=n_group,
            chunk_leaves=leaf_chunk_leaves,
        )
        resolved_by_occupancy[str(int(group.occupancy))] = int(resolved_chunk)
        chunk_values.append(int(resolved_chunk))
    if not chunk_values:
        return None
    return {
        "by_occupancy": resolved_by_occupancy,
        "min": int(min(chunk_values)),
        "max": int(max(chunk_values)),
    }


def _matched_sorted_rows(
    *,
    container_ids: Any,
    selected_ids: Any,
    cupy: Any,
) -> tuple[Any, Any] | None:
    """Return increasing row pairs for the intersection of sorted unique ids."""

    selected = cupy.asarray(selected_ids, dtype=cupy.int32).reshape(-1)
    container = cupy.asarray(container_ids, dtype=cupy.int32).reshape(-1)
    if int(selected.size) == 0 or int(container.size) == 0:
        return None
    positions = cupy.searchsorted(container, selected)
    max_index = int(container.size) - 1
    clamped = cupy.minimum(positions, max_index)
    valid = (positions < int(container.size)) & (container[clamped] == selected)
    selected_rows = cupy.nonzero(valid)[0].astype(cupy.int32, copy=False)
    if int(selected_rows.size) == 0:
        return None
    return selected_rows, positions[selected_rows].astype(cupy.int32, copy=False)


def _iter_selected_leaf_group_rows(
    *,
    selected_ids: Any,
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    cupy: Any,
) -> Iterator[tuple[CuPyLeafApplyGroupData, Any, Any]]:
    """Yield selected and geometry rows from the validated leaf partition.

    Traversal selections are sorted, unique global ids. Upload validates the
    groups as a disjoint cover with strictly increasing ids. Consequently a
    complete selection, or a partition with just one group, needs no search.
    """

    count = int(selected_ids.size)
    if not count or not leaf_groups:
        return
    if count == sum(int(group.leaf_ids.size) for group in leaf_groups):
        for group in leaf_groups:
            if group.leaf_ids.size:
                yield group, group.leaf_ids, cupy.arange(group.leaf_ids.size, dtype=cupy.int32)
        return
    if len(leaf_groups) == 1:
        yield (
            leaf_groups[0],
            cupy.arange(count, dtype=cupy.int32),
            cupy.ascontiguousarray(selected_ids),
        )
        return
    for group in leaf_groups:
        matched = _matched_sorted_rows(
            container_ids=group.leaf_ids, selected_ids=selected_ids, cupy=cupy
        )
        if matched is not None:
            selected_rows, group_rows = matched
            yield group, selected_rows, group_rows


def _emit_selected_leaves(
    x_states: Any,
    *,
    selected_leaf_ids: Any,
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_boundary: CuPyLeafBoundaryData,
    leaf_chunk_leaves: int | None,
    nrhs: int,
    cupy: Any,
    conjugate_wavenumber: bool = False,
    out: Any | None = None,
) -> Any:
    """Overwrite selected leaf channels using the prepared partition of leaves.

    Upload validates that occupancy groups cover every leaf exactly once. Each
    direct kernel writes every channel, direction and RHS of its selected rows.
    """
    selected_ids = cupy.asarray(selected_leaf_ids, dtype=cupy.int32).reshape(-1)
    shape = (int(selected_ids.size), 2, leaf_boundary.grid.n_directions, int(nrhs))
    result = cupy.empty(shape, dtype=cupy.complex128) if out is None else out
    if result.dtype != cupy.complex128 or result.shape != shape:
        raise ValueError("Direct leaf output shape or dtype mismatch.")
    k = leaf_boundary.k.conjugate() if conjugate_wavenumber else leaf_boundary.k
    for group, selected_rows, group_rows in _iter_selected_leaf_group_rows(
        selected_ids=selected_ids, leaf_groups=leaf_groups, cupy=cupy
    ):
        count = int(group_rows.size)
        chunk = _leaf_chunk_count(n_group=count, chunk_leaves=leaf_chunk_leaves)
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            emit_particle_directions(
                x_states,
                group_rows=group_rows[start:stop],
                target_rows=selected_rows[start:stop],
                indices=group.particle_indices,
                deltas=group.pair_deltas,
                occupancy=group.occupancy,
                basis=leaf_boundary.basis,
                directions=leaf_boundary.directions,
                out=result,
                k=k,
                cupy=cupy,
            )
    return result


def _receive_selected_leaves(
    incoming: Any,
    *,
    selected_leaf_ids: Any,
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_boundary: CuPyLeafBoundaryData,
    leaf_chunk_leaves: int | None,
    out: Any,
    cupy: Any,
    level_idx: int | None = None,
    stream_stats: dict[str, object] | None = None,
    conjugate_wavenumber: bool = False,
) -> None:
    """Accumulate G(k).H at selected leaves; conjugate k for physical reception."""
    started = time.perf_counter() if stream_stats is not None else 0.0
    selected_ids = cupy.asarray(selected_leaf_ids, dtype=cupy.int32).reshape(-1)
    if int(selected_ids.size) != int(incoming.shape[0]):
        raise ValueError("Selected leaf receive row count mismatch.")
    k = leaf_boundary.k.conjugate() if conjugate_wavenumber else leaf_boundary.k
    for group, incoming_rows, group_rows in _iter_selected_leaf_group_rows(
        selected_ids=selected_ids, leaf_groups=leaf_groups, cupy=cupy
    ):
        count = int(group_rows.size)
        chunk = _leaf_chunk_count(n_group=count, chunk_leaves=leaf_chunk_leaves)
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            if level_idx is not None:
                _record_leaf_receive_chunk_stats(
                    stream_stats, level_idx=level_idx, leaves=stop - start
                )
            receive_particle_directions(
                incoming,
                group_rows=group_rows[start:stop],
                incoming_rows=incoming_rows[start:stop],
                indices=group.particle_indices,
                deltas=group.pair_deltas,
                occupancy=group.occupancy,
                basis=leaf_boundary.basis,
                directions=leaf_boundary.directions,
                out=out,
                k=k,
                cupy=cupy,
            )
    _accumulate_stream_seconds(
        stream_stats,
        level_idx=0 if level_idx is None else level_idx,
        key="leaf_receive_total",
        seconds=time.perf_counter() - started,
    )


def _ensure_far_workspace(
    *,
    n_particles: int,
    nm: int,
    nrhs: int,
    cache: dict[CuPyMLFMMFarWorkspaceKey, CuPyMLFMMFarWorkspace],
    cupy: Any,
) -> CuPyMLFMMFarWorkspace:
    """Retain only the particle accumulator; angular states remain streamed."""
    key = CuPyMLFMMFarWorkspaceKey(nrhs, n_particles, nm)
    if key not in cache:
        cache.clear()
        cache[key] = CuPyMLFMMFarWorkspace(
            nrhs=nrhs,
            y_states=cupy.empty((n_particles, nm, nrhs), dtype=cupy.complex128),
        )
    return cache[key]


def _ensure_exact_near_workspace(
    prepared: CuPyMLFMMPreparedData,
    *,
    n_particles: int,
    nm: int,
    nrhs: int,
    cache: dict[CuPyMLFMMNearWorkspaceKey, CuPyMLFMMNearWorkspace],
    cupy: Any,
) -> CuPyMLFMMNearWorkspace:
    """Return the reusable exact-near workspace for the active runtime shape."""

    near = prepared.near_pairs
    near_dtype = np.dtype(near.near_dtype)
    key = CuPyMLFMMNearWorkspaceKey(
        nrhs=int(nrhs),
        n_particles=int(n_particles),
        nm=int(nm),
        n_leaf_pairs=int(near.dst_leaf_indices.size),
        near_dtype=str(np.dtype(near_dtype).str),
    )
    ws = cache.get(key)
    if ws is not None:
        return ws
    cupy_near_dtype = _cupy_complex_dtype(near_dtype, cupy=cupy)
    cache.clear()
    ws = CuPyMLFMMNearWorkspace(
        nrhs=int(key.nrhs),
        y_states=cupy.empty(
            (int(key.n_particles), int(key.nm), int(key.nrhs)), dtype=cupy_near_dtype
        ),
    )
    cache[key] = ws
    return ws


def _exact_leaf_launch_context(
    prepared: CuPyMLFMMPreparedData,
    *,
    cupy: Any,
    adjoint: bool = False,
) -> _ExactLeafLaunchContext:
    """Resolve one exact-leaf kernel and launch geometry per matvec."""

    near_dtype = np.dtype(prepared.near_pairs.near_dtype)
    if near_dtype == np.dtype(np.complex64):
        real_scalar_type: type[np.floating[Any]] = np.float32
    elif near_dtype == np.dtype(np.complex128):
        real_scalar_type = np.float64
    else:
        raise ValueError(
            "CuPy MLFMM exact leaf path supports only complex64/complex128 near dtypes. "
            f"Got {near_dtype!r}."
        )
    props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
    warp_size = int(props["warpSize"])
    max_threads = int(props["maxThreadsPerBlock"])
    nm = int(n_modes(int(prepared.lmax)))
    return _ExactLeafLaunchContext(
        kernel=_exact_leaf_pairs_raw_kernel(int(prepared.lmax), near_dtype.str, bool(adjoint)),
        real_scalar_type=real_scalar_type,
        threads=max(warp_size, min(max_threads, nm // 2)),
        max_grid_y=int(props["maxGridSize"][1]),
        max_grid_z=int(props["maxGridSize"][2]),
    )


def _launch_exact_leaf_pairs(
    prepared: CuPyMLFMMPreparedData,
    x_arr: Any,
    y_arr: Any,
    *,
    destination_leaf_indices: Any,
    source_leaf_indices: Any,
    skip_identity: bool,
    launch: _ExactLeafLaunchContext,
) -> None:
    """Launch one exact central leaf-pair batch."""

    nm = int(x_arr.shape[1])
    nrhs = int(x_arr.shape[2])
    n_leaf_pairs = int(destination_leaf_indices.size)
    if n_leaf_pairs == 0:
        return

    grid_y = min(n_leaf_pairs, int(launch.max_grid_y))
    blocks_x = max(1, (nm // 2 + int(launch.threads) - 1) // int(launch.threads))
    grid_z = min(max(1, nrhs), int(launch.max_grid_z))
    scalar = launch.real_scalar_type
    near = prepared.near_pairs

    args = (
        np.int32(n_leaf_pairs),
        np.int32(nm),
        np.int32(nrhs),
        near.positions,
        np.int32(1 if skip_identity else 0),
        destination_leaf_indices,
        source_leaf_indices,
        near.leaf_particle_offsets,
        near.leaf_particle_indices,
        near.lut_re,
        near.lut_im,
        scalar(float(near.inv_dr)),
        np.int32(int(near.last_index)),
        near.legendre_coeffs,
        near.compact_re_ab,
        near.compact_im_ab,
        near.mode_m,
        near.pair_offset,
        near.pair_pmin,
        near.pair_pcount,
        x_arr.reshape(-1),
        y_arr.reshape(-1),
    )
    launch.kernel(
        (int(blocks_x), int(grid_y), int(grid_z)),
        (int(launch.threads),),
        args,
    )


def _apply_exact_near_pairs(
    prepared: CuPyMLFMMPreparedData,
    x_states: Any,
    *,
    workspace: CuPyMLFMMNearWorkspace | None,
    cupy: Any,
    adjoint: bool = False,
) -> Any:
    """Apply exact central leaf interactions or their Hermitian adjoint on device."""

    near = prepared.near_pairs
    near_dtype = np.dtype(near.near_dtype)
    if near_dtype == np.dtype(np.complex64):
        cupy_out_dtype = cupy.complex64
    elif near_dtype == np.dtype(np.complex128):
        cupy_out_dtype = cupy.complex128
    else:
        raise ValueError(
            "CuPy MLFMM near path supports only complex64/complex128 near dtypes. "
            f"Got {near_dtype!r}."
        )

    n_particles, nm, nrhs = (int(v) for v in x_states.shape)
    x_arr = cupy.ascontiguousarray(cupy.asarray(x_states, dtype=cupy_out_dtype))
    if workspace is None:
        y_arr = cupy.zeros((n_particles, nm, nrhs), dtype=cupy_out_dtype)
    else:
        y_arr = workspace.y_states
        y_arr.fill(0)
    launch = _exact_leaf_launch_context(prepared, cupy=cupy, adjoint=adjoint)
    _launch_exact_leaf_pairs(
        prepared,
        x_arr,
        y_arr,
        destination_leaf_indices=near.dst_leaf_indices,
        source_leaf_indices=near.src_leaf_indices,
        skip_identity=True,
        launch=launch,
    )
    return y_arr


def _level_chunk_bytes_per_box(*, level: CuPyMLFMMLevelData, nrhs: int) -> int:
    """Return live directional bytes per source box for one streamed chunk."""

    directional = _level_group_bytes_per_box(level=level, nrhs=nrhs)
    transfer = int(level.transfer_scratch_directions) * _SAMPLED_DIRECTIONAL_CHANNELS * int(
        nrhs
    ) * np.dtype(np.complex128).itemsize + (
        np.dtype(np.int32).itemsize if level.transfer_scratch_directions else 0
    )
    # M2L gather temporaries and transfer intermediates peak in separate phases.
    return max(3 * directional, directional + transfer)


def _level_single_allocation_bytes_per_box(*, level: CuPyMLFMMLevelData, nrhs: int) -> int:
    """Largest directional or factorization-intermediate array for one box."""
    directions = max(int(level.grid.n_directions), int(level.transfer_scratch_directions))
    return int(
        directions * _SAMPLED_DIRECTIONAL_CHANNELS * int(nrhs) * np.dtype(np.complex128).itemsize
    )


def _level_group_bytes_per_box(*, level: CuPyMLFMMLevelData, nrhs: int) -> int:
    """Return incoming-buffer bytes per destination box in one frontier group."""

    return (
        _SAMPLED_DIRECTIONAL_CHANNELS
        * int(level.grid.n_directions)
        * int(nrhs)
        * np.dtype(np.complex128).itemsize
    )


def _level_directional_bytes(level: CuPyMLFMMLevelData, nrhs: int) -> int:
    """Storage for one incoming or outgoing array across a complete level."""
    return int(level.n_boxes) * _level_group_bytes_per_box(level=level, nrhs=nrhs)


def _level_chunk_box_cap(
    *,
    level: CuPyMLFMMLevelData,
    nrhs: int,
    bytes_budget: int,
) -> int:
    """Return a conservative chunk-box cap for one directional level."""

    per_box_bytes = _level_chunk_bytes_per_box(level=level, nrhs=nrhs)
    return max(1, int(bytes_budget) // max(1, int(per_box_bytes)))


def _child_stream_bytes_budget(
    *,
    level: CuPyMLFMMLevelData,
    nrhs: int,
    total_budget: int,
    bytes_in_flight: int,
) -> int:
    """Return child chunk budget after reserving live ancestor directional arrays."""

    per_box_bytes = _level_chunk_bytes_per_box(level=level, nrhs=nrhs)
    remaining = int(total_budget) - int(bytes_in_flight)
    return max(int(per_box_bytes), int(remaining))


def _iter_id_chunks(ids: Any, *, chunk_size: int) -> Iterator[Any]:
    """Yield chunk-sized views of one sorted id vector."""

    n_total = int(ids.shape[0])
    if n_total == 0:
        return
    for start in range(0, n_total, int(chunk_size)):
        yield ids[start : min(n_total, start + int(chunk_size))]


def _filter_batch_for_sorted_dst_ids(
    *,
    src_indices: Any,
    dst_indices: Any,
    dst_ids_sorted: Any,
    cupy: Any,
    n_destination_rows: int | None = None,
) -> tuple[Any, Any] | None:
    """Filter one `(src,dst)` batch to a sorted destination-id subset.

    A host range with unit stride denotes known contiguous global ids. Its
    bounds are available without device scalar extraction or binary search.

    Returns `(src_filtered_global, dst_filtered_local)` where destination rows
    are mapped into the local chunk order given by `dst_ids_sorted`. A known
    full domain can borrow the upload-validated pair; callers must not mutate
    either returned array.
    """

    dst_all = cupy.asarray(dst_indices, dtype=cupy.int32).reshape(-1)
    if int(dst_all.size) == 0:
        return None
    src_all = cupy.asarray(src_indices, dtype=cupy.int32).reshape(-1)
    if isinstance(dst_ids_sorted, range):
        if dst_ids_sorted.step != 1:
            raise ValueError("Contiguous destination ranges must have unit stride.")
        if not dst_ids_sorted:
            return None
        start, stop = dst_ids_sorted.start, dst_ids_sorted.stop
        if start == 0 and stop == n_destination_rows:
            return src_all, dst_all
        matched_rows = cupy.nonzero((dst_all >= start) & (dst_all < stop))[0].astype(
            cupy.int32, copy=False
        )
        if int(matched_rows.size) == 0:
            return None
        # Retain original pair order, as in the arbitrary-subset path.
        local_rows = dst_all[matched_rows]
        if start:
            local_rows -= start
        return src_all[matched_rows], local_rows
    # Restricting a unique batch to sorted unique destination ids preserves
    # row order and uniqueness, and maps each destination to its compact row.
    matched = _matched_sorted_rows(container_ids=dst_ids_sorted, selected_ids=dst_all, cupy=cupy)
    if matched is None:
        return None
    matched_rows, local_rows = matched
    return src_all[matched_rows], local_rows


def _partition_local_pairs_by_compact_unique_chunks(
    *,
    unique_ids_sorted: Any,
    query_ids: Any,
    paired_rows: Any,
    chunk_size: int,
    cupy: Any,
) -> dict[int, tuple[Any, Any]]:
    """Bucket pairs into `(query_chunk_row, paired_row)` schedules.

    Query ids are a sorted subset of the upload-validated strictly increasing
    schedule. The local mapping and chunk partition preserve uniqueness and
    keep both row arrays within their respective directional chunks. Resolve
    paired rows while preparing the schedule so traversal need not retain the
    original filtered ids or gather destination rows on every chunk apply.
    """

    if int(query_ids.size) == 0:
        return {}
    unique_local_rows = (
        cupy.arange(query_ids.size, dtype=cupy.int32)
        if query_ids is unique_ids_sorted
        else cupy.searchsorted(unique_ids_sorted, query_ids).astype(cupy.int32, copy=False)
    )
    chunk_size = int(chunk_size)
    if int(unique_ids_sorted.size) <= chunk_size:
        # Every pair belongs to chunk zero. The paired rows are already final
        # and read-only; there is no partition boundary to find on the host.
        return {0: (unique_local_rows, cupy.ascontiguousarray(paired_rows))}
    chunk_indices = unique_local_rows // chunk_size
    # Increasing query ids map to increasing compact rows, so chunk ids are
    # already ordered. Find their run boundaries without a device sort/reduce.
    start_rows = cupy.concatenate(
        (
            cupy.zeros(1, dtype=cupy.int32),
            cupy.nonzero(chunk_indices[1:] != chunk_indices[:-1])[0].astype(cupy.int32, copy=False)
            + 1,
        )
    )
    chunk_ids = chunk_indices[start_rows]
    stop_rows = cupy.concatenate(
        (
            start_rows[1:],
            cupy.asarray([int(unique_local_rows.size)], dtype=cupy.int32),
        )
    )
    partitions: dict[int, tuple[Any, Any]] = {}
    partition_triplets = np.asarray(
        cupy.asnumpy(
            cupy.stack(
                (
                    chunk_ids.astype(cupy.int32, copy=False),
                    start_rows.astype(cupy.int32, copy=False),
                    stop_rows,
                ),
                axis=1,
            )
        ),
        dtype=np.int32,
    )
    unique_local_rows %= chunk_size
    for chunk_idx, start, stop in partition_triplets.tolist():
        row_slice = slice(start, stop)
        partitions[chunk_idx] = (
            unique_local_rows[row_slice].copy(),
            paired_rows[row_slice].copy(),
        )
    return partitions


def _build_compact_streamed_schedules(
    *,
    batches: Iterable[tuple[Any, Any, Any]],
    destination_id_groups: Iterable[Any],
    chunk_size: int,
    cupy: Any,
    n_destination_rows: int | None = None,
) -> tuple[Any, list[list[tuple[Any, dict[int, tuple[Any, Any]]]]]]:
    """Resolve filtered `(tag, source, destination)` batches into local pairs.

    Only the compact source union and final per-chunk row pairs escape this
    preparation scope. Reuse a filtered row array if it is already final; do
    not retain otherwise redundant filtered arrays through directional builds.
    """

    batch_refs = tuple(batches)
    filtered_by_group: list[list[tuple[Any, Any, Any]]] = []
    source_batches: list[Any] = []
    for destination_ids in destination_id_groups:
        filtered_offsets: list[tuple[Any, Any, Any]] = []
        for tag, source_ids, destination_rows in batch_refs:
            filtered = _filter_batch_for_sorted_dst_ids(
                src_indices=source_ids,
                dst_indices=destination_rows,
                dst_ids_sorted=destination_ids,
                cupy=cupy,
                n_destination_rows=n_destination_rows,
            )
            if filtered is not None:
                source_ids_all, destination_local = filtered
                filtered_offsets.append((tag, source_ids_all, destination_local))
                source_batches.append(source_ids_all)
        filtered_by_group.append(filtered_offsets)
    if not source_batches:
        return cupy.empty(0, dtype=cupy.int32), [[] for _ in filtered_by_group]
    # One filtered offset batch is already a strictly increasing union. Only
    # distinct batches can overlap and therefore require sorting and deduping.
    source_ids_unique = (
        source_batches[0]
        if len(source_batches) == 1
        else cupy.unique(cupy.concatenate(source_batches, axis=0)).astype(cupy.int32, copy=False)
    )
    del source_batches
    matches_by_group: list[list[tuple[Any, dict[int, tuple[Any, Any]]]]] = []
    for filtered_offsets in filtered_by_group:
        offset_matches: list[tuple[Any, dict[int, tuple[Any, Any]]]] = []
        for tag, source_ids_all, destination_local in filtered_offsets:
            offset_matches.append(
                (
                    tag,
                    _partition_local_pairs_by_compact_unique_chunks(
                        unique_ids_sorted=source_ids_unique,
                        query_ids=source_ids_all,
                        paired_rows=destination_local,
                        chunk_size=int(chunk_size),
                        cupy=cupy,
                    ),
                )
            )
        matches_by_group.append(offset_matches)
        filtered_offsets.clear()
    return source_ids_unique, matches_by_group


def _sorted_unique_id_overlap_count(
    *,
    lhs_ids_sorted: Any,
    rhs_ids_sorted: Any,
    cupy: Any,
) -> int:
    """Count overlap between two sorted unique id vectors."""

    lhs_ids = cupy.asarray(lhs_ids_sorted, dtype=cupy.int32).reshape(-1)
    rhs_ids = cupy.asarray(rhs_ids_sorted, dtype=cupy.int32).reshape(-1)
    if int(lhs_ids.size) == 0 or int(rhs_ids.size) == 0:
        return 0
    positions = cupy.searchsorted(rhs_ids, lhs_ids)
    max_index = int(rhs_ids.size) - 1
    clamped = cupy.minimum(positions, max_index)
    valid = (positions < int(rhs_ids.size)) & (rhs_ids[clamped] == lhs_ids)
    return int(cupy.count_nonzero(valid))


def _accumulate_stream_seconds(
    stream_stats: dict[str, object] | None,
    *,
    level_idx: int,
    key: str,
    seconds: float,
) -> None:
    """Accumulate optional streamed timing counters by sampled level."""

    if stream_stats is None:
        return
    timings_by_level = cast(
        dict[str, dict[str, float]],
        stream_stats.setdefault("timings_seconds_by_level", {}),
    )
    level_timings = timings_by_level.setdefault(str(level_idx), {})
    level_timings[str(key)] = float(level_timings.get(str(key), 0.0) + float(seconds))


def _record_stream_size(
    stream_stats: dict[str, object] | None,
    *,
    level_idx: int,
    key: str,
    size: int,
) -> None:
    """Record host-known work sizes without new device reductions or readbacks."""

    if stream_stats is None:
        return
    by_level = cast(
        dict[str, dict[str, dict[str, int]]], stream_stats.setdefault("work_sizes_by_level", {})
    )
    level = by_level.setdefault(str(level_idx), {})
    value = int(size)
    stats = level.get(key)
    if stats is None:
        level[key] = {"count": 1, "sum": value, "min": value, "max": value, "ones": int(value == 1)}
        return
    stats["count"] += 1
    stats["sum"] += value
    stats["min"] = min(stats["min"], value)
    stats["max"] = max(stats["max"], value)
    stats["ones"] += int(value == 1)


def _record_leaf_receive_chunk_stats(
    stream_stats: dict[str, object] | None,
    *,
    level_idx: int,
    leaves: int,
) -> None:
    """Record optional leaf receive chunk counters for streamed diagnostics."""

    if stream_stats is None:
        return
    level_key = str(level_idx)
    counts = cast(dict[str, int], stream_stats.setdefault("leaf_receive_chunk_count", {}))
    counts[level_key] = int(counts.get(level_key, 0) + 1)
    leaf_sums = cast(dict[str, int], stream_stats.setdefault("leaf_receive_leaf_sum", {}))
    leaf_sums[level_key] = int(leaf_sums.get(level_key, 0) + int(leaves))
    peak_leaves = cast(dict[str, int], stream_stats.setdefault("leaf_receive_peak_leaves", {}))
    peak_leaves[level_key] = max(int(peak_leaves.get(level_key, 0)), int(leaves))


def _record_same_level_source_union_stats(
    stream_stats: dict[str, object] | None,
    *,
    level_idx: int,
    source_ids_unique: Any,
    cupy: Any,
) -> None:
    """Record optional overlap diagnostics for adjacent same-level source unions."""

    if stream_stats is None:
        return
    source_ids = cupy.asarray(source_ids_unique, dtype=cupy.int32).reshape(-1)
    union_stats_by_level = cast(
        dict[str, dict[str, float | int]],
        stream_stats.setdefault("same_level_source_union_stats", {}),
    )
    level_stats = union_stats_by_level.setdefault(str(level_idx), {})
    n_source_ids = int(source_ids.size)
    level_stats["count"] = int(level_stats.get("count", 0)) + 1
    level_stats["box_sum"] = int(level_stats.get("box_sum", 0)) + int(n_source_ids)
    level_stats["box_peak"] = max(int(level_stats.get("box_peak", 0)), int(n_source_ids))
    history_by_level = cast(
        dict[str, list[Any]],
        stream_stats.setdefault("_internal_same_level_source_union_history", {}),
    )
    history = history_by_level.setdefault(str(level_idx), [])
    for lag_idx, prev_ids in enumerate(reversed(history[-3:]), start=1):
        if n_source_ids <= 0:
            overlap_ratio = 0.0
        else:
            overlap_count = _sorted_unique_id_overlap_count(
                lhs_ids_sorted=source_ids,
                rhs_ids_sorted=prev_ids,
                cupy=cupy,
            )
            overlap_ratio = float(overlap_count) / float(n_source_ids)
        ratio_key = f"overlap_prev{lag_idx}_ratio_sum"
        count_key = f"overlap_prev{lag_idx}_count"
        level_stats[ratio_key] = float(level_stats.get(ratio_key, 0.0)) + float(overlap_ratio)
        level_stats[count_key] = int(level_stats.get(count_key, 0)) + 1
    history.append(source_ids)
    if len(history) > 3:
        del history[:-3]


def _level_group_box_cap(
    *,
    level: CuPyMLFMMLevelData,
    nrhs: int,
    bytes_budget: int,
) -> int:
    """Cap one resident destination-chunk group from incoming-buffer live bytes."""

    bytes_per_box = _level_group_bytes_per_box(level=level, nrhs=nrhs)
    if bytes_per_box <= 0:
        return 1
    return max(1, int(bytes_budget) // int(bytes_per_box))


def _forward_frontier_box_cap(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    level_idx: int,
    leaf_level: int,
    nrhs: int,
    bytes_budget: int,
) -> int:
    """Leave room for descendant frontiers while ancestor buffers stay live.

    ``bytes_budget`` is the remaining incoming-frontier budget, excluding
    live ancestors. The greedy policy could fill it at an intermediate level,
    leaving only a few rows per descendant frontier. Each such frontier then
    rebuilt overlapping outgoing subsets. Reserve half the remaining room,
    capped by the bytes needed for all descendant levels. At the leaf there is
    no reservation. The existing one-box minimum remains the last-resort floor.
    """

    remaining = max(0, int(bytes_budget))
    descendant_bytes = sum(
        _level_directional_bytes(levels[child], nrhs)
        for child in range(level_idx + 1, leaf_level + 1)
    )
    reserve = min(remaining // 2, descendant_bytes)
    return _level_group_box_cap(
        level=levels[level_idx], nrhs=nrhs, bytes_budget=remaining - reserve
    )


def _iter_zero_directional_frontiers_for_level(
    *,
    level: CuPyMLFMMLevelData,
    chunk_box_cap: int,
    frontier_box_cap: int,
    nrhs: int,
    cupy: Any,
    selected_ids: Any | None = None,
) -> Iterator[tuple[list[tuple[Any, Any]], tuple[range, ...]]]:
    """Allocate one frontier after resolving its chunk ranges without payloads.

    The host ranges index the supplied selection or the full level when none is
    given. Clearing the consumed list releases the previous frontier before
    allocation of the next one.
    """

    level_box_ids = (
        cupy.arange(level.n_boxes, dtype=cupy.int32) if selected_ids is None else selected_ids
    )
    n_boxes = int(level_box_ids.size)
    chunk_box_cap = int(chunk_box_cap)
    if chunk_box_cap <= 0:
        raise ValueError("Directional chunk capacity must be positive.")
    ndirs = int(level.grid.n_directions)
    next_box = 0
    while next_box < n_boxes:
        frontier_start = next_box
        ranges: list[tuple[int, int]] = []
        while next_box < n_boxes:
            chunk_stop = min(n_boxes, next_box + chunk_box_cap)
            if ranges and chunk_stop - frontier_start > int(frontier_box_cap):
                break
            ranges.append((next_box, chunk_stop))
            next_box = chunk_stop
        frontier = [
            (
                level_box_ids[start:stop],
                cupy.zeros(
                    (stop - start, _SAMPLED_DIRECTIONAL_CHANNELS, ndirs, int(nrhs)),
                    dtype=cupy.complex128,
                ),
            )
            for start, stop in ranges
        ]
        yield frontier, tuple(range(start, stop) for start, stop in ranges)
        frontier.clear()


def _iter_level_far_interactions(
    level: CuPyMLFMMLevelData,
) -> Iterator[tuple[CuPyOffsetBatchData, CuPyM2LWeights]]:
    """Yield ordinary same-level M2L batches."""

    for offset, batch in level.far_offset_batches.items():
        yield batch, level.offset_diagonals[offset]


def _apply_same_level_far_streamed_chunk_group(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    transfer_by_parent: dict[int, CuPyMLFMMTransferData],
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_boundary: CuPyLeafBoundaryData,
    leaf_chunk_leaves: int | None,
    cached_outgoing: dict[int, Any] | None = None,
    streamed_far_chunk_bytes_budget: int,
    level_idx: int,
    leaf_level: int,
    chunks: list[tuple[Any, Any]],
    x_states: Any,
    nrhs: int,
    cupy: Any,
    stream_stats: dict[str, object] | None,
    destination_ranges: tuple[range, ...] | None = None,
) -> None:
    """Accumulate same-level far contributions for one destination-chunk group."""

    if not chunks:
        return
    level = levels[int(level_idx)]
    if not level.far_offset_batches:
        return
    destination_groups: Iterable[Any] = (
        (box_ids for box_ids, _incoming in chunks)
        if destination_ranges is None
        else destination_ranges
    )
    source_box_cap = _level_chunk_box_cap(
        level=level,
        nrhs=int(nrhs),
        bytes_budget=int(streamed_far_chunk_bytes_budget),
    )
    if stream_stats is not None:
        caps = cast(dict[str, int], stream_stats.setdefault("level_chunk_box_cap", {}))
        caps[str(level_idx)] = int(source_box_cap)
    _record_stream_size(
        stream_stats, level_idx=level_idx, key="same_level_source_cap", size=source_box_cap
    )
    full_source_outgoing: Any | None = None
    # The weighted M2L kernel reads resident global rows directly. Upward
    # transfers still need their own bounded gather and transform workspace.
    resident = cached_outgoing is not None and level_idx in cached_outgoing
    if resident or int(source_box_cap) >= int(level.n_boxes):
        full_source_started = time.perf_counter() if stream_stats is not None else 0.0
        full_source_outgoing = _build_outgoing_subset_streamed(
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            cached_outgoing=cached_outgoing,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            outgoing_bytes_in_flight=0,
            level_idx=int(level_idx),
            leaf_level=int(leaf_level),
            box_ids_sorted=range(int(level.n_boxes)),
            x_states=x_states,
            nrhs=int(nrhs),
            build_reason="same_level_far",
            cupy=cupy,
            stream_stats=stream_stats,
        )
        _accumulate_stream_seconds(
            stream_stats,
            level_idx=int(level_idx),
            key="same_level_full_source_outgoing_build",
            seconds=time.perf_counter() - full_source_started,
        )
        if stream_stats is not None:
            fast_counts = cast(
                dict[str, int], stream_stats.setdefault("full_level_outgoing_reuse_count", {})
            )
            fast_counts[str(level_idx)] = int(fast_counts.get(str(level_idx), 0) + len(chunks))
    if full_source_outgoing is not None:
        _record_stream_size(
            stream_stats, level_idx=level_idx, key="same_level_source_boxes", size=level.n_boxes
        )
        # A complete level is stored in global id order. Consume each filtered
        # offset immediately; neither a second id search nor retained schedules
        # are needed alongside the full directional array.
        subset_filter_seconds = 0.0
        for (_box_ids, incoming), destination_ids in zip(chunks, destination_groups, strict=True):
            current_incoming = cupy.asarray(incoming, dtype=cupy.complex128)
            for batch, diagonal in _iter_level_far_interactions(level):
                filter_started = time.perf_counter() if stream_stats is not None else 0.0
                filtered = _filter_batch_for_sorted_dst_ids(
                    src_indices=batch.src_indices,
                    dst_indices=batch.dst_indices,
                    dst_ids_sorted=destination_ids,
                    cupy=cupy,
                    n_destination_rows=level.n_boxes,
                )
                if stream_stats is not None:
                    subset_filter_seconds += time.perf_counter() - filter_started
                if filtered is None:
                    continue
                source_ids_all, dst_local_all = filtered
                _weighted_gather_add_complex128(
                    current_incoming,
                    dst_local_all,
                    full_source_outgoing,
                    source_ids_all,
                    diagonal,
                    cupy=cupy,
                )
                del filtered, source_ids_all, dst_local_all
        _accumulate_stream_seconds(
            stream_stats,
            level_idx=int(level_idx),
            key="same_level_subset_filter",
            seconds=subset_filter_seconds,
        )
        return
    subset_filter_started = time.perf_counter() if stream_stats is not None else 0.0
    source_ids_unique, source_matches_by_chunk = _build_compact_streamed_schedules(
        batches=(
            (diagonal, batch.src_indices, batch.dst_indices)
            for batch, diagonal in _iter_level_far_interactions(level)
        ),
        destination_id_groups=destination_groups,
        chunk_size=int(source_box_cap),
        cupy=cupy,
        n_destination_rows=level.n_boxes,
    )
    _record_stream_size(
        stream_stats,
        level_idx=level_idx,
        key="same_level_source_boxes",
        size=source_ids_unique.size,
    )
    if int(source_ids_unique.size) == 0:
        _accumulate_stream_seconds(
            stream_stats,
            level_idx=int(level_idx),
            key="same_level_subset_filter",
            seconds=time.perf_counter() - subset_filter_started,
        )
        return
    _record_same_level_source_union_stats(
        stream_stats,
        level_idx=int(level_idx),
        source_ids_unique=source_ids_unique,
        cupy=cupy,
    )
    _accumulate_stream_seconds(
        stream_stats,
        level_idx=int(level_idx),
        key="same_level_subset_filter",
        seconds=time.perf_counter() - subset_filter_started,
    )
    for source_chunk_idx, source_chunk_ids in enumerate(
        _iter_id_chunks(source_ids_unique, chunk_size=int(source_box_cap))
    ):
        source_outgoing = _build_outgoing_subset_streamed(
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            cached_outgoing=cached_outgoing,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            outgoing_bytes_in_flight=0,
            level_idx=int(level_idx),
            leaf_level=int(leaf_level),
            box_ids_sorted=source_chunk_ids,
            x_states=x_states,
            nrhs=int(nrhs),
            build_reason="same_level_far",
            cupy=cupy,
            stream_stats=stream_stats,
        )
        for (_box_ids, incoming), offset_matches in zip(
            chunks, source_matches_by_chunk, strict=True
        ):
            current_incoming = cupy.asarray(incoming, dtype=cupy.complex128)
            for diagonal, source_matches in offset_matches:
                matched = source_matches.get(int(source_chunk_idx))
                if matched is None:
                    continue
                source_local, dst_local = matched
                _weighted_gather_add_complex128(
                    current_incoming,
                    dst_local,
                    source_outgoing,
                    source_local,
                    diagonal,
                    cupy=cupy,
                )
        source_outgoing = None


def _iter_child_chunk_specs_streamed(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    transfer_down: CuPyMLFMMTransferData,
    box_ids_sorted: Any,
    streamed_far_chunk_bytes_budget: int,
    chunk_box_cap_limit: int | None,
    nrhs: int,
    cupy: Any,
    stream_stats: dict[str, object] | None,
    selected_batches: dict[Offset3, CuPyOffsetBatchData] | None = None,
) -> Iterator[tuple[int, Any, list[tuple[Offset3, Any, Any]]]]:
    """Yield child incoming chunk specs before allocating their payloads."""

    child_level = int(transfer_down.child_level)
    child_chunk_box_cap = _level_chunk_box_cap(
        level=levels[child_level],
        nrhs=int(nrhs),
        bytes_budget=int(streamed_far_chunk_bytes_budget),
    )
    if chunk_box_cap_limit is not None:
        child_chunk_box_cap = min(int(child_chunk_box_cap), max(1, int(chunk_box_cap_limit)))
    _record_stream_size(
        stream_stats,
        level_idx=child_level,
        key="incoming_child_chunk_cap",
        size=child_chunk_box_cap,
    )
    batches = transfer_down.batches_by_shift if selected_batches is None else selected_batches
    child_ids_unique, child_matches_by_group = _build_compact_streamed_schedules(
        batches=((shift, batch.src_indices, batch.dst_indices) for shift, batch in batches.items()),
        destination_id_groups=(box_ids_sorted,),
        chunk_size=int(child_chunk_box_cap),
        cupy=cupy,
        n_destination_rows=levels[child_level - 1].n_boxes,
    )
    if int(child_ids_unique.size) == 0:
        return
    if stream_stats is not None:
        caps = cast(dict[str, int], stream_stats.setdefault("level_chunk_box_cap", {}))
        caps[str(child_level)] = int(child_chunk_box_cap)
    child_matches_by_shift = child_matches_by_group[0]
    for child_chunk_idx, child_chunk_ids in enumerate(
        _iter_id_chunks(child_ids_unique, chunk_size=int(child_chunk_box_cap))
    ):
        chunk_matches: list[tuple[Offset3, Any, Any]] = []
        for shift, child_matches in child_matches_by_shift:
            matched = child_matches.get(int(child_chunk_idx))
            if matched is None:
                continue
            child_local, parent_rows = matched
            chunk_matches.append((shift, child_local, parent_rows))
        if chunk_matches:
            yield child_level, child_chunk_ids, chunk_matches


def _build_child_incoming_chunk_streamed(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    transfer_down: CuPyMLFMMTransferData,
    child_level: int,
    child_chunk_ids: Any,
    current_incoming: Any,
    chunk_matches: list[tuple[Offset3, Any, Any]],
    nrhs: int,
    cupy: Any,
) -> Any:
    """Assign every child row once from its unique parent after frontier flushing."""

    # The upload-validated disjoint child cover is preserved by filtering and
    # partitioning the compact union. No row needs a zero initial value.
    child_incoming = cupy.empty(
        (
            int(child_chunk_ids.shape[0]),
            _SAMPLED_DIRECTIONAL_CHANNELS,
            int(levels[int(child_level)].grid.n_directions),
            int(nrhs),
        ),
        dtype=cupy.complex128,
    )
    for shift, child_local, parent_rows in chunk_matches:
        _transfer_down_assign_complex128(
            child_incoming,
            child_local,
            current_incoming,
            parent_rows,
            transfer_down.map_down,
            transfer_down.phase_by_octant[_opposite_octant(shift)],
            cupy=cupy,
        )
    return child_incoming


def _build_outgoing_subset_streamed(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    transfer_by_parent: dict[int, CuPyMLFMMTransferData],
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_boundary: CuPyLeafBoundaryData,
    leaf_chunk_leaves: int | None,
    cached_outgoing: dict[int, Any] | None = None,
    streamed_far_chunk_bytes_budget: int,
    outgoing_bytes_in_flight: int,
    level_idx: int,
    leaf_level: int,
    box_ids_sorted: Any,
    x_states: Any,
    nrhs: int,
    build_reason: str,
    cupy: Any,
    stream_stats: dict[str, object] | None,
) -> Any:
    """Build outgoing directional channels for one selected box subset."""

    build_started = time.perf_counter() if stream_stats is not None else 0.0
    if isinstance(box_ids_sorted, range):
        if box_ids_sorted.step != 1:
            raise ValueError("Contiguous box ranges must have unit stride.")
        filter_ids = box_ids_sorted
        n_boxes_sel = len(box_ids_sorted)
    else:
        filter_ids = cupy.asarray(box_ids_sorted, dtype=cupy.int32).reshape(-1)
        n_boxes_sel = int(filter_ids.size)
    if cached_outgoing is not None and level_idx in cached_outgoing:
        values = cached_outgoing[level_idx]
        # Cached rows are in global box order. Only irregular requests
        # materialize a gather, charged to the ordinary source chunk.
        contiguous = isinstance(filter_ids, range)
        rows = values[filter_ids.start : filter_ids.stop] if contiguous else values[filter_ids]
        if stream_stats is not None:
            prefix = "leaf_cache" if level_idx == leaf_level else "level_cache"
            _record_stream_size(
                stream_stats, level_idx=level_idx, key=f"{prefix}_hit_boxes", size=n_boxes_sel
            )
            _record_stream_size(
                stream_stats,
                level_idx=level_idx,
                key=f"{prefix}_hit_boxes_{build_reason}",
                size=n_boxes_sel,
            )
            if not contiguous:
                _record_stream_size(
                    stream_stats,
                    level_idx=level_idx,
                    key=f"{prefix}_gather_boxes",
                    size=n_boxes_sel,
                )
                _record_stream_pool_peak(cupy, stream_stats)
        return rows
    level = levels[int(level_idx)]
    _record_stream_size(
        stream_stats, level_idx=level_idx, key="outgoing_build_boxes", size=n_boxes_sel
    )
    if stream_stats is not None:
        _record_stream_size(
            stream_stats,
            level_idx=level_idx,
            key=f"outgoing_build_boxes_{build_reason}",
            size=n_boxes_sel,
        )
        build_counts = cast(dict[str, int], stream_stats.setdefault("outgoing_build_count", {}))
        build_counts[str(level_idx)] = int(build_counts.get(str(level_idx), 0) + 1)
        build_reason_counts = cast(
            dict[str, dict[str, int]],
            stream_stats.setdefault("outgoing_build_count_by_reason", {}),
        )
        level_reason_counts = build_reason_counts.setdefault(str(level_idx), {})
        level_reason_counts[str(build_reason)] = int(
            level_reason_counts.get(str(build_reason), 0) + 1
        )
        peak_boxes = cast(dict[str, int], stream_stats.setdefault("outgoing_build_peak_boxes", {}))
        peak_boxes[str(level_idx)] = max(
            int(peak_boxes.get(str(level_idx), 0)),
            int(n_boxes_sel),
        )
    outgoing = cupy.empty(
        (
            n_boxes_sel,
            _SAMPLED_DIRECTIONAL_CHANNELS,
            int(level.grid.n_directions),
            int(nrhs),
        ),
        dtype=cupy.complex128,
    )
    _record_stream_pool_peak(cupy, stream_stats)
    current_outgoing_bytes = _device_array_nbytes(outgoing)
    child_outgoing_bytes_in_flight = int(outgoing_bytes_in_flight) + int(current_outgoing_bytes)
    if stream_stats is not None:
        peak_bytes = cast(
            dict[str, int],
            stream_stats.setdefault("outgoing_build_stack_peak_bytes", {}),
        )
        peak_bytes[str(level_idx)] = max(
            int(peak_bytes.get(str(level_idx), 0)),
            int(child_outgoing_bytes_in_flight),
        )
    if n_boxes_sel == 0:
        _accumulate_stream_seconds(
            stream_stats,
            level_idx=int(level_idx),
            key="outgoing_build_total_inclusive",
            seconds=time.perf_counter() - build_started,
        )
        return outgoing
    if int(level_idx) == int(leaf_level):
        leaf_started = time.perf_counter() if stream_stats is not None else 0.0
        box_ids = (
            cupy.arange(filter_ids.start, filter_ids.stop, dtype=cupy.int32)
            if isinstance(filter_ids, range)
            else filter_ids
        )
        _emit_selected_leaves(
            x_states,
            selected_leaf_ids=box_ids,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            nrhs=int(nrhs),
            cupy=cupy,
            out=outgoing,
        )
        _accumulate_stream_seconds(
            stream_stats,
            level_idx=int(level_idx),
            key="leaf_outgoing_build",
            seconds=time.perf_counter() - leaf_started,
        )
        _accumulate_stream_seconds(
            stream_stats,
            level_idx=int(level_idx),
            key="outgoing_build_total_inclusive",
            seconds=time.perf_counter() - build_started,
        )
        return outgoing

    outgoing.fill(0)
    transfer = transfer_by_parent.get(int(level_idx))
    if transfer is None:
        raise RuntimeError(
            "Internal CuPy MLFMM error: missing transfer while streaming outgoing level "
            f"{int(level_idx)}."
        )
    child_level = int(transfer.child_level)
    child_bytes_budget = _child_stream_bytes_budget(
        level=levels[child_level],
        nrhs=int(nrhs),
        total_budget=int(streamed_far_chunk_bytes_budget),
        bytes_in_flight=int(child_outgoing_bytes_in_flight),
    )
    child_box_cap = _level_chunk_box_cap(
        level=levels[child_level],
        nrhs=int(nrhs),
        bytes_budget=int(child_bytes_budget),
    )
    if stream_stats is not None:
        caps = cast(dict[str, int], stream_stats.setdefault("level_chunk_box_cap", {}))
        caps[str(child_level)] = int(child_box_cap)
    _record_stream_size(
        stream_stats, level_idx=child_level, key="outgoing_child_chunk_cap", size=child_box_cap
    )
    full_child_outgoing: Any | None = None
    if int(child_box_cap) >= int(levels[child_level].n_boxes):
        full_child_outgoing = _build_outgoing_subset_streamed(
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            cached_outgoing=cached_outgoing,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            outgoing_bytes_in_flight=int(child_outgoing_bytes_in_flight),
            level_idx=child_level,
            leaf_level=int(leaf_level),
            box_ids_sorted=range(int(levels[child_level].n_boxes)),
            x_states=x_states,
            nrhs=int(nrhs),
            build_reason="parent_transfer",
            cupy=cupy,
            stream_stats=stream_stats,
        )
        if stream_stats is not None:
            fast_counts = cast(
                dict[str, int], stream_stats.setdefault("full_level_outgoing_reuse_count", {})
            )
            fast_counts[str(child_level)] = int(fast_counts.get(str(child_level), 0) + 1)
    if full_child_outgoing is not None:
        # Full-level rows already use global child ids. Filter and apply each
        # shift without retaining a second schedule beside its angular data.
        for shift, batch in transfer.batches_by_shift.items():
            filtered = _filter_batch_for_sorted_dst_ids(
                src_indices=batch.src_indices,
                dst_indices=batch.dst_indices,
                dst_ids_sorted=filter_ids,
                cupy=cupy,
                n_destination_rows=level.n_boxes,
            )
            if filtered is None:
                continue
            child_ids_all, parent_local_all = filtered
            _transfer_up_unique_complex128(
                outgoing,
                parent_local_all,
                full_child_outgoing,
                child_ids_all,
                transfer.map_up,
                transfer.phase_by_octant[shift],
                cupy=cupy,
            )
            del filtered, child_ids_all, parent_local_all
        _accumulate_stream_seconds(
            stream_stats,
            level_idx=int(level_idx),
            key="outgoing_build_total_inclusive",
            seconds=time.perf_counter() - build_started,
        )
        return outgoing
    child_ids_unique, child_matches_by_group = _build_compact_streamed_schedules(
        batches=(
            (shift, batch.src_indices, batch.dst_indices)
            for shift, batch in transfer.batches_by_shift.items()
        ),
        destination_id_groups=(filter_ids,),
        chunk_size=int(child_box_cap),
        cupy=cupy,
        n_destination_rows=level.n_boxes,
    )
    child_matches_by_shift = child_matches_by_group[0]
    # Keep chunks aligned to this call's compact unique-id order. Global
    # ranges can expand frontier-local subsets and rebuild unrelated subtrees.
    for child_chunk_idx, child_chunk_ids in enumerate(
        _iter_id_chunks(child_ids_unique, chunk_size=int(child_box_cap))
    ):
        child_outgoing = _build_outgoing_subset_streamed(
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            cached_outgoing=cached_outgoing,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            outgoing_bytes_in_flight=int(child_outgoing_bytes_in_flight),
            level_idx=child_level,
            leaf_level=int(leaf_level),
            box_ids_sorted=child_chunk_ids,
            x_states=x_states,
            nrhs=int(nrhs),
            build_reason="parent_transfer",
            cupy=cupy,
            stream_stats=stream_stats,
        )
        for shift, child_matches in child_matches_by_shift:
            matched = child_matches.get(int(child_chunk_idx))
            if matched is None:
                continue
            child_local, parent_rows = matched
            _transfer_up_unique_complex128(
                outgoing,
                parent_rows,
                child_outgoing,
                child_local,
                transfer.map_up,
                transfer.phase_by_octant[shift],
                cupy=cupy,
            )
        child_outgoing = None
    _accumulate_stream_seconds(
        stream_stats,
        level_idx=int(level_idx),
        key="outgoing_build_total_inclusive",
        seconds=time.perf_counter() - build_started,
    )
    return outgoing


def _build_incoming_adjoint_subset_streamed(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    transfer_by_parent: dict[int, CuPyMLFMMTransferData],
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_boundary: CuPyLeafBoundaryData,
    leaf_chunk_leaves: int | None,
    streamed_far_chunk_bytes_budget: int,
    incoming_bytes_in_flight: int,
    level_idx: int,
    leaf_level: int,
    box_ids_sorted: Any,
    x_states: Any,
    nrhs: int,
    cupy: Any,
    stream_stats: dict[str, object] | None,
) -> Any:
    """Build the downward-hierarchy adjoint for one selected box subset.

    At the leaf this forms the adjoint of physical reception for only the
    selected leaves.  Coarser levels recursively apply the adjoint downward
    transfers without materializing the complete incoming hierarchy.
    """

    box_ids = cupy.asarray(box_ids_sorted, dtype=cupy.int32).reshape(-1)
    level = levels[int(level_idx)]
    n_boxes_sel = int(box_ids.size)
    _record_stream_size(
        stream_stats, level_idx=level_idx, key="adjoint_incoming_build_boxes", size=n_boxes_sel
    )
    if n_boxes_sel == 0:
        return cupy.zeros(
            (
                0,
                _SAMPLED_DIRECTIONAL_CHANNELS,
                int(level.grid.n_directions),
                int(nrhs),
            ),
            dtype=cupy.complex128,
        )

    if int(level_idx) == int(leaf_level):
        incoming_adjoint = _emit_selected_leaves(
            x_states,
            selected_leaf_ids=box_ids,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            nrhs=int(nrhs),
            cupy=cupy,
            conjugate_wavenumber=True,
        )
        _record_stream_pool_peak(cupy, stream_stats)
        if stream_stats is not None:
            peak_bytes = int(incoming_bytes_in_flight) + _device_array_nbytes(incoming_adjoint)
            peaks = cast(
                dict[str, int],
                stream_stats.setdefault("adjoint_incoming_build_stack_peak_bytes", {}),
            )
            peaks[str(level_idx)] = max(int(peaks.get(str(level_idx), 0)), int(peak_bytes))
        return incoming_adjoint

    incoming_adjoint = cupy.zeros(
        (
            n_boxes_sel,
            _SAMPLED_DIRECTIONAL_CHANNELS,
            int(level.grid.n_directions),
            int(nrhs),
        ),
        dtype=cupy.complex128,
    )
    _record_stream_pool_peak(cupy, stream_stats)
    current_bytes = _device_array_nbytes(incoming_adjoint)
    child_bytes_in_flight = int(incoming_bytes_in_flight) + int(current_bytes)
    if stream_stats is not None:
        peaks = cast(
            dict[str, int],
            stream_stats.setdefault("adjoint_incoming_build_stack_peak_bytes", {}),
        )
        peaks[str(level_idx)] = max(
            int(peaks.get(str(level_idx), 0)),
            int(child_bytes_in_flight),
        )

    transfer = transfer_by_parent.get(int(level_idx))
    if transfer is None:
        raise RuntimeError(
            "Internal CuPy MLFMM error: missing transfer while streaming reverse "
            f"incoming level {int(level_idx)}."
        )
    child_level = int(transfer.child_level)
    child_bytes_budget = _child_stream_bytes_budget(
        level=levels[child_level],
        nrhs=int(nrhs),
        total_budget=int(streamed_far_chunk_bytes_budget),
        bytes_in_flight=int(child_bytes_in_flight),
    )
    child_box_cap = _level_chunk_box_cap(
        level=levels[child_level],
        nrhs=int(nrhs),
        bytes_budget=int(child_bytes_budget),
    )
    if stream_stats is not None:
        caps = cast(dict[str, int], stream_stats.setdefault("adjoint_level_chunk_box_cap", {}))
        caps[str(child_level)] = int(child_box_cap)

    for next_child_level, child_chunk_ids, chunk_matches in _iter_child_chunk_specs_streamed(
        levels=levels,
        transfer_down=transfer,
        box_ids_sorted=box_ids,
        streamed_far_chunk_bytes_budget=int(child_bytes_budget),
        chunk_box_cap_limit=int(child_box_cap),
        nrhs=int(nrhs),
        cupy=cupy,
        stream_stats=None,
    ):
        if int(next_child_level) != int(child_level):
            raise RuntimeError(
                "Internal CuPy MLFMM error: inconsistent reverse incoming child level "
                f"{int(next_child_level)} vs {int(child_level)}."
            )
        child_adjoint = _build_incoming_adjoint_subset_streamed(
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            incoming_bytes_in_flight=int(child_bytes_in_flight),
            level_idx=int(child_level),
            leaf_level=int(leaf_level),
            box_ids_sorted=child_chunk_ids,
            x_states=x_states,
            nrhs=int(nrhs),
            cupy=cupy,
            stream_stats=stream_stats,
        )
        for shift, child_local, parent_rows in chunk_matches:
            _transfer_down_adjoint_unique_complex128(
                incoming_adjoint,
                parent_rows,
                child_adjoint,
                child_local,
                transfer,
                transfer.phase_by_octant[_opposite_octant(shift)],
                cupy=cupy,
            )
        child_adjoint = None
    return incoming_adjoint


def _scatter_outgoing_adjoint_subset_streamed(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    transfer_by_parent: dict[int, CuPyMLFMMTransferData],
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_boundary: CuPyLeafBoundaryData,
    leaf_chunk_leaves: int | None,
    streamed_far_chunk_bytes_budget: int,
    outgoing_bytes_in_flight: int,
    level_idx: int,
    leaf_level: int,
    box_ids_sorted: Any,
    outgoing_adjoint: Any,
    nrhs: int,
    y_out: Any,
    cupy: Any,
    stream_stats: dict[str, object] | None,
    box_id_range: range | None = None,
) -> None:
    """Propagate selected outgoing adjoints to leaves and particle states."""

    box_ids = cupy.asarray(box_ids_sorted, dtype=cupy.int32).reshape(-1)
    values = cupy.asarray(outgoing_adjoint, dtype=cupy.complex128)
    if int(box_ids.size) != int(values.shape[0]):
        raise ValueError(
            "Streamed outgoing-adjoint row count mismatch: "
            f"{int(box_ids.size)} vs {int(values.shape[0])}."
        )
    if int(box_ids.size) == 0:
        return
    current_bytes_in_flight = int(outgoing_bytes_in_flight) + _device_array_nbytes(values)
    if int(level_idx) == int(leaf_level):
        _receive_selected_leaves(
            values,
            selected_leaf_ids=box_ids,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            out=y_out,
            cupy=cupy,
            level_idx=int(level_idx),
            stream_stats=stream_stats,
        )
        return

    transfer = transfer_by_parent.get(int(level_idx))
    if transfer is None:
        raise RuntimeError(
            "Internal CuPy MLFMM error: missing transfer while scattering reverse "
            f"outgoing level {int(level_idx)}."
        )
    child_level = int(transfer.child_level)
    child_bytes_budget = _child_stream_bytes_budget(
        level=levels[child_level],
        nrhs=int(nrhs),
        total_budget=int(streamed_far_chunk_bytes_budget),
        bytes_in_flight=int(current_bytes_in_flight),
    )
    child_box_cap = _level_chunk_box_cap(
        level=levels[child_level],
        nrhs=int(nrhs),
        bytes_budget=int(child_bytes_budget),
    )
    if stream_stats is not None:
        caps = cast(dict[str, int], stream_stats.setdefault("adjoint_level_chunk_box_cap", {}))
        caps[str(child_level)] = int(child_box_cap)

    child_ndirs = int(levels[child_level].grid.n_directions)
    for next_child_level, child_chunk_ids, chunk_matches in _iter_child_chunk_specs_streamed(
        levels=levels,
        transfer_down=transfer,
        box_ids_sorted=box_ids if box_id_range is None else box_id_range,
        streamed_far_chunk_bytes_budget=int(child_bytes_budget),
        chunk_box_cap_limit=int(child_box_cap),
        nrhs=int(nrhs),
        cupy=cupy,
        stream_stats=None,
    ):
        if int(next_child_level) != int(child_level):
            raise RuntimeError(
                "Internal CuPy MLFMM error: inconsistent reverse outgoing child level "
                f"{int(next_child_level)} vs {int(child_level)}."
            )
        # Each selected child has one selected parent and one shift.
        child_adjoint = cupy.empty(
            (
                int(child_chunk_ids.shape[0]),
                _SAMPLED_DIRECTIONAL_CHANNELS,
                child_ndirs,
                int(nrhs),
            ),
            dtype=cupy.complex128,
        )
        for shift, child_local, parent_rows in chunk_matches:
            _transfer_up_adjoint_assign_complex128(
                child_adjoint,
                child_local,
                values,
                parent_rows,
                transfer,
                transfer.phase_by_octant[shift],
                cupy=cupy,
            )
        _scatter_outgoing_adjoint_subset_streamed(
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            outgoing_bytes_in_flight=int(current_bytes_in_flight),
            level_idx=int(child_level),
            leaf_level=int(leaf_level),
            box_ids_sorted=child_chunk_ids,
            outgoing_adjoint=child_adjoint,
            nrhs=int(nrhs),
            y_out=y_out,
            cupy=cupy,
            stream_stats=stream_stats,
        )
        child_adjoint = None


def _apply_same_level_far_adjoint_streamed_chunk_group(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    transfer_by_parent: dict[int, CuPyMLFMMTransferData],
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_boundary: CuPyLeafBoundaryData,
    leaf_chunk_leaves: int | None,
    streamed_far_chunk_bytes_budget: int,
    level_idx: int,
    leaf_level: int,
    source_chunks: list[tuple[Any, Any]],
    x_states: Any,
    nrhs: int,
    cupy: Any,
    stream_stats: dict[str, object] | None,
    source_ranges: tuple[range, ...] | None = None,
) -> None:
    """Accumulate ``F^H`` into one bounded source-box reverse frontier."""

    if not source_chunks:
        return
    level = levels[int(level_idx)]
    if not level.far_offset_batches:
        return
    destination_box_cap = _level_chunk_box_cap(
        level=level,
        nrhs=int(nrhs),
        bytes_budget=int(streamed_far_chunk_bytes_budget),
    )
    # Swapping forward (src,dst) makes selected forward sources the local
    # reverse destinations. The compact schedule owns the final row pairs.
    destination_ids_unique, destination_matches_by_source = _build_compact_streamed_schedules(
        batches=(
            (diagonal, batch.dst_indices, batch.src_indices)
            for batch, diagonal in _iter_level_far_interactions(level)
        ),
        destination_id_groups=(
            (source_ids for source_ids, _values in source_chunks)
            if source_ranges is None
            else source_ranges
        ),
        chunk_size=int(destination_box_cap),
        cupy=cupy,
        n_destination_rows=level.n_boxes,
    )

    for destination_chunk_idx, destination_chunk_ids in enumerate(
        _iter_id_chunks(destination_ids_unique, chunk_size=int(destination_box_cap))
    ):
        incoming_adjoint = _build_incoming_adjoint_subset_streamed(
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=leaf_groups,
            leaf_boundary=leaf_boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            incoming_bytes_in_flight=0,
            level_idx=int(level_idx),
            leaf_level=int(leaf_level),
            box_ids_sorted=destination_chunk_ids,
            x_states=x_states,
            nrhs=int(nrhs),
            cupy=cupy,
            stream_stats=stream_stats,
        )
        for (_source_ids, outgoing_adjoint), offset_matches in zip(
            source_chunks, destination_matches_by_source, strict=True
        ):
            target = cupy.asarray(outgoing_adjoint, dtype=cupy.complex128)
            for diagonal, destination_matches in offset_matches:
                matched = destination_matches.get(int(destination_chunk_idx))
                if matched is None:
                    continue
                destination_local, source_local = matched
                _weighted_gather_add_complex128(
                    target,
                    source_local,
                    incoming_adjoint,
                    destination_local,
                    diagonal,
                    cupy=cupy,
                    conjugate_weights=True,
                )
        incoming_adjoint = None


def _apply_sampled_far_adjoint(
    hierarchy: CuPyMLFMMSampledData,
    x_states: Any,
    *,
    leaf_chunk_leaves: int | None,
    streamed_far_chunk_bytes_budget: int,
    streamed_far_frontier_bytes_budget: int,
    workspace: CuPyMLFMMFarWorkspace | None,
    cupy: Any,
    stream_stats: dict[str, object] | None,
) -> Any:
    """Apply the sampled far adjoint with a bounded reverse source frontier."""

    n_particles, nm, nrhs = (int(v) for v in x_states.shape)
    y_far = (
        workspace.y_states
        if workspace is not None
        else cupy.zeros((n_particles, int(nm), int(nrhs)), dtype=cupy.complex128)
    )
    y_far.fill(0)
    levels = hierarchy.levels
    transfer_by_parent = hierarchy.transfers

    leaf_level = int(hierarchy.leaf_level)
    for level_idx in range(int(hierarchy.leaf_level), int(hierarchy.hf_start_level) - 1, -1):
        level = levels[level_idx]
        if not level.far_offset_batches:
            continue
        source_chunk_cap = _level_chunk_box_cap(
            level=level,
            nrhs=int(nrhs),
            bytes_budget=int(streamed_far_chunk_bytes_budget),
        )
        source_frontier_cap = _level_group_box_cap(
            level=level,
            nrhs=int(nrhs),
            bytes_budget=int(streamed_far_frontier_bytes_budget),
        )
        source_chunk_cap = min(int(source_chunk_cap), int(source_frontier_cap))
        if stream_stats is not None:
            chunk_caps = cast(
                dict[str, int], stream_stats.setdefault("adjoint_level_chunk_box_cap", {})
            )
            frontier_caps = cast(
                dict[str, int], stream_stats.setdefault("adjoint_level_frontier_box_cap", {})
            )
            chunk_caps[str(level_idx)] = int(source_chunk_cap)
            frontier_caps[str(level_idx)] = int(source_frontier_cap)

        for source_frontier, source_ranges in _iter_zero_directional_frontiers_for_level(
            level=level,
            chunk_box_cap=int(source_chunk_cap),
            frontier_box_cap=int(source_frontier_cap),
            nrhs=int(nrhs),
            cupy=cupy,
        ):
            if stream_stats is not None:
                frontier_boxes = sum(int(ids.shape[0]) for ids, _values in source_frontier)
                _record_stream_size(
                    stream_stats,
                    level_idx=level_idx,
                    key="adjoint_source_frontier_boxes",
                    size=frontier_boxes,
                )
                frontier_bytes = int(frontier_boxes) * _level_group_bytes_per_box(
                    level=level,
                    nrhs=int(nrhs),
                )
                _record_frontier_peak(stream_stats, frontier_bytes)
                level_counts = cast(
                    dict[str, int], stream_stats.setdefault("processed_chunk_count", {})
                )
                level_counts[str(level_idx)] = int(
                    level_counts.get(str(level_idx), 0) + len(source_frontier)
                )
                peak_boxes = cast(
                    dict[str, int], stream_stats.setdefault("processed_chunk_peak_boxes", {})
                )
                peak_boxes[str(level_idx)] = max(
                    int(peak_boxes.get(str(level_idx), 0)),
                    max(int(ids.shape[0]) for ids, _values in source_frontier),
                )
            _apply_same_level_far_adjoint_streamed_chunk_group(
                levels=levels,
                transfer_by_parent=transfer_by_parent,
                leaf_groups=hierarchy.leaf_groups,
                leaf_boundary=hierarchy.boundary,
                leaf_chunk_leaves=leaf_chunk_leaves,
                streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
                level_idx=int(level_idx),
                leaf_level=int(leaf_level),
                source_chunks=source_frontier,
                source_ranges=source_ranges,
                x_states=x_states,
                nrhs=int(nrhs),
                cupy=cupy,
                stream_stats=stream_stats,
            )
            for (box_ids, outgoing_adjoint), box_id_range in zip(
                source_frontier, source_ranges, strict=True
            ):
                _scatter_outgoing_adjoint_subset_streamed(
                    levels=levels,
                    transfer_by_parent=transfer_by_parent,
                    leaf_groups=hierarchy.leaf_groups,
                    leaf_boundary=hierarchy.boundary,
                    leaf_chunk_leaves=leaf_chunk_leaves,
                    streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
                    outgoing_bytes_in_flight=0,
                    level_idx=int(level_idx),
                    leaf_level=int(leaf_level),
                    box_ids_sorted=box_ids,
                    box_id_range=box_id_range,
                    outgoing_adjoint=outgoing_adjoint,
                    nrhs=int(nrhs),
                    y_out=y_far,
                    cupy=cupy,
                    stream_stats=stream_stats,
                )
            # The loop alias otherwise outlives the cleared frontier list.
            del outgoing_adjoint
            source_frontier.clear()
            _record_stream_pool_peak(cupy, stream_stats)
    return y_far


def _record_frontier_peak(stream_stats: dict[str, object], live_bytes: int) -> None:
    key = "frontier_budget_peak_bytes"
    stream_stats[key] = max(int(cast(int, stream_stats.get(key, 0))), live_bytes)


def _stream_incoming_frontier(
    *,
    levels: dict[int, CuPyMLFMMLevelData],
    transfer_by_parent: dict[int, CuPyMLFMMTransferData],
    leaf_groups: tuple[CuPyLeafApplyGroupData, ...],
    leaf_boundary: CuPyLeafBoundaryData,
    leaf_chunk_leaves: int | None,
    cached_outgoing: dict[int, Any] | None = None,
    streamed_far_chunk_bytes_budget: int,
    streamed_far_frontier_bytes_budget: int,
    frontier_bytes_in_flight: int,
    level_idx: int,
    leaf_level: int,
    frontier_chunks: list[tuple[Any, Any]],
    x_states: Any,
    y_out: Any,
    nrhs: int,
    cupy: Any,
    stream_stats: dict[str, object] | None,
    receive: Callable[[Any, Any], None] | None = None,
    frontier_ranges: tuple[range, ...] | None = None,
    selected_child_batches: dict[int, dict[Offset3, CuPyOffsetBatchData]] | None = None,
) -> None:
    """Apply one incoming frontier window recursively."""

    if not frontier_chunks:
        return
    current_frontier_boxes = sum(int(box_ids.shape[0]) for box_ids, _incoming in frontier_chunks)
    _record_stream_size(
        stream_stats,
        level_idx=level_idx,
        key="incoming_frontier_boxes",
        size=current_frontier_boxes,
    )
    current_frontier_bytes = current_frontier_boxes * _level_group_bytes_per_box(
        level=levels[int(level_idx)],
        nrhs=int(nrhs),
    )
    current_frontier_bytes_in_flight = int(frontier_bytes_in_flight) + int(current_frontier_bytes)
    if stream_stats is not None:
        # Intermediate outgoing residency borrows the frontier budget, whereas
        # a resident leaf is charged separately to the source reservation.
        borrowed_bytes = sum(
            _device_array_nbytes(values)
            for idx, values in (cached_outgoing or {}).items()
            if idx < leaf_level
        )
        _record_frontier_peak(stream_stats, current_frontier_bytes_in_flight + borrowed_bytes)
        level_counts = cast(dict[str, int], stream_stats.setdefault("processed_chunk_count", {}))
        level_counts[str(level_idx)] = int(
            level_counts.get(str(level_idx), 0) + len(frontier_chunks)
        )
        peak_boxes = cast(dict[str, int], stream_stats.setdefault("processed_chunk_peak_boxes", {}))
        peak_boxes[str(level_idx)] = max(
            int(peak_boxes.get(str(level_idx), 0)),
            max(int(box_ids.shape[0]) for box_ids, _incoming in frontier_chunks),
        )
    _apply_same_level_far_streamed_chunk_group(
        levels=levels,
        transfer_by_parent=transfer_by_parent,
        leaf_groups=leaf_groups,
        leaf_boundary=leaf_boundary,
        leaf_chunk_leaves=leaf_chunk_leaves,
        cached_outgoing=cached_outgoing,
        streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
        level_idx=int(level_idx),
        leaf_level=int(leaf_level),
        chunks=frontier_chunks,
        destination_ranges=frontier_ranges,
        x_states=x_states,
        nrhs=int(nrhs),
        cupy=cupy,
        stream_stats=stream_stats,
    )

    # The planner admits intermediate residency only along a prefix of
    # complete incoming frontiers, so this is its sole same-level visit.
    # Drop the shared reference before allocating the first child payload.
    if cached_outgoing and level_idx < leaf_level:
        cached_outgoing.pop(level_idx, None)

    if int(level_idx) >= int(leaf_level):
        for box_ids, incoming_chunk in frontier_chunks:
            if receive is not None:
                receive(incoming_chunk, box_ids)
            else:
                _receive_selected_leaves(
                    incoming_chunk,
                    selected_leaf_ids=box_ids,
                    leaf_groups=leaf_groups,
                    leaf_boundary=leaf_boundary,
                    leaf_chunk_leaves=leaf_chunk_leaves,
                    out=y_out,
                    cupy=cupy,
                    level_idx=int(leaf_level),
                    stream_stats=stream_stats,
                    conjugate_wavenumber=True,
                )
        return

    transfer_down = transfer_by_parent.get(int(level_idx))
    if transfer_down is None:
        raise RuntimeError(
            "Internal CuPy MLFMM error: missing transfer for streamed parent level "
            f"{int(level_idx)}."
        )
    child_level = int(transfer_down.child_level)
    selected_batches = (
        None if selected_child_batches is None else selected_child_batches.get(level_idx)
    )
    child_frontier_box_cap = _forward_frontier_box_cap(
        levels=levels,
        level_idx=child_level,
        leaf_level=int(leaf_level),
        nrhs=int(nrhs),
        bytes_budget=int(streamed_far_frontier_bytes_budget) - current_frontier_bytes_in_flight,
    )
    if stream_stats is not None:
        caps = cast(dict[str, int], stream_stats.setdefault("level_frontier_box_cap", {}))
        caps[str(child_level)] = child_frontier_box_cap
    child_frontier: list[tuple[Any, Any]] = []
    child_frontier_boxes = 0
    destination_groups: Iterable[Any] = (
        (box_ids for box_ids, _incoming in frontier_chunks)
        if frontier_ranges is None
        else frontier_ranges
    )
    for (_box_ids, incoming_chunk), destination_ids in zip(
        frontier_chunks, destination_groups, strict=True
    ):
        current_incoming = cupy.asarray(incoming_chunk, dtype=cupy.complex128)
        _record_stream_size(
            stream_stats,
            level_idx=child_level,
            key="incoming_child_frontier_cap",
            size=child_frontier_box_cap,
        )
        for next_child_level, child_chunk_ids, chunk_matches in _iter_child_chunk_specs_streamed(
            levels=levels,
            transfer_down=transfer_down,
            box_ids_sorted=destination_ids,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            chunk_box_cap_limit=child_frontier_box_cap,
            nrhs=int(nrhs),
            cupy=cupy,
            stream_stats=stream_stats,
            selected_batches=selected_batches,
        ):
            if next_child_level != child_level:
                raise RuntimeError(
                    "Internal CuPy MLFMM error: inconsistent streamed child frontier levels "
                    f"{int(child_level)} vs {int(next_child_level)}."
                )
            child_boxes = int(child_chunk_ids.shape[0])
            if child_frontier and child_frontier_boxes + child_boxes > child_frontier_box_cap:
                _stream_incoming_frontier(
                    levels=levels,
                    transfer_by_parent=transfer_by_parent,
                    leaf_groups=leaf_groups,
                    leaf_boundary=leaf_boundary,
                    leaf_chunk_leaves=leaf_chunk_leaves,
                    cached_outgoing=cached_outgoing,
                    streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
                    streamed_far_frontier_bytes_budget=int(streamed_far_frontier_bytes_budget),
                    frontier_bytes_in_flight=int(current_frontier_bytes_in_flight),
                    level_idx=int(child_level),
                    leaf_level=int(leaf_level),
                    frontier_chunks=child_frontier,
                    x_states=x_states,
                    y_out=y_out,
                    nrhs=int(nrhs),
                    cupy=cupy,
                    stream_stats=stream_stats,
                    receive=receive,
                    selected_child_batches=selected_child_batches,
                )
                child_frontier = []
                child_frontier_boxes = 0
            child_frontier.append(
                (
                    child_chunk_ids,
                    _build_child_incoming_chunk_streamed(
                        levels=levels,
                        transfer_down=transfer_down,
                        child_level=int(next_child_level),
                        child_chunk_ids=child_chunk_ids,
                        current_incoming=current_incoming,
                        chunk_matches=chunk_matches,
                        nrhs=int(nrhs),
                        cupy=cupy,
                    ),
                )
            )
            _record_stream_pool_peak(cupy, stream_stats)
            child_frontier_boxes += int(child_boxes)

    if not child_frontier:
        return
    _stream_incoming_frontier(
        levels=levels,
        transfer_by_parent=transfer_by_parent,
        leaf_groups=leaf_groups,
        leaf_boundary=leaf_boundary,
        leaf_chunk_leaves=leaf_chunk_leaves,
        cached_outgoing=cached_outgoing,
        streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
        streamed_far_frontier_bytes_budget=int(streamed_far_frontier_bytes_budget),
        frontier_bytes_in_flight=int(current_frontier_bytes_in_flight),
        level_idx=int(child_level),
        leaf_level=int(leaf_level),
        frontier_chunks=child_frontier,
        x_states=x_states,
        y_out=y_out,
        nrhs=int(nrhs),
        cupy=cupy,
        stream_stats=stream_stats,
        receive=receive,
        selected_child_batches=selected_child_batches,
    )


def _selected_incoming_schedule(
    hierarchy: CuPyMLFMMSampledData, *, leaves: Any, cupy: Any
) -> tuple[Any | None, dict[int, dict[Offset3, CuPyOffsetBatchData]]]:
    """Walk selected leaves back to their ancestors using the prepared transfers."""
    selected = cupy.asarray(leaves, dtype=cupy.int32)
    selected_batches: dict[int, dict[Offset3, CuPyOffsetBatchData]] = {}
    for level in range(hierarchy.leaf_level, hierarchy.hf_start_level, -1):
        if int(selected.size) == hierarchy.levels[level].n_boxes:
            return None, selected_batches
        child_batches = {}
        for shift, batch in hierarchy.transfers[level - 1].batches_by_shift.items():
            matched = _matched_sorted_rows(
                container_ids=batch.src_indices, selected_ids=selected, cupy=cupy
            )
            if matched is not None:
                child_rows, rows = matched
                child_batches[shift] = CuPyOffsetBatchData(
                    selected[child_rows], batch.dst_indices[rows]
                )
        selected_batches[level - 1] = child_batches
        selected = cupy.unique(
            cupy.concatenate(tuple(batch.dst_indices for batch in child_batches.values()))
        )
    return (
        None
        if int(selected.size) == hierarchy.levels[hierarchy.hf_start_level].n_boxes
        else selected,
        selected_batches,
    )


def _apply_sampled_far(
    hierarchy: CuPyMLFMMSampledData,
    x_states: Any,
    *,
    leaf_chunk_leaves: int | None,
    streamed_far_chunk_bytes_budget: int,
    streamed_far_frontier_bytes_budget: int,
    workspace: CuPyMLFMMFarWorkspace | None,
    cupy: Any,
    stream_stats: dict[str, object] | None,
    receive: Callable[[Any, Any], None] | None = None,
    selected_leaves: Any | None = None,
    resident_level: int | None = None,
) -> Any:
    """Apply sampled far interactions by streaming selected destination frontiers."""

    n_particles, nm, nrhs = (int(v) for v in x_states.shape)
    y_far = (
        None
        if receive is not None
        else (
            workspace.y_states
            if workspace is not None
            else cupy.zeros((n_particles, int(nm), int(nrhs)), dtype=cupy.complex128)
        )
    )
    if y_far is not None:
        y_far.fill(0)
    _record_stream_pool_peak(cupy, stream_stats)
    levels = hierarchy.levels
    transfer_by_parent = hierarchy.transfers
    hf_start = int(hierarchy.hf_start_level)
    leaf_level = int(hierarchy.leaf_level)
    start_level = levels[hf_start]
    top_ids, selected_child_batches = (
        (None, None)
        if selected_leaves is None
        else _selected_incoming_schedule(hierarchy, leaves=selected_leaves, cupy=cupy)
    )
    cached_outgoing: dict[int, Any] = {}
    if resident_level is not None:
        # The result itself has already been budgeted. Give its children
        # the same streaming allowance as an ordinary source traversal.
        payload = _level_directional_bytes(levels[resident_level], nrhs)
        cached_outgoing[resident_level] = _build_outgoing_subset_streamed(
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=hierarchy.leaf_groups,
            leaf_boundary=hierarchy.boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            streamed_far_chunk_bytes_budget=streamed_far_chunk_bytes_budget + payload,
            outgoing_bytes_in_flight=0,
            level_idx=resident_level,
            leaf_level=leaf_level,
            box_ids_sorted=range(levels[resident_level].n_boxes),
            x_states=x_states,
            nrhs=nrhs,
            build_reason="leaf_cache" if resident_level == leaf_level else "level_cache",
            cupy=cupy,
            stream_stats=stream_stats,
        )
    top_chunk_box_cap = _level_chunk_box_cap(
        level=start_level,
        nrhs=int(nrhs),
        bytes_budget=int(streamed_far_chunk_bytes_budget),
    )
    top_frontier_box_cap = _forward_frontier_box_cap(
        levels=levels,
        level_idx=hf_start,
        leaf_level=leaf_level,
        nrhs=int(nrhs),
        bytes_budget=int(streamed_far_frontier_bytes_budget),
    )
    top_chunk_box_cap = min(int(top_chunk_box_cap), int(top_frontier_box_cap))
    if stream_stats is not None:
        chunk_caps = cast(dict[str, int], stream_stats.setdefault("level_chunk_box_cap", {}))
        frontier_caps = cast(dict[str, int], stream_stats.setdefault("level_frontier_box_cap", {}))
        chunk_caps[str(hf_start)] = int(top_chunk_box_cap)
        frontier_caps[str(hf_start)] = int(top_frontier_box_cap)
    # Process the sampled hierarchy as frontiers so one source chunk can feed
    # more than one destination chunk before the traversal descends.
    for top_frontier, top_ranges in _iter_zero_directional_frontiers_for_level(
        level=start_level,
        chunk_box_cap=int(top_chunk_box_cap),
        frontier_box_cap=int(top_frontier_box_cap),
        nrhs=int(nrhs),
        cupy=cupy,
        selected_ids=top_ids,
    ):
        _stream_incoming_frontier(
            cached_outgoing=cached_outgoing,
            levels=levels,
            transfer_by_parent=transfer_by_parent,
            leaf_groups=hierarchy.leaf_groups,
            leaf_boundary=hierarchy.boundary,
            leaf_chunk_leaves=leaf_chunk_leaves,
            streamed_far_chunk_bytes_budget=int(streamed_far_chunk_bytes_budget),
            streamed_far_frontier_bytes_budget=int(streamed_far_frontier_bytes_budget),
            frontier_bytes_in_flight=0,
            level_idx=int(hf_start),
            leaf_level=int(leaf_level),
            frontier_chunks=top_frontier,
            frontier_ranges=top_ranges if top_ids is None else None,
            x_states=x_states,
            y_out=y_far,
            nrhs=int(nrhs),
            cupy=cupy,
            stream_stats=stream_stats,
            receive=receive,
            selected_child_batches=selected_child_batches,
        )
        top_frontier.clear()
    _record_stream_pool_peak(cupy, stream_stats)
    return y_far


def _device_array_nbytes(arr: Any) -> int:
    """Return device-array byte size when available, otherwise zero."""

    return 0 if arr is None else int(arr.nbytes)


@dataclass(frozen=True)
class _StreamedFarMemoryPlan:
    """Resolved transient-memory plan for one streamed sampled action.

    ``source_outgoing_bytes_budget`` is the remaining streaming budget after
    reserving ``leaf_outgoing_bytes``. Both count towards the transient plan.
    A short-lived intermediate level uses frontier_reuse_bytes within the
    frontier budget. It is released before descendant storage is allocated.
    """

    device_limit_bytes: int
    active_used_bytes_before_far: int
    stream_transient_budget_bytes: int
    frontier_bytes_budget: int
    source_outgoing_bytes_budget: int
    unmodeled_temp_reserve_bytes: int
    pool_limit_bytes: int
    pool_limit_applied: bool
    source_outgoing_budget_clipped: bool
    source_outgoing_budget_fragmentation_clipped: bool = False
    largest_single_allocation_bytes: int = 0
    guaranteed_fresh_allocation_bytes: int = 0
    fragmentation_guard_bytes: int = 0
    leaf_outgoing_bytes: int = 0
    resident_level: int | None = None
    frontier_reuse_bytes: int = 0


def _record_stream_pool_peak(cupy: Any, stream_stats: dict[str, object] | None) -> None:
    """Record per-apply CuPy pool peaks when stream diagnostics are enabled."""

    if stream_stats is None:
        return
    pool = cupy.get_default_memory_pool()
    stream_stats["pool_peak_used_bytes"] = max(
        int(cast(int, stream_stats.get("pool_peak_used_bytes", 0))),
        int(pool.used_bytes()),
    )
    stream_stats["pool_peak_total_bytes"] = max(
        int(cast(int, stream_stats.get("pool_peak_total_bytes", 0))),
        int(pool.total_bytes()),
    )


def _streamed_far_memory_plan(
    *,
    snapshot: CuPyAllocatorSnapshot,
    explicit_source_budget: int | None,
    hf_start_incoming_bytes: int,
    full_level_incoming_bytes: int,
) -> _StreamedFarMemoryPlan:
    """Resolve source/frontier budgets from one active-memory plan."""

    # Pool headroom alone can overstate capacity when other GPU workloads or
    # non-pool allocations occupy device memory.
    active_headroom = cupy_guarded_available_bytes(snapshot)
    # Only part of the active headroom is donated to streamed far transients.
    # The rest covers short-lived CuPy temporaries, cached-block fragmentation,
    # and traversal-local arrays that are not represented by the source/frontier
    # directional byte models.
    stream_transient_budget = max(
        _STREAMED_FAR_MIN_SOURCE_CHUNK_BYTES,
        int(float(active_headroom) * _STREAMED_FAR_TRANSIENT_FRACTION_OF_ACTIVE_HEADROOM),
    )
    unmodeled_temp_reserve = max(0, int(active_headroom) - int(stream_transient_budget))
    min_frontier = max(
        _STREAMED_FAR_MIN_FRONTIER_BYTES,
        int(hf_start_incoming_bytes),
    )
    desired_frontier = max(
        min_frontier,
        int(float(stream_transient_budget) * _STREAMED_FAR_FRONTIER_FRACTION_OF_TRANSIENT),
    )
    frontier_budget = min(
        int(full_level_incoming_bytes),
        int(desired_frontier),
        max(
            _STREAMED_FAR_MIN_FRONTIER_BYTES,
            int(stream_transient_budget) - _STREAMED_FAR_MIN_SOURCE_CHUNK_BYTES,
        ),
    )
    frontier_budget = max(_STREAMED_FAR_MIN_FRONTIER_BYTES, int(frontier_budget))
    source_room = max(
        _STREAMED_FAR_MIN_SOURCE_CHUNK_BYTES,
        int(stream_transient_budget) - int(frontier_budget),
    )
    source_budget = source_room
    source_clipped = False
    if explicit_source_budget is not None:
        requested = int(explicit_source_budget)
        source_clipped = requested > int(source_room)
        source_budget = min(requested, source_room)
    return _StreamedFarMemoryPlan(
        device_limit_bytes=int(snapshot.effective_device_limit_bytes),
        active_used_bytes_before_far=int(snapshot.pool_used_bytes),
        stream_transient_budget_bytes=int(stream_transient_budget),
        frontier_bytes_budget=int(frontier_budget),
        source_outgoing_bytes_budget=int(source_budget),
        unmodeled_temp_reserve_bytes=int(unmodeled_temp_reserve),
        pool_limit_bytes=int(snapshot.pool_limit_bytes),
        pool_limit_applied=bool(snapshot.pool_limit_applied),
        source_outgoing_budget_clipped=bool(source_clipped),
    )


def _largest_streamed_directional_allocation_bytes(
    hierarchy: CuPyMLFMMSampledData,
    *,
    nrhs: int,
    source_outgoing_bytes_budget: int,
) -> int:
    """Return the largest individual directional or transfer allocation."""

    largest = 0
    for level_idx in range(int(hierarchy.hf_start_level), int(hierarchy.leaf_level) + 1):
        level = hierarchy.levels[level_idx]
        box_cap = min(
            int(level.n_boxes),
            _level_chunk_box_cap(
                level=level,
                nrhs=int(nrhs),
                bytes_budget=int(source_outgoing_bytes_budget),
            ),
        )
        largest = max(
            int(largest),
            int(box_cap) * _level_single_allocation_bytes_per_box(level=level, nrhs=int(nrhs)),
        )
    return int(largest)


def _clip_stream_plan_to_fresh_allocation_headroom(
    plan: _StreamedFarMemoryPlan,
    *,
    hierarchy: CuPyMLFMMSampledData,
    nrhs: int,
    guaranteed_fresh_allocation_bytes: int,
) -> _StreamedFarMemoryPlan:
    """Keep a source chunk allocatable when cached blocks remain fragmented."""

    fresh_bytes = max(0, int(guaranteed_fresh_allocation_bytes))
    largest = _largest_streamed_directional_allocation_bytes(
        hierarchy,
        nrhs=int(nrhs),
        source_outgoing_bytes_budget=int(plan.source_outgoing_bytes_budget),
    )
    source_budget = int(plan.source_outgoing_bytes_budget)
    fragmentation_clipped = False
    if largest > fresh_bytes:
        minimum_fresh_bytes = max(
            _level_single_allocation_bytes_per_box(
                level=hierarchy.levels[level_idx], nrhs=int(nrhs)
            )
            for level_idx in range(int(hierarchy.hf_start_level), int(hierarchy.leaf_level) + 1)
        )
        if fresh_bytes < int(minimum_fresh_bytes):
            raise MemoryError(
                "CuPy MLFMM cannot reserve one streamed directional box within the "
                "guarded device-memory limit. Free other device allocations or set a "
                "smaller problem/box order."
            )
        safe_budgets = []
        for level_idx in range(int(hierarchy.hf_start_level), int(hierarchy.leaf_level) + 1):
            level = hierarchy.levels[level_idx]
            allocation_bytes = _level_single_allocation_bytes_per_box(level=level, nrhs=int(nrhs))
            allocation_box_cap = max(1, int(fresh_bytes) // max(1, int(allocation_bytes)))
            safe_budgets.append(
                allocation_box_cap * _level_chunk_bytes_per_box(level=level, nrhs=int(nrhs))
            )
        source_budget = min(int(source_budget), min(safe_budgets))
        fragmentation_clipped = source_budget < int(plan.source_outgoing_bytes_budget)
        largest = _largest_streamed_directional_allocation_bytes(
            hierarchy,
            nrhs=int(nrhs),
            source_outgoing_bytes_budget=int(source_budget),
        )
        if largest > fresh_bytes:
            raise MemoryError(
                "CuPy MLFMM cannot fit its smallest streamed directional allocation "
                "within guaranteed fresh device-memory headroom."
            )
    return replace(
        plan,
        source_outgoing_bytes_budget=int(source_budget),
        source_outgoing_budget_clipped=(
            bool(plan.source_outgoing_budget_clipped) or bool(fragmentation_clipped)
        ),
        source_outgoing_budget_fragmentation_clipped=bool(fragmentation_clipped),
        largest_single_allocation_bytes=int(largest),
        guaranteed_fresh_allocation_bytes=int(fresh_bytes),
        fragmentation_guard_bytes=max(
            0,
            int(plan.source_outgoing_bytes_budget) - int(source_budget),
        ),
    )


def _resolve_streamed_far_memory_plan(
    cupy: Any,
    *,
    hierarchy: CuPyMLFMMSampledData,
    nrhs: int,
    explicit_source_budget: int | None,
    hf_start_incoming_bytes: int,
    full_level_incoming_bytes: int,
) -> tuple[CuPyAllocatorSnapshot, _StreamedFarMemoryPlan]:
    """Resolve one allocation-shape-aware streamed-far memory plan."""

    snapshot = cupy_allocator_snapshot(cupy, apply_pool_limit=True)
    plan = _streamed_far_memory_plan(
        snapshot=snapshot,
        explicit_source_budget=explicit_source_budget,
        hf_start_incoming_bytes=int(hf_start_incoming_bytes),
        full_level_incoming_bytes=int(full_level_incoming_bytes),
    )
    largest_allocation = _largest_streamed_directional_allocation_bytes(
        hierarchy,
        nrhs=int(nrhs),
        source_outgoing_bytes_budget=int(plan.source_outgoing_bytes_budget),
    )
    if (
        int(largest_allocation) > int(snapshot.guaranteed_fresh_allocation_bytes)
        and int(snapshot.pool_free_bytes) > 0
    ):
        first_snapshot = snapshot
        snapshot = cupy_allocator_snapshot(
            cupy,
            apply_pool_limit=True,
            required_fresh_allocation_bytes=int(largest_allocation),
        )
        snapshot = replace(
            snapshot,
            pool_limit_applied=(
                bool(first_snapshot.pool_limit_applied) or bool(snapshot.pool_limit_applied)
            ),
            pool_trimmed_to_limit=(
                bool(first_snapshot.pool_trimmed_to_limit) or bool(snapshot.pool_trimmed_to_limit)
            ),
            pool_trimmed_for_fragmentation=(
                bool(first_snapshot.pool_trimmed_for_fragmentation)
                or bool(snapshot.pool_trimmed_for_fragmentation)
            ),
        )
        plan = _streamed_far_memory_plan(
            snapshot=snapshot,
            explicit_source_budget=explicit_source_budget,
            hf_start_incoming_bytes=int(hf_start_incoming_bytes),
            full_level_incoming_bytes=int(full_level_incoming_bytes),
        )
    plan = _clip_stream_plan_to_fresh_allocation_headroom(
        plan,
        hierarchy=hierarchy,
        nrhs=int(nrhs),
        guaranteed_fresh_allocation_bytes=int(snapshot.guaranteed_fresh_allocation_bytes),
    )
    return snapshot, plan


def _reserve_outgoing_level(
    plan: _StreamedFarMemoryPlan,
    *,
    hierarchy: CuPyMLFMMSampledData,
    nrhs: int,
    explicit_source_budget: int | None,
) -> _StreamedFarMemoryPlan:
    """Prefer complete leaves, otherwise reuse space before deeper frontiers."""
    if hierarchy.leaf_level <= hierarchy.hf_start_level:
        return plan
    # Streaming minima are soft targets under extreme memory pressure. Do
    # not reserve optional residency when those targets already exceed the
    # modeled transient allowance.
    if (
        plan.source_outgoing_bytes_budget + plan.frontier_bytes_budget
        > plan.stream_transient_budget_bytes
    ):
        return plan
    leaf = hierarchy.levels[hierarchy.leaf_level]
    payload = _level_directional_bytes(leaf, nrhs)
    remaining = plan.source_outgoing_bytes_budget - payload
    stack = sum(
        _level_chunk_bytes_per_box(level=level, nrhs=nrhs) for level in hierarchy.levels.values()
    )
    # Resident M2L reads global rows in place. Keep at least as much
    # space for streaming as for residency, including the recursive stack.
    if not payload or plan.source_outgoing_bytes_budget < stack:
        return plan
    if remaining >= max(payload, stack):
        largest = _largest_streamed_directional_allocation_bytes(
            hierarchy, nrhs=nrhs, source_outgoing_bytes_budget=remaining
        )
        if payload + largest <= plan.guaranteed_fresh_allocation_bytes:
            return replace(
                plan,
                resident_level=hierarchy.leaf_level,
                leaf_outgoing_bytes=payload,
                source_outgoing_bytes_budget=remaining,
                largest_single_allocation_bytes=max(payload, largest),
            )

    # Honor an explicit source cap: complete leaves may be reserved inside
    # it above, but do not borrow additional outgoing storage from the frontier.
    if explicit_source_budget is not None:
        return plan

    # _forward_frontier_box_cap reserves at most half for descendants.
    # Fitting two arrays at every step guarantees one visit per level
    # through the chosen frontier and room for its outgoing rows until descent.
    remaining = plan.frontier_bytes_budget
    largest = plan.largest_single_allocation_bytes
    for idx in range(hierarchy.hf_start_level, hierarchy.leaf_level):
        size = _level_directional_bytes(hierarchy.levels[idx], nrhs)
        remaining -= size
        if size > remaining:
            break
        if (
            idx > hierarchy.hf_start_level
            and size + largest <= plan.guaranteed_fresh_allocation_bytes
        ):
            plan = replace(
                plan,
                resident_level=idx,
                frontier_reuse_bytes=size,
                largest_single_allocation_bytes=max(size, largest),
            )
    return plan


def _resolve_sampled_stream_plan(
    cupy: Any,
    *,
    hierarchy: CuPyMLFMMSampledData,
    nrhs: int,
    explicit_source_budget: int | None,
    adjoint: bool = False,
    reuse_outgoing: bool = False,
) -> tuple[CuPyAllocatorSnapshot, _StreamedFarMemoryPlan, int, int]:
    """Resolve the shared forward/reverse streamed hierarchy budgets.

    The two directional traversals use the same total byte budgets. Forward
    grouping reserves room for live descendants, while reverse grouping visits
    one source frontier at a time.
    """

    n_rhs = int(nrhs)
    hf_start_level = hierarchy.levels[int(hierarchy.hf_start_level)]
    leaf = hierarchy.levels[int(hierarchy.leaf_level)]
    snapshot, plan = _resolve_streamed_far_memory_plan(
        cupy,
        hierarchy=hierarchy,
        nrhs=n_rhs,
        explicit_source_budget=explicit_source_budget,
        hf_start_incoming_bytes=_level_directional_bytes(hf_start_level, n_rhs),
        full_level_incoming_bytes=max(
            _level_directional_bytes(hierarchy.levels[i], n_rhs)
            for i in range(hierarchy.hf_start_level, hierarchy.leaf_level + 1)
        ),
    )
    if reuse_outgoing and not adjoint:
        plan = _reserve_outgoing_level(
            plan, hierarchy=hierarchy, nrhs=n_rhs, explicit_source_budget=explicit_source_budget
        )
    frontier_box_cap = min(
        int(hf_start_level.n_boxes),
        (
            _level_group_box_cap(
                level=hf_start_level,
                nrhs=n_rhs,
                bytes_budget=int(plan.frontier_bytes_budget),
            )
            if adjoint
            else _forward_frontier_box_cap(
                levels=hierarchy.levels,
                level_idx=int(hierarchy.hf_start_level),
                leaf_level=int(hierarchy.leaf_level),
                nrhs=n_rhs,
                bytes_budget=int(plan.frontier_bytes_budget),
            )
        ),
    )
    chunk_box_cap = min(
        int(leaf.n_boxes),
        _level_chunk_box_cap(
            level=leaf,
            nrhs=n_rhs,
            bytes_budget=int(plan.source_outgoing_bytes_budget),
        ),
    )
    return snapshot, plan, int(chunk_box_cap), int(frontier_box_cap)


@dataclass
class CuPyMLFMMCouplingOperator:
    """Device repeated actions for a canonical host-built MLFMM plan.

    Particle boundaries are direct angular contractions. All sampled depths
    stream bounded frontiers, including depth two with no transfer edges.
    Exact-near work uses near_dtype, while angular work accumulates in
    complex128. Returned arrays never expose reusable workspace storage.
    """

    prepared_data: CuPyMLFMMPreparedData
    host_cache: CuPyMLFMMHostCacheData | None = field(default=None, repr=False)
    host_cache_summary: dict[str, object] | None = field(default=None, repr=False)
    host_cache_policy: CuPyMLFMMHostCachePolicy = field(default_factory=CuPyMLFMMHostCachePolicy)
    dtype: np.dtype = COMPLEX128_DTYPE
    _last_resolved_streamed_far_chunk_box_cap: int | None = field(
        default=None, init=False, repr=False
    )
    _last_resolved_streamed_far_frontier_box_cap: int | None = field(
        default=None, init=False, repr=False
    )
    _last_resolved_streamed_far_chunk_bytes_budget: int | None = field(
        default=None, init=False, repr=False
    )
    _last_resolved_streamed_far_frontier_bytes_budget: int | None = field(
        default=None, init=False, repr=False
    )
    _last_stream_memory_plan: _StreamedFarMemoryPlan | None = field(
        default=None, init=False, repr=False
    )
    _last_allocator_snapshot_before_stream_plan: CuPyAllocatorSnapshot | None = field(
        default=None, init=False, repr=False
    )
    _last_stream_stats: dict[str, object] | None = field(default=None, init=False, repr=False)
    _last_apply_timing_seconds: dict[str, float] | None = field(
        default=None, init=False, repr=False
    )
    _device_pool_peak_used_bytes: int = field(default=0, init=False, repr=False)
    _device_pool_peak_total_bytes: int = field(default=0, init=False, repr=False)
    _near_workspace_cache: dict[CuPyMLFMMNearWorkspaceKey, CuPyMLFMMNearWorkspace] = field(
        default_factory=dict, init=False, repr=False
    )
    _far_workspace_cache: dict[CuPyMLFMMFarWorkspaceKey, CuPyMLFMMFarWorkspace] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def lmax(self) -> int:
        return self.prepared_data.lmax

    @property
    def n_particles(self) -> int:
        return int(self.prepared_data.near_pairs.positions.size) // 3

    @property
    def k(self) -> complex:
        return self.prepared_data.k

    @property
    def near_dtype(self) -> np.dtype:
        return self.prepared_data.near_pairs.near_dtype

    def _update_device_pool_peak(
        self, *, cupy: Any, stream_stats: dict[str, object] | None = None
    ) -> None:
        pool = cupy.get_default_memory_pool()
        used, total = int(pool.used_bytes()), int(pool.total_bytes())
        if stream_stats is not None:
            used = max(used, cast(int, stream_stats.get("pool_peak_used_bytes", 0)))
            total = max(total, cast(int, stream_stats.get("pool_peak_total_bytes", 0)))
        self._device_pool_peak_used_bytes = max(self._device_pool_peak_used_bytes, used)
        self._device_pool_peak_total_bytes = max(self._device_pool_peak_total_bytes, total)

    def hierarchy_diagnostics(self) -> dict[str, object]:
        """Report sampled translation orders and angular grids."""
        hierarchy = self.prepared_data.hierarchy
        rows = [
            {
                "level": level.level,
                "n_boxes": level.n_boxes,
                "translator_order": level.translator_order,
                "grid_order": level.grid.order,
                "n_directions": level.grid.n_directions,
                "far_offset_count": len(level.far_offset_batches),
                "transfer_scratch_directions": level.transfer_scratch_directions,
            }
            for level in hierarchy.levels.values()
        ]
        return {
            "stage": self.prepared_data.stage,
            "source_order": hierarchy.source_order,
            "leaf_level": hierarchy.leaf_level,
            "hf_start_level": hierarchy.hf_start_level,
            "transfer_edges": [
                {
                    "child_level": transfer.child_level,
                    "parent_level": transfer.parent_level,
                    "map_bytes": transfer.map_bytes,
                    "scratch_directions": max(
                        transfer.map_up.scratch_size, transfer.map_down.scratch_size
                    ),
                }
                for transfer in hierarchy.transfers.values()
            ],
            "levels": {
                "n_levels": len(rows),
                "levels": rows,
                "translator_orders": [row["translator_order"] for row in rows],
                "grid_orders": [row["grid_order"] for row in rows],
                "direction_counts": sorted({row["n_directions"] for row in rows}),
            },
        }

    def memory_diagnostics(self) -> dict[str, object]:
        """Report retained storage and sampled allocator observations.

        Lifetime pool peaks include action-boundary samples and, when enabled,
        the intra-traversal samples. They are not continuous allocator traces.
        Pool totals include retained free blocks. Used bytes count live allocations.
        The modeled ``frontier_budget_peak_bytes`` includes borrowed intermediate
        outgoing rows and excludes source scratch and separately reserved leaves.
        """
        cupy, _ = import_cupy()
        info = cupy_allocator_memory_info(cupy)
        near_bytes = sum(
            _device_array_nbytes(ws.y_states) for ws in self._near_workspace_cache.values()
        )
        far_bytes = sum(
            _device_array_nbytes(ws.y_states) for ws in self._far_workspace_cache.values()
        )
        stage = self.prepared_data.hierarchy
        boundary_bytes = _device_array_nbytes(stage.boundary.basis) + _device_array_nbytes(
            stage.boundary.directions
        )
        geometry_bytes = sum(
            _device_array_nbytes(group.leaf_ids)
            + _device_array_nbytes(group.particle_indices)
            + _device_array_nbytes(group.pair_deltas)
            for group in stage.leaf_groups
        )
        plan = self._last_stream_memory_plan
        snapshot = self._last_allocator_snapshot_before_stream_plan
        chunks = _leaf_chunk_summary(
            leaf_groups=stage.leaf_groups,
            leaf_chunk_leaves=self.host_cache_policy.leaf_chunk_leaves,
        )
        streaming = {
            "execution_mode": "streamed_chunk_local",
            "collect_stream_stats": self.host_cache_policy.collect_stream_stats,
            "memory_plan": None
            if plan is None
            else {item.name: getattr(plan, item.name) for item in fields(plan)},
            "allocator_before_plan": None
            if snapshot is None
            else {item.name: getattr(snapshot, item.name) for item in fields(snapshot)},
            "resolved_streamed_far_chunk_box_cap": self._last_resolved_streamed_far_chunk_box_cap,
            "resolved_streamed_far_frontier_box_cap": self._last_resolved_streamed_far_frontier_box_cap,
            "resolved_streamed_far_chunk_bytes_budget": self._last_resolved_streamed_far_chunk_bytes_budget,
            "resolved_streamed_far_frontier_bytes_budget": self._last_resolved_streamed_far_frontier_bytes_budget,
            "resolved_leaf_chunk_leaves_by_occupancy": None
            if chunks is None
            else chunks["by_occupancy"],
            "last_apply_stats": None
            if self._last_stream_stats is None
            else dict(self._last_stream_stats),
            "last_apply_timing_seconds": None
            if self._last_apply_timing_seconds is None
            else dict(self._last_apply_timing_seconds),
        }
        return {
            "host_cache_retention": self.host_cache_policy.host_cache_retention,
            "host_cache_retained": self.host_cache is not None,
            "host_cache_summary": None
            if self.host_cache_summary is None
            else dict(self.host_cache_summary),
            "leaf_chunk_leaves": self.host_cache_policy.leaf_chunk_leaves,
            "streamed_far_chunk_bytes_budget": self.host_cache_policy.streamed_far_chunk_bytes_budget,
            "streamed_far_frontier_bytes_budget": self._last_resolved_streamed_far_frontier_bytes_budget,
            "collect_stream_stats": self.host_cache_policy.collect_stream_stats,
            "direct_boundary_bytes": boundary_bytes,
            "leaf_geometry_bytes": geometry_bytes,
            "device_pool": {
                "used_bytes": int(info["pool_used_bytes"]),
                "total_bytes": int(info["pool_total_bytes"]),
                "cached_bytes": int(info["pool_cached_bytes"]),
                "peak_used_bytes_seen_by_operator": self._device_pool_peak_used_bytes,
                "peak_total_bytes_seen_by_operator": self._device_pool_peak_total_bytes,
                "pinned_free_blocks": int(cupy.get_default_pinned_memory_pool().n_free_blocks()),
            },
            "device_mem_info": {
                "free_bytes": int(info["free_bytes"]),
                "effective_free_bytes": int(info["effective_free_bytes"]),
                "total_bytes": int(info["total_bytes"]),
            },
            "workspace_cache_entries": {
                "near": len(self._near_workspace_cache),
                "far": len(self._far_workspace_cache),
            },
            "workspace_bytes": {
                "near_total_bytes": near_bytes,
                "far_total_bytes": far_bytes,
                "total_bytes": near_bytes + far_bytes,
            },
            "sampled_streaming": streaming,
        }

    def _apply(self, x: Any, *, adjoint: bool) -> Any:
        cupy, _ = import_cupy()
        collect = bool(self.host_cache_policy.collect_stream_stats)

        def start_timer() -> float:
            return time.perf_counter() if collect else 0.0

        def elapsed(started: float) -> float:
            if not collect:
                return 0.0
            cupy.cuda.get_current_stream().synchronize()
            return time.perf_counter() - started

        started = start_timer()
        self._update_device_pool_peak(cupy=cupy)
        out_dtype = np.dtype(self.dtype)
        if out_dtype not in {np.dtype(np.complex64), np.dtype(np.complex128)}:
            raise ValueError("CuPy MLFMM supports complex64 or complex128 coefficients.")
        nm, n_particles = n_modes(self.lmax), self.n_particles
        states, squeezed = _reshape_unknowns_to_particle_modes(
            x,
            n_particles=n_particles,
            nm=nm,
            dtype=out_dtype,
            cupy=cupy,
        )
        nrhs = int(states.shape[2])
        self._last_stream_memory_plan = None
        self._last_allocator_snapshot_before_stream_plan = None
        self._last_resolved_streamed_far_chunk_box_cap = None
        self._last_resolved_streamed_far_frontier_box_cap = None
        self._last_resolved_streamed_far_chunk_bytes_budget = None
        self._last_resolved_streamed_far_frontier_bytes_budget = None
        self._last_stream_stats = None
        self._last_apply_timing_seconds = None
        if nrhs == 0:
            # There is no numerical work or runtime memory plan to resolve.
            # Keep existing nonempty workspaces available for later actions.
            return cupy.empty((n_particles * nm, 0), dtype=out_dtype)
        setup_started = start_timer()
        near_ws = _ensure_exact_near_workspace(
            self.prepared_data,
            n_particles=n_particles,
            nm=nm,
            nrhs=nrhs,
            cache=self._near_workspace_cache,
            cupy=cupy,
        )
        setup_seconds = elapsed(setup_started)
        near_started = start_timer()
        near = _apply_exact_near_pairs(
            self.prepared_data, states, workspace=near_ws, cupy=cupy, adjoint=adjoint
        )
        near_seconds = elapsed(near_started)
        stats: dict[str, object] | None = None
        setup_started = start_timer()
        hierarchy = self.prepared_data.hierarchy
        far_ws = _ensure_far_workspace(
            n_particles=n_particles,
            nm=nm,
            nrhs=nrhs,
            cache=self._far_workspace_cache,
            cupy=cupy,
        )
        snapshot, plan, chunk_cap, frontier_cap = _resolve_sampled_stream_plan(
            cupy,
            hierarchy=hierarchy,
            nrhs=nrhs,
            explicit_source_budget=self.host_cache_policy.streamed_far_chunk_bytes_budget,
            adjoint=adjoint,
            reuse_outgoing=True,
        )
        self._last_stream_memory_plan = plan
        self._last_allocator_snapshot_before_stream_plan = snapshot
        self._last_resolved_streamed_far_chunk_box_cap = chunk_cap
        self._last_resolved_streamed_far_frontier_box_cap = frontier_cap
        self._last_resolved_streamed_far_chunk_bytes_budget = plan.source_outgoing_bytes_budget
        self._last_resolved_streamed_far_frontier_bytes_budget = plan.frontier_bytes_budget
        stats = {"action": "adjoint" if adjoint else "forward"} if collect else None
        setup_seconds += elapsed(setup_started)
        far_started = start_timer()
        action = (
            _apply_sampled_far_adjoint
            if adjoint
            else partial(_apply_sampled_far, resident_level=plan.resident_level)
        )
        far = action(
            hierarchy,
            states,
            leaf_chunk_leaves=self.host_cache_policy.leaf_chunk_leaves,
            streamed_far_chunk_bytes_budget=plan.source_outgoing_bytes_budget,
            streamed_far_frontier_bytes_budget=plan.frontier_bytes_budget,
            workspace=far_ws,
            cupy=cupy,
            stream_stats=stats,
        )
        far_seconds = elapsed(far_started)
        if stats is not None:
            stats.pop("_internal_same_level_source_union_history", None)
        self._last_stream_stats = stats
        combine_started = start_timer()
        result = _combine_near_far_outputs(near, far, out_dtype=out_dtype, cupy=cupy)
        combine_seconds = elapsed(combine_started)
        # Include the intra-traversal samples when collected; cached outgoing
        # rows and recursive directional buffers have been released by now.
        self._update_device_pool_peak(cupy=cupy, stream_stats=stats)
        self._last_apply_timing_seconds = (
            {
                "total": time.perf_counter() - started,
                "setup": setup_seconds,
                "exact_near": near_seconds,
                "sampled_far": far_seconds,
                "combine": combine_seconds,
            }
            if collect
            else None
        )
        return _restore_unknown_shape(result, squeezed=squeezed)

    def apply(self, x: Any) -> Any:
        return self._apply(x, adjoint=False)

    def apply_adjoint(self, x: Any) -> Any:
        """Reverse the same angular maps, phases, translations and exact-near action."""
        return self._apply(x, adjoint=True)

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError(
            "CuPyMLFMMCouplingOperator is runtime-only and non-picklable; "
            "persist a host cache instead."
        )

    def __setstate__(self, _state: dict[str, Any]) -> None:
        raise TypeError("Rebuild CuPyMLFMMCouplingOperator from its canonical host plan or cache.")


def prepare_mlfmm_cupy_coupling(
    coupling: MLFMMCouplingOperator,
    *,
    host_cache_policy: CuPyMLFMMHostCachePolicy | None = None,
) -> CuPyMLFMMCouplingOperator:
    """Wrap a CPU-built MLFMM plan; its near radial table must use linear interpolation."""

    policy = _resolve_host_cache_policy(host_cache_policy)
    host_cache = _build_mlfmm_cupy_host_cache(coupling)
    prepared = prepare_mlfmm_cupy_data(host_cache)
    retention = str(policy.host_cache_retention)
    host_cache_summary = (
        None if retention == "none" else _runtime_host_cache_summary(host_cache, policy=policy)
    )
    return CuPyMLFMMCouplingOperator(
        prepared_data=prepared,
        host_cache=(host_cache if retention == "full" else None),
        host_cache_summary=host_cache_summary,
        host_cache_policy=policy,
        dtype=np.dtype(coupling.dtype),
    )


def build_mlfmm_cupy_host_cache(
    coupling: MLFMMCouplingOperator,
) -> CuPyMLFMMHostCacheData:
    """Build compact host-only reusable MLFMM state for explicit debug workflows."""

    return _build_mlfmm_cupy_host_cache(coupling)


def prepare_mlfmm_cupy_hierarchy(hierarchy: MLFMMSampledHierarchy) -> CuPyMLFMMSampledData:
    """Upload sampled propagation and leaf emission from a source hierarchy."""
    cupy, _ = import_cupy()
    offsets, indices = _pack_index_lists(
        [leaf.particle_indices for leaf in hierarchy.partition.leaves],
        n_particles=len(hierarchy.positions),
    )
    return _upload_sampled_hierarchy(
        _build_host_sampled_hierarchy(hierarchy),
        CuPyMLFMMPartitionData(offsets, indices),
        k=hierarchy.k,
        cupy=cupy,
    )


def prepare_mlfmm_cupy_data(
    source: MLFMMCouplingOperator | CuPyMLFMMHostCacheData,
) -> CuPyMLFMMPreparedData:
    """Upload repeated-apply MLFMM structures from a CPU-built coupling plan.

    Parameters
    ----------
    source:
        Either the CPU-built MLFMM coupling object from
        `prepare_mlfmm_coupling(...)`, or a compact host cache payload.

    Returns
    -------
    CuPyMLFMMPreparedData
        Device-resident representation of all repeated-apply data needed by
        the CuPy MLFMM apply path. Exact-near field payload dtype follows
        `coupling.near_dtype`; absolute coordinates retain float64 until
        subtraction. Sampled-far payloads stay on complex128.
    """

    host_cache = (
        source
        if isinstance(source, CuPyMLFMMHostCacheData)
        else _build_mlfmm_cupy_host_cache(source)
    )
    near_dtype = np.dtype(host_cache.near_dtype)
    if near_dtype not in {np.dtype(np.complex64), np.dtype(np.complex128)}:
        raise ValueError(
            "CuPy MLFMM preparation supports only complex64/complex128 near dtypes. "
            f"Got {near_dtype!r}."
        )
    sampled = host_cache.hierarchy
    stage = select_mlfmm_stage(sampled.leaf_level)
    if stage == "direct" or stage != host_cache.stage:
        raise ValueError("MLFMM stage must match the sampled leaf depth.")
    if sampled.source_order != host_cache.lmax:
        raise ValueError("MLFMM sampled source order must match the coupling order.")

    partition_data = _partition_from_host_cache(host_cache)
    cupy, _ = import_cupy()
    near_pairs = _upload_exact_near_pair_data_from_host_cache(
        host_cache, partition=partition_data, cupy=cupy
    )
    return CuPyMLFMMPreparedData(
        near_pairs=near_pairs,
        hierarchy=_upload_sampled_hierarchy(sampled, partition_data, k=host_cache.k, cupy=cupy),
    )


__all__ = [
    "CuPyLeafApplyGroupData",
    "CuPyMLFMMCouplingOperator",
    "CuPyMLFMMHostCacheData",
    "CuPyMLFMMHostCachePolicy",
    "CuPyMLFMMLevelData",
    "CuPyMLFMMNearPairData",
    "CuPyMLFMMPartitionData",
    "CuPyMLFMMPreparedData",
    "CuPyMLFMMSampledData",
    "CuPyMLFMMTransferData",
    "build_mlfmm_cupy_host_cache",
    "prepare_mlfmm_cupy_coupling",
    "prepare_mlfmm_cupy_data",
]
