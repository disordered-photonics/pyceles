"""CuPy periodic coupling operator for rectangular two-dimensional lattices."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from pyceles._cupy_memory import (
    CuPyAllocatorSnapshot,
    cupy_allocation_fits_guarded_device,
    cupy_allocator_snapshot,
    cupy_guarded_available_bytes,
)
from pyceles._optional import asnumpy, coerce_array, import_cupy, is_cupy_array
from pyceles.core.indexing import n_modes
from pyceles.core.periodic import PeriodicSpec
from pyceles.core.periodic.ewald import (
    ewald_self_correction,
    resolve_ewald_eta,
    resolve_ewald_shell_counts,
)
from pyceles.core.periodic.ewald_cupy import (
    CupyEwaldShellWorkspace,
    ewald_structural_sums_2d_fixed_cupy,
)
from pyceles.core.periodic.rayleigh import (
    RAYLEIGH_TRANSIENT_WORKSPACE_BYTES,
    RayleighNearCacheEstimate,
    RayleighPlan,
    _long_lived_scan_mode_indices,
    near_pair_csr,
    prepare_rayleigh_plan,
    rayleigh_near_cache_estimate,
    rayleigh_near_pair_counts,
    resolve_rayleigh_mode_chunk_size,
)
from pyceles.core.periodic.rayleigh_cupy import (
    _scan_far_indexed_cupy,
    apply_sparse_near_adjoint_cupy,
    apply_sparse_near_coupling_cupy,
    scan_far_cupy,
)
from pyceles.core.periodic.scalar import structural_sum_m_normalization
from pyceles.core.periodic.structural import (
    StructuralProjection,
    _single_structural_block,
    pack_structural_channels,
    sparse_translation_contraction,
    structural_channel_indices,
    transpose_sparse_translation_contraction,
)
from pyceles.core.periodic.types import snapshot_periodic_geometry
from pyceles.core.radial import passive_wavenumber

from .base import SourceBlockBatch

Array = np.ndarray


@dataclass(frozen=True)
class RayleighNearCacheMemoryPlan:
    """Resolved device-resident near-cache budget under one guarded GPU limit."""

    estimate: RayleighNearCacheEstimate
    device_limit_bytes: int
    pool_used_bytes: int
    available_device_bytes: int
    remaining_rayleigh_device_bytes: int
    transient_reserve_bytes: int
    required_device_bytes: int


def _resolve_rayleigh_near_cache_memory_plan(
    *,
    estimate: RayleighNearCacheEstimate,
    snapshot: CuPyAllocatorSnapshot,
    remaining_rayleigh_device_bytes: int,
    transient_reserve_bytes: int = RAYLEIGH_TRANSIENT_WORKSPACE_BYTES,
) -> RayleighNearCacheMemoryPlan:
    """Require the repeated-apply near cache to remain resident on the GPU.

    CuPy execution deliberately does not turn an oversized hot cache into an
    implicit host-staged operator.  That would preserve correctness while
    silently changing every Krylov matvec into a PCIe-streaming workload.
    """
    remaining = max(0, int(remaining_rayleigh_device_bytes))
    reserve = max(0, int(transient_reserve_bytes))
    cache_bytes = int(estimate.structural_bytes)
    required_device = remaining + reserve + cache_bytes
    available = cupy_guarded_available_bytes(snapshot)
    if not cupy_allocation_fits_guarded_device(
        snapshot,
        total_required_bytes=required_device,
        largest_allocation_bytes=cache_bytes,
    ):
        raise MemoryError(
            "The periodic Rayleigh exact-near cache requires "
            f"{cache_bytes / float(1024**3):.2f} GiB of persistent device storage "
            f"({required_device / float(1024**3):.2f} GiB including remaining "
            "Rayleigh state and bounded workspace), but it does not fit inside "
            f"the guarded CuPy device-memory budget ({available / float(1024**3):.2f} GiB "
            "currently available). Pyceles does not automatically spill this "
            "per-matvec cache to host memory. Reduce the problem/cache size, use "
            "a smaller compute dtype when appropriate, or use a larger GPU."
        )
    return RayleighNearCacheMemoryPlan(
        estimate=estimate,
        device_limit_bytes=int(snapshot.effective_device_limit_bytes),
        pool_used_bytes=int(snapshot.pool_used_bytes),
        available_device_bytes=int(available),
        remaining_rayleigh_device_bytes=remaining,
        transient_reserve_bytes=reserve,
        required_device_bytes=required_device,
    )


@dataclass
class CuPyPeriodicCouplingOperator:
    """GPU-backed Bloch-reduced periodic coupling descriptor.

    Exact Ewald uses fixed shell counts resolved once from the periodic options
    and remains source-batched when dense block caching is disabled. Hybrid
    Rayleigh coupling keeps both the reciprocal scan and its compact exact-near
    repeated-apply cache on device under the guarded memory plan.
    ``dtype`` controls device storage and output, while ``accum_dtype`` is the
    requested precision budget for the Rayleigh scan recurrence. The c64/c128
    policy selectively widens only physically long-lived reciprocal modes.
    """

    lmax: int
    k: complex
    positions: Array
    ab5: Array
    periodic: PeriodicSpec
    k_parallel: Array
    dtype: np.dtype
    accum_dtype: np.dtype | None = None
    cache_blocks: bool = False
    circumscribing_radii: Array | None = None
    cache_structural_sums: bool = False
    _ewald_structural_cache_gpu: Any | None = field(default=None, init=False, repr=False)
    _positions_gpu: Any | None = field(default=None, init=False, repr=False)
    _workspace: CupyEwaldShellWorkspace | None = field(default=None, init=False, repr=False)
    _resolved_ewald_eta: float | None = field(default=None, init=False, repr=False)
    _resolved_shell_counts: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _z_coordinate_scale: float | None = field(default=None, init=False, repr=False)
    _projection_gpu: StructuralProjection | None = field(default=None, init=False, repr=False)
    _block_projection_gpu: StructuralProjection | None = field(default=None, init=False, repr=False)
    _self_correction_gpu: Any | None = field(default=None, init=False, repr=False)
    _dense_w_cache_gpu: Any | None = field(default=None, init=False, repr=False)
    _rayleigh_plan_cache: RayleighPlan | None = field(default=None, init=False, repr=False)
    _rayleigh_arrays_gpu: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _rayleigh_scan_chunk_size: int | None = field(default=None, init=False, repr=False)
    _near_indptr: Array | None = field(default=None, init=False, repr=False)
    _near_destinations: Array | None = field(default=None, init=False, repr=False)
    _near_sources: Array | None = field(default=None, init=False, repr=False)
    _near_owner_metadata_cache: dict[str, tuple[Array, Array, Array]] = field(
        default_factory=dict, init=False, repr=False
    )
    _near_structural_sums_gpu: Any | None = field(default=None, init=False, repr=False)
    _near_cache_memory_plan: RayleighNearCacheMemoryPlan | None = field(
        default=None, init=False, repr=False
    )
    _self_block_gpu: Any | None = field(default=None, init=False, repr=False)
    _near_sparse_contraction_gpu: tuple[Any, Any, Any, Any] | None = field(
        default=None, init=False, repr=False
    )
    _near_sparse_adjoint_contraction_gpu: tuple[Any, Any, Any, Any] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.k = passive_wavenumber(self.k)
        self.positions, self.k_parallel, self.circumscribing_radii = snapshot_periodic_geometry(
            self.positions, self.k_parallel, self.circumscribing_radii
        )
        self.dtype = np.dtype(self.dtype)
        self.accum_dtype = self.dtype if self.accum_dtype is None else np.dtype(self.accum_dtype)
        if self.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise TypeError(
                "CuPy periodic coupling supports only complex64 and complex128. "
                f"Got {self.dtype!r}."
            )
        if self.accum_dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise TypeError(
                "CuPy periodic coupling accumulation requires complex64 or complex128. "
                f"Got {self.accum_dtype!r}."
            )
        if self.accum_dtype.itemsize < self.dtype.itemsize:
            raise ValueError(
                "CuPy periodic coupling accumulation dtype cannot be narrower than the "
                f"operator dtype ({self.dtype.name}); got {self.accum_dtype.name}."
            )
        if self.periodic.options.method not in {"ewald", "rayleigh"}:
            raise NotImplementedError(
                "CuPy periodic coupling supports periodic methods 'ewald' and 'rayleigh'."
            )
        if self.cache_structural_sums and (
            self.cache_blocks or self.periodic.options.method != "ewald"
        ):
            raise ValueError(
                "Structural caching is exclusive to standalone Ewald without dense block caching."
            )
        if self.periodic.options.method == "rayleigh" and self.cache_blocks:
            raise ValueError(
                "`cache_translation_blocks=True` is incompatible with periodic "
                "method='rayleigh'; the hybrid operator already caches only sparse near data."
            )

    @property
    def n_particles(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_modes(self) -> int:
        return n_modes(int(self.lmax))

    def _cupy(self) -> Any:
        cupy, _ = import_cupy()
        return cupy

    def _positions_device(self) -> Any:
        cp = self._cupy()
        if self._positions_gpu is None:
            self._positions_gpu = cp.asarray(
                np.asarray(self.positions, dtype=np.float64).reshape(-1, 3),
                dtype=cp.float64,
            )
        return self._positions_gpu

    def _ewald_eta(self) -> float:
        eta = self.periodic.options.eta
        if eta is not None:
            return float(eta)
        if self._resolved_ewald_eta is None:
            rayleigh_z_cut = (
                self._rayleigh_plan().z_cut if self.periodic.options.method == "rayleigh" else None
            )
            self._resolved_ewald_eta = resolve_ewald_eta(
                periodic=self.periodic,
                k=self.k,
                k_parallel=np.asarray(self.k_parallel, dtype=float).reshape(2),
                positions=np.asarray(self.positions, dtype=float).reshape(-1, 3),
                lmax=int(self.lmax),
                max_vertical_offset=rayleigh_z_cut,
            )
        return float(self._resolved_ewald_eta)

    def _shell_counts(self) -> tuple[int, int]:
        if self._resolved_shell_counts is None:
            rayleigh_z_cut = (
                self._rayleigh_plan().z_cut if self.periodic.options.method == "rayleigh" else None
            )
            counts = resolve_ewald_shell_counts(
                periodic=self.periodic,
                k=self.k,
                k_parallel=np.asarray(self.k_parallel, dtype=float).reshape(2),
                positions=np.asarray(self.positions, dtype=float).reshape(-1, 3),
                lmax=int(self.lmax),
                eta=self._ewald_eta(),
                max_vertical_offset=rayleigh_z_cut,
            )
            self._resolved_shell_counts = (int(counts.real_shells), int(counts.reciprocal_shells))
        return self._resolved_shell_counts

    def _workspace_device(self) -> CupyEwaldShellWorkspace:
        if self._workspace is None:
            self._workspace = CupyEwaldShellWorkspace(
                cupy=self._cupy(),
                lattice=self.periodic.lattice,
                k=self.k,
                k_parallel=np.asarray(self.k_parallel, dtype=np.float64).reshape(2),
                eta=self._ewald_eta(),
            )
        return self._workspace

    def _structural_projection_device(self, *, block_layout: bool = False) -> StructuralProjection:
        prepared = self._block_projection_gpu if block_layout else self._projection_gpu
        if prepared is None:
            prepared = StructuralProjection.build(
                lmax=self.lmax,
                ab5=self.ab5,
                dtype=self.dtype,
                block_layout=block_layout,
                xp=self._cupy(),
                sparse_factory=import_module("cupyx.scipy.sparse").csr_matrix,
            )
            if block_layout:
                self._block_projection_gpu = prepared
            else:
                self._projection_gpu = prepared
        return prepared

    def _z_coordinate_scale_value(self) -> float:
        if self._z_coordinate_scale is None:
            positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)
            self._z_coordinate_scale = float(np.max(np.abs(positions[:, 2]), initial=0.0))
        return float(self._z_coordinate_scale)

    def _self_correction_device(self) -> Any:
        cp = self._cupy()
        if self._self_correction_gpu is None:
            correction = ewald_self_correction(self.k, self._ewald_eta())
            value = structural_sum_m_normalization(0) * correction
            self._self_correction_gpu = cp.asarray(value, dtype=cp.complex128)
        return self._self_correction_gpu

    def _source_batch_size(self, *, for_dense_assembly: bool = False, nrhs: int = 1) -> int:
        """Bound explicit contraction buffers, including RHS-dependent projection scratch.

        The 256 MiB target is a soft source-batch target, not a bound on the
        shell evaluator's internal temporaries or cuSPARSE/cuBLAS workspace.
        At least one source is evaluated at a time.
        """
        order = 2 * self.lmax
        nv = (order + 1) ** 2
        wide = np.dtype(np.complex128).itemsize
        itemsize = self.dtype.itemsize
        # Wide rectangular table, gathered wide channels and native packed channels.
        bytes_per_source = self.n_particles * (
            (order + 1) * (2 * order + 1) * wide + nv * (wide + itemsize)
        )
        if self._ewald_structural_cache_gpu is not None:
            # Cached channel views are resident. Allow a contraction packing copy.
            bytes_per_source = self.n_particles * nv * itemsize
        if self.cache_blocks or for_dense_assembly:
            bytes_per_source += self.n_particles * self.n_modes**2 * itemsize
            max_sources = 16
        else:
            # Include a possible contiguous transpose/packing copy as well as
            # the projected states used by the forward and transpose actions.
            bytes_per_source += 2 * nv * self.n_modes * nrhs * itemsize
            bytes_per_source += 2 * self.n_modes * nrhs * itemsize
            max_sources = self.n_particles
        return max(
            1, min(self.n_particles, max_sources, (256 * 1024**2) // max(bytes_per_source, 1))
        )

    def _source_batches(
        self, *, for_dense_assembly: bool = False, nrhs: int = 1
    ) -> Iterable[range]:
        batch_size = self._source_batch_size(for_dense_assembly=for_dense_assembly, nrhs=nrhs)
        for start in range(0, self.n_particles, batch_size):
            yield range(start, min(self.n_particles, start + batch_size))

    def _structural_sums_for_pairs(self, relative: Any) -> Any:
        real_count, reciprocal_count = self._shell_counts()
        return ewald_structural_sums_2d_fixed_cupy(
            relative_source_minus_destination=relative.reshape(-1, 3),
            lmax_struct=self.lmax,
            workspace=self._workspace_device(),
            real_shell_count=real_count,
            reciprocal_shell_count=reciprocal_count,
            coordinate_scale=self._z_coordinate_scale_value(),
        )

    def _structural_sums_for_sources(self, sources: range) -> Any:
        cp = self._cupy()
        pos = self._positions_device()
        src = pos[sources.start : sources.stop]
        rel = src[:, None, :] - pos[None, :, :]
        sums = self._structural_sums_for_pairs(rel)
        sums = cp.asarray(sums, dtype=cp.complex128).reshape(
            len(sources),
            self.n_particles,
            2 * int(self.lmax) + 1,
            4 * int(self.lmax) + 1,
        )
        rows = cp.arange(len(sources), dtype=cp.int64)
        sums[rows, rows + sources.start, 0, 2 * self.lmax] += self._self_correction_device()
        return sums

    def _packed_sums_for_sources(self, sources: range, projection: StructuralProjection) -> Any:
        cache = self._ewald_structural_cache_gpu
        if cache is not None:
            return cache[sources.start : sources.stop]
        return projection.pack(self._structural_sums_for_sources(sources))

    def _compute_blocks_for_sources(self, sources: range) -> Any:
        projection = self._structural_projection_device(block_layout=True)
        packed = self._packed_sums_for_sources(sources, projection)
        return projection.blocks(packed)

    def _rayleigh_plan(self) -> RayleighPlan:
        plan = self._rayleigh_plan_cache
        if plan is not None:
            return plan
        plan = prepare_rayleigh_plan(
            lmax=int(self.lmax),
            k=self.k,
            positions=self.positions,
            circumscribing_radii=self.circumscribing_radii,
            periodic=self.periodic,
            k_parallel=self.k_parallel,
            dtype=self.dtype,
        )
        self._rayleigh_plan_cache = plan
        return plan

    def _rayleigh_device_array(self, name: str, value: Any, *, dtype: Any | None = None) -> Any:
        cached = self._rayleigh_arrays_gpu.get(name)
        if cached is not None:
            return cached
        cp = self._cupy()
        out = cp.asarray(value, dtype=dtype)
        self._rayleigh_arrays_gpu[name] = out
        return out

    def _rayleigh_wide_scan_indices_device(
        self,
        *,
        plan: RayleighPlan,
        start: int,
        stop: int,
        chunk_size: int,
    ) -> tuple[Any | None, int]:
        """Return cached wide-scan mode ids for the active RHS chunking only."""

        if np.dtype(self.accum_dtype).itemsize <= self.dtype.itemsize:
            return None, 0
        chunk_i = int(chunk_size)
        if self._rayleigh_scan_chunk_size != chunk_i:
            for key in tuple(self._rayleigh_arrays_gpu):
                if key.startswith("scan_wide_indices_"):
                    self._rayleigh_arrays_gpu.pop(key, None)
            self._rayleigh_scan_chunk_size = chunk_i
        key = f"scan_wide_indices_{int(start)}_{int(stop)}"
        cached = self._rayleigh_arrays_gpu.get(key)
        if cached is None:
            z_span = float(plan.sorted_z[-1] - plan.sorted_z[0]) if plan.sorted_z.size else 0.0
            wide_indices = _long_lived_scan_mode_indices(
                plan.gamma[int(start) : int(stop)],
                z_span=z_span,
                z_cut=float(plan.z_cut),
                storage_dtype=self.dtype,
            )
            cp = self._cupy()
            cached = cp.asarray(wide_indices, dtype=cp.int32)
            self._rayleigh_arrays_gpu[key] = cached
        count = int(cached.size)
        return (cached if count else None), count

    def _reshape_input_device(self, x: Array | object) -> tuple[Any, bool]:
        """Normalize a stacked vector or RHS matrix to ``(N, Nm, nrhs)``."""
        cp = self._cupy()
        arr_raw = coerce_array(x, dtype=self.dtype, prefer_cupy=True)
        expected = self.n_particles * self.n_modes
        if int(arr_raw.ndim) == 1:
            if int(arr_raw.size) != expected:
                raise ValueError(
                    "Input length must match n_particles * n_modes. "
                    f"Got {int(arr_raw.size)} for {expected}."
                )
            return cp.asarray(arr_raw, dtype=self.dtype).reshape(
                self.n_particles, self.n_modes, 1
            ), True
        if int(arr_raw.ndim) == 2:
            if int(arr_raw.shape[0]) != expected:
                raise ValueError(
                    "Input first dimension must match n_particles * n_modes. "
                    f"Got {int(arr_raw.shape[0])} for {expected}."
                )
            return cp.asarray(arr_raw, dtype=self.dtype).reshape(
                self.n_particles, self.n_modes, int(arr_raw.shape[1])
            ), False
        raise ValueError(f"Input must be 1D or 2D. Got shape {tuple(arr_raw.shape)}.")

    def _flatten_rayleigh_output_device(self, values: Any, *, squeezed: bool) -> Any:
        flat = values.reshape(self.n_particles * self.n_modes, int(values.shape[2]))
        return flat[:, 0] if squeezed else flat

    @staticmethod
    def _memory_bounded_batch_size(
        *,
        total: int,
        bytes_per_item: int,
        workspace_bytes: int = RAYLEIGH_TRANSIENT_WORKSPACE_BYTES,
    ) -> int:
        """Return a nonzero batch size within one temporary-memory budget."""
        return max(
            1,
            min(
                int(total),
                int(workspace_bytes) // max(1, int(bytes_per_item)),
            ),
        )

    def _near_pairs(self) -> tuple[Array, Array]:
        """Return flat source-major exact-near destination/source indices."""
        if (
            self._near_indptr is None
            or self._near_destinations is None
            or self._near_sources is None
        ):
            indptr, destinations, sources = near_pair_csr(
                self.positions, self._rayleigh_plan().z_cut
            )
            self._near_indptr = indptr
            self._near_destinations = destinations
            self._near_sources = sources
        return self._near_destinations, self._near_sources

    def _near_owner_metadata(self, *, adjoint: bool) -> tuple[Array, Array, Array]:
        """Return grouped pair order and owners for an atomic-free near apply."""

        key = "adjoint" if adjoint else "forward"
        cached = self._near_owner_metadata_cache.get(key)
        if cached is not None:
            return cached
        destinations, sources = self._near_pairs()
        if adjoint:
            # The source-major CSR already owns the adjoint segments. Keep
            # the identity array required by the existing native kernel.
            assert self._near_indptr is not None
            owner_ptr = self._near_indptr
            pair_order = np.arange(sources.size, dtype=np.int32)
        else:
            pair_order = np.argsort(destinations, kind="stable").astype(np.int32, copy=False)
            counts = np.bincount(
                np.asarray(destinations, dtype=np.int64), minlength=self.n_particles
            )
            owner_ptr = np.empty(self.n_particles + 1, dtype=np.int64)
            owner_ptr[0] = 0
            np.cumsum(counts, out=owner_ptr[1:])
        owners = np.flatnonzero(owner_ptr[1:] != owner_ptr[:-1]).astype(np.int32, copy=False)
        metadata = (owner_ptr, pair_order, owners)
        self._near_owner_metadata_cache[key] = metadata
        return metadata

    def _near_sparse_contraction_device(self) -> tuple[Any, Any, Any, Any]:
        """Return output-mode CSR data for the sparse translation contraction."""
        cached = self._near_sparse_contraction_gpu
        if cached is not None:
            return cached
        cp = self._cupy()
        row_ptr, input_modes, channels, values = sparse_translation_contraction(
            lmax=int(self.lmax),
            ab5=np.asarray(self.ab5),
            dtype=self.dtype,
        )
        cached = (
            cp.asarray(row_ptr),
            cp.asarray(input_modes),
            cp.asarray(channels),
            cp.asarray(values),
        )
        self._near_sparse_contraction_gpu = cached
        return cached

    def _near_sparse_adjoint_contraction_device(self) -> tuple[Any, Any, Any, Any]:
        """Return input-mode CSR data for the exact-near adjoint."""
        cached = self._near_sparse_adjoint_contraction_gpu
        if cached is not None:
            return cached
        cp = self._cupy()
        row_ptr, input_modes, channels, values = sparse_translation_contraction(
            lmax=int(self.lmax), ab5=np.asarray(self.ab5), dtype=self.dtype
        )
        cached = tuple(
            cp.asarray(value)
            for value in transpose_sparse_translation_contraction(
                row_ptr, input_modes, channels, values
            )
        )
        self._near_sparse_adjoint_contraction_gpu = cached
        return cached

    def _release_rayleigh_preparation_state(self) -> None:
        """Release Ewald-only device tables after Rayleigh cache preparation."""
        if self._self_block_gpu is None:
            return
        if self._near_structural_sums_gpu is None:
            return
        # Preserve the sparse contraction used by repeated near applies, then
        # release reciprocal/real Ewald preparation tables.
        self._near_sparse_contraction_device()
        self._workspace = None
        self._block_projection_gpu = None
        self._self_correction_gpu = None

    def _self_block_device(self) -> Any:
        """Return the exact periodic self block shared by every particle."""
        if self._self_block_gpu is not None:
            return self._self_block_gpu
        cp = self._cupy()
        order = 2 * int(self.lmax)
        relative = cp.zeros((1, 3), dtype=cp.float64)
        real_count, reciprocal_count = self._shell_counts()
        structural = ewald_structural_sums_2d_fixed_cupy(
            relative_source_minus_destination=relative,
            lmax_struct=int(self.lmax),
            workspace=self._workspace_device(),
            real_shell_count=int(real_count),
            reciprocal_shell_count=int(reciprocal_count),
            coordinate_scale=self._z_coordinate_scale_value(),
        )
        structural = cp.asarray(structural, dtype=cp.complex128).reshape(
            1, order + 1, 2 * order + 1
        )[0]
        structural[0, order] += self._self_correction_device()
        self._self_block_gpu = _single_structural_block(
            lmax=int(self.lmax), structural_sums=structural, ab5=self.ab5, dtype=self.dtype, xp=cp
        )
        return self._self_block_gpu

    @staticmethod
    def _format_gib(nbytes: int) -> str:
        return f"{float(nbytes) / float(1024**3):.2f} GiB"

    def _remaining_rayleigh_device_bytes(
        self, *, plan: RayleighPlan, estimate: RayleighNearCacheEstimate, near_owners: int
    ) -> int:
        """Estimate persistent Rayleigh arrays not yet uploaded to the device."""
        total = 0

        def pending(name: str, size: int, dtype: Any) -> int:
            if name in self._rayleigh_arrays_gpu:
                return 0
            return int(size) * int(np.dtype(dtype).itemsize)

        if plan.has_far_particle_pairs:
            total += pending("sort_order", plan.sort_order.size, np.int32)
            total += pending("inverse_order", plan.inverse_order.size, np.int32)
            total += pending("sorted_z", plan.sorted_z.size, np.float64)
            total += pending("gamma", plan.gamma.size, np.complex128)
            total += pending("sorted_xy_phase", plan.sorted_xy_phase.size, self.dtype)
            total += pending("source_tables", plan.source_tables.size, self.dtype)
            total += pending("destination_tables", plan.destination_tables.size, self.dtype)
            total += pending("weights", plan.weights.size, self.dtype)

        if estimate.pair_count:
            total += pending("near_sources", estimate.pair_count, np.int32)
            total += pending("near_destinations", estimate.pair_count, np.int32)
            for prefix in ("near_forward", "near_adjoint"):
                total += pending(f"{prefix}_owner_ptr", self.n_particles + 1, np.int64)
                total += pending(f"{prefix}_pair_order", estimate.pair_count, np.int32)
                total += pending(f"{prefix}_owners", near_owners, np.int32)
            total += pending("near_structural_degrees", estimate.structural_channels, np.int32)
            total += pending("near_structural_orders", estimate.structural_channels, np.int32)
            if self._positions_gpu is None:
                total += self.n_particles * 3 * int(np.dtype(np.float64).itemsize)
        return int(total)

    def _near_cache_plan(self) -> RayleighNearCacheMemoryPlan:
        plan = self._near_cache_memory_plan
        if plan is not None:
            return plan
        cp = self._cupy()
        rayleigh_plan = self._rayleigh_plan()
        pair_count, near_owners = rayleigh_near_pair_counts(rayleigh_plan)
        # Materialize the compact contraction metadata before taking the pool
        # snapshot, so its actual allocation is included without estimating a
        # dense tensor that the repeated-apply path no longer stores.
        self._near_sparse_contraction_device()
        estimate = rayleigh_near_cache_estimate(
            pair_count=pair_count,
            lmax=int(self.lmax),
            dtype=self.dtype,
        )
        remaining = self._remaining_rayleigh_device_bytes(
            plan=rayleigh_plan, estimate=estimate, near_owners=near_owners
        )
        snapshot = cupy_allocator_snapshot(
            cp,
            apply_pool_limit=True,
        )
        if (
            int(estimate.structural_bytes) > int(snapshot.guaranteed_fresh_allocation_bytes)
            and int(snapshot.pool_free_bytes) > 0
        ):
            snapshot = cupy_allocator_snapshot(
                cp,
                apply_pool_limit=True,
                required_fresh_allocation_bytes=int(estimate.structural_bytes),
            )
        plan = _resolve_rayleigh_near_cache_memory_plan(
            estimate=estimate,
            snapshot=snapshot,
            remaining_rayleigh_device_bytes=remaining,
        )
        self._near_cache_memory_plan = plan
        return plan

    def _populate_near_structural_sums_device(self, *, show_progress: bool = False) -> None:
        if self._near_structural_sums_gpu is not None:
            return
        cp = self._cupy()
        memory_plan = self._near_cache_plan()
        destinations, sources = self._near_pairs()
        order = 2 * int(self.lmax)
        degrees, orders = structural_channel_indices(2 * int(self.lmax))
        total = int(destinations.size)
        try:
            sums_gpu = cp.empty((total, degrees.size), dtype=self.dtype)
        except cp.cuda.memory.OutOfMemoryError as exc:
            raise MemoryError(
                "The periodic Rayleigh exact-near cache passed the guarded memory "
                "preflight but its device allocation still failed. Free other GPU "
                "allocations and retry; pyceles does not silently fall back to a "
                "host-staged repeated-apply cache."
            ) from exc
        if total == 0:
            self._near_structural_sums_gpu = sums_gpu
            return

        src_gpu = self._rayleigh_device_array("near_sources", sources, dtype=cp.int32)
        dst_gpu = self._rayleigh_device_array("near_destinations", destinations, dtype=cp.int32)
        degree_gpu = self._rayleigh_device_array("near_structural_degrees", degrees, dtype=cp.int32)
        order_gpu = self._rayleigh_device_array("near_structural_orders", orders, dtype=cp.int32)
        pos = self._positions_device()
        structural_width = (order + 1) * (2 * order + 1)
        bytes_per_pair = structural_width * np.dtype(np.complex128).itemsize + int(
            degrees.size
        ) * int(self.dtype.itemsize)
        pair_batch = self._memory_bounded_batch_size(
            total=total,
            bytes_per_item=bytes_per_pair,
        )
        batches: Iterable[tuple[int, int]] = (
            (start, min(total, start + pair_batch)) for start in range(0, total, pair_batch)
        )
        if show_progress:
            batches = tqdm(
                batches,
                total=(total + pair_batch - 1) // pair_batch,
                desc=(
                    "Build periodic near Ewald cache "
                    f"(GPU, {self._format_gib(memory_plan.estimate.structural_bytes)})"
                ),
            )
        for start, stop in batches:
            src = src_gpu[start:stop]
            dst = dst_gpu[start:stop]
            rel = pos[src] - pos[dst]
            local = self._structural_sums_for_pairs(rel)
            local = cp.asarray(local, dtype=cp.complex128).reshape(
                stop - start, order + 1, 2 * order + 1
            )
            compact = pack_structural_channels(
                local, degree_gpu, order_gpu, dtype=self.dtype, xp=cp
            )
            sums_gpu[start:stop] = compact
            del rel, local, compact
        self._near_structural_sums_gpu = sums_gpu

    def _apply_rayleigh_far_adjoint_reshaped_gpu(self, arr: Any) -> Any:
        """Apply the Hermitian adjoint of the stored reciprocal Rayleigh field."""
        cp = self._cupy()
        plan = self._rayleigh_plan()
        if not plan.has_far_particle_pairs:
            return cp.zeros(arr.shape, dtype=arr.dtype)
        order = self._rayleigh_device_array("sort_order", plan.sort_order, dtype=cp.int32)
        inverse = self._rayleigh_device_array("inverse_order", plan.inverse_order, dtype=cp.int32)
        z = self._rayleigh_device_array("sorted_z", plan.sorted_z, dtype=cp.float64)
        gamma_all = self._rayleigh_device_array("gamma", plan.gamma, dtype=cp.complex128)
        phase_all = self._rayleigh_device_array(
            "sorted_xy_phase", plan.sorted_xy_phase, dtype=self.dtype
        )
        source_tables = self._rayleigh_device_array(
            "source_tables", plan.source_tables, dtype=self.dtype
        )
        destination_tables = self._rayleigh_device_array(
            "destination_tables", plan.destination_tables, dtype=self.dtype
        )
        weights = self._rayleigh_device_array("weights", plan.weights, dtype=self.dtype)
        arr_sorted = arr[order]
        y_sorted = cp.zeros_like(arr_sorted)
        accum_dtype = np.dtype(self.accum_dtype)
        chunk = resolve_rayleigh_mode_chunk_size(
            n_modes_reciprocal=plan.n_modes_reciprocal,
            n_particles=int(arr.shape[0]),
            n_rhs=int(arr.shape[2]),
            dtype=self.dtype,
        )
        for start in range(0, plan.n_modes_reciprocal, chunk):
            stop = min(plan.n_modes_reciprocal, start + chunk)
            phase = phase_all[:, start:stop]
            gamma_adjoint = -cp.conjugate(gamma_all[start:stop])
            wide_indices_gpu, wide_count = self._rayleigh_wide_scan_indices_device(
                plan=plan, start=start, stop=stop, chunk_size=chunk
            )
            for direction, upward in ((0, True), (1, False)):
                source = cp.einsum(
                    "qpm,amr->aqpr",
                    cp.conjugate(destination_tables[direction, start:stop]),
                    arr_sorted,
                    optimize=True,
                )
                source *= cp.conjugate(phase)[:, :, None, None]
                source *= cp.conjugate(weights[start:stop])[None, :, None, None]
                if wide_count == int(stop - start) and wide_count:
                    incoming = scan_far_cupy(
                        source_amplitudes=source,
                        z=z,
                        gamma=gamma_adjoint,
                        z_cut=float(plan.z_cut),
                        upward=not upward,
                        cupy=cp,
                        accumulation_dtype=accum_dtype,
                    )
                else:
                    incoming = scan_far_cupy(
                        source_amplitudes=source,
                        z=z,
                        gamma=gamma_adjoint,
                        z_cut=float(plan.z_cut),
                        upward=not upward,
                        cupy=cp,
                    )
                    if wide_indices_gpu is not None:
                        _scan_far_indexed_cupy(
                            source_amplitudes=source,
                            z=z,
                            gamma=gamma_adjoint,
                            z_cut=float(plan.z_cut),
                            upward=not upward,
                            q_indices=wide_indices_gpu,
                            output=incoming,
                            cupy=cp,
                            accumulation_dtype=accum_dtype,
                        )
                del source
                y_sorted += cp.einsum(
                    "qpm,aqpr,aq->amr",
                    cp.conjugate(source_tables[direction, start:stop]),
                    incoming,
                    phase,
                    optimize=True,
                )
                del incoming
        return y_sorted[inverse]

    def _apply_rayleigh_far_reshaped_gpu(self, arr: Any) -> Any:
        """Apply the reciprocal field for particle pairs outside the exact band."""
        cp = self._cupy()
        plan = self._rayleigh_plan()
        if not plan.has_far_particle_pairs:
            return cp.zeros(arr.shape, dtype=arr.dtype)
        order = self._rayleigh_device_array("sort_order", plan.sort_order, dtype=cp.int32)
        inverse = self._rayleigh_device_array("inverse_order", plan.inverse_order, dtype=cp.int32)
        z = self._rayleigh_device_array("sorted_z", plan.sorted_z, dtype=cp.float64)
        gamma_all = self._rayleigh_device_array("gamma", plan.gamma, dtype=cp.complex128)
        phase_all = self._rayleigh_device_array(
            "sorted_xy_phase", plan.sorted_xy_phase, dtype=self.dtype
        )
        source_tables = self._rayleigh_device_array(
            "source_tables", plan.source_tables, dtype=self.dtype
        )
        destination_tables = self._rayleigh_device_array(
            "destination_tables", plan.destination_tables, dtype=self.dtype
        )
        weights = self._rayleigh_device_array("weights", plan.weights, dtype=self.dtype)
        arr_sorted = arr[order]
        y_sorted = cp.zeros_like(arr_sorted)
        accum_dtype = np.dtype(self.accum_dtype)
        chunk = resolve_rayleigh_mode_chunk_size(
            n_modes_reciprocal=plan.n_modes_reciprocal,
            n_particles=int(arr.shape[0]),
            n_rhs=int(arr.shape[2]),
            dtype=self.dtype,
        )
        for start in range(0, plan.n_modes_reciprocal, chunk):
            stop = min(plan.n_modes_reciprocal, start + chunk)
            phase = phase_all[:, start:stop]
            gamma = gamma_all[start:stop]
            wide_indices_gpu, wide_count = self._rayleigh_wide_scan_indices_device(
                plan=plan, start=start, stop=stop, chunk_size=chunk
            )
            for direction, upward in ((0, True), (1, False)):
                source = cp.einsum(
                    "qpm,amr->aqpr",
                    source_tables[direction, start:stop],
                    arr_sorted,
                    optimize=True,
                )
                source *= cp.conjugate(phase)[:, :, None, None]
                if wide_count == int(stop - start) and wide_count:
                    incoming = scan_far_cupy(
                        source_amplitudes=source,
                        z=z,
                        gamma=gamma,
                        z_cut=float(plan.z_cut),
                        upward=upward,
                        cupy=cp,
                        accumulation_dtype=accum_dtype,
                    )
                else:
                    incoming = scan_far_cupy(
                        source_amplitudes=source,
                        z=z,
                        gamma=gamma,
                        z_cut=float(plan.z_cut),
                        upward=upward,
                        cupy=cp,
                    )
                    if wide_indices_gpu is not None:
                        _scan_far_indexed_cupy(
                            source_amplitudes=source,
                            z=z,
                            gamma=gamma,
                            z_cut=float(plan.z_cut),
                            upward=upward,
                            q_indices=wide_indices_gpu,
                            output=incoming,
                            cupy=cp,
                            accumulation_dtype=accum_dtype,
                        )
                del source
                y_sorted += cp.einsum(
                    "qpm,aqpr,aq,q->amr",
                    destination_tables[direction, start:stop],
                    incoming,
                    phase,
                    weights[start:stop],
                    optimize=True,
                )
                del incoming
        return y_sorted[inverse]

    def _apply_rayleigh_gpu(self, x: Array | object) -> Any:
        cp = self._cupy()
        arr, squeezed = self._reshape_input_device(x)
        if arr.shape[-1] == 0:
            return self._flatten_rayleigh_output_device(cp.empty_like(arr), squeezed=squeezed)
        y = self._apply_rayleigh_far_reshaped_gpu(arr)
        y += cp.einsum("ij,ajr->air", self._self_block_device(), arr, optimize=True)

        self._populate_near_structural_sums_device(show_progress=False)
        self._release_rayleigh_preparation_state()
        sums_gpu = self._near_structural_sums_gpu
        if sums_gpu is None:
            raise RuntimeError("Periodic near Ewald cache population failed.")
        destinations, sources = self._near_pairs()
        total = int(destinations.size)
        if total:
            src_gpu = self._rayleigh_device_array("near_sources", sources, dtype=cp.int32)
            dst_gpu = self._rayleigh_device_array("near_destinations", destinations, dtype=cp.int32)
            owner_ptr, pair_order, owners = self._near_owner_metadata(adjoint=False)
            owner_ptr_gpu = self._rayleigh_device_array(
                "near_forward_owner_ptr", owner_ptr, dtype=cp.int64
            )
            pair_order_gpu = self._rayleigh_device_array(
                "near_forward_pair_order", pair_order, dtype=cp.int32
            )
            owners_gpu = self._rayleigh_device_array("near_forward_owners", owners, dtype=cp.int32)
            row_ptr, input_modes, structural_channels, contraction_values = (
                self._near_sparse_contraction_device()
            )
            apply_sparse_near_coupling_cupy(
                target=y,
                structural=sums_gpu,
                coefficients=arr,
                sources=src_gpu,
                destinations=dst_gpu,
                row_ptr=row_ptr,
                input_modes=input_modes,
                structural_channels=structural_channels,
                values=contraction_values,
                cupy=cp,
                owner_ptr=owner_ptr_gpu,
                pair_order=pair_order_gpu,
                owners=owners_gpu,
            )

        flat = y.reshape(self.n_particles * self.n_modes, int(arr.shape[2]))
        return flat[:, 0] if squeezed else flat

    def _apply_rayleigh_near_adjoint_reshaped_gpu(
        self, arr: Any, *, target: Any | None = None
    ) -> Any:
        """Apply the exact adjoint of periodic self plus exact-near blocks."""
        cp = self._cupy()
        self_adjoint = self._rayleigh_arrays_gpu.get("self_block_adjoint")
        if self_adjoint is None:
            self_adjoint = cp.ascontiguousarray(cp.conjugate(self._self_block_device().T))
            self._rayleigh_arrays_gpu["self_block_adjoint"] = self_adjoint
        self_contribution = cp.einsum("ij,ajr->air", self_adjoint, arr, optimize=True)
        y = cp.ascontiguousarray(self_contribution) if target is None else target
        if target is not None:
            y += self_contribution

        self._populate_near_structural_sums_device(show_progress=False)
        self._release_rayleigh_preparation_state()
        sums_gpu = self._near_structural_sums_gpu
        if sums_gpu is None:
            raise RuntimeError("Periodic near Ewald cache population failed.")
        destinations, sources = self._near_pairs()
        total = int(destinations.size)
        if total:
            src_gpu = self._rayleigh_device_array("near_sources", sources, dtype=cp.int32)
            dst_gpu = self._rayleigh_device_array("near_destinations", destinations, dtype=cp.int32)
            owner_ptr, pair_order, owners = self._near_owner_metadata(adjoint=True)
            owner_ptr_gpu = self._rayleigh_device_array(
                "near_adjoint_owner_ptr", owner_ptr, dtype=cp.int64
            )
            pair_order_gpu = self._rayleigh_device_array(
                "near_adjoint_pair_order", pair_order, dtype=cp.int32
            )
            owners_gpu = self._rayleigh_device_array("near_adjoint_owners", owners, dtype=cp.int32)
            row_ptr, input_modes, structural_channels, contraction_values = (
                self._near_sparse_adjoint_contraction_device()
            )
            apply_sparse_near_adjoint_cupy(
                target=y,
                structural=sums_gpu,
                coefficients=arr,
                input_particles=dst_gpu,
                output_particles=src_gpu,
                row_ptr=row_ptr,
                input_modes=input_modes,
                structural_channels=structural_channels,
                values=contraction_values,
                cupy=cp,
                owner_ptr=owner_ptr_gpu,
                pair_order=pair_order_gpu,
                owners=owners_gpu,
            )
        return y

    def _dense_blocks_for_sources(self, sources: range) -> Any:
        """Recover source-major blocks from the flattened dense cache."""
        matrix = self._dense_w_cache_gpu
        if matrix is None:
            raise RuntimeError("Periodic dense block cache has not been populated.")
        nm = int(self.n_modes)
        columns = matrix[:, sources.start * nm : sources.stop * nm]
        return columns.reshape(self.n_particles, nm, len(sources), nm).transpose(2, 0, 1, 3)

    def _populate_structural_cache_device(self, *, show_progress: bool) -> None:
        if self._ewald_structural_cache_gpu is not None:
            return
        cp = self._cupy()
        projection = self._structural_projection_device()
        ns, nv = self.n_particles, (2 * self.lmax + 1) ** 2
        cache_bytes = ns * ns * nv * self.dtype.itemsize
        reserve = 256 * 1024**2
        snapshot = cupy_allocator_snapshot(
            cp, apply_pool_limit=True, required_fresh_allocation_bytes=cache_bytes
        )
        if not cupy_allocation_fits_guarded_device(
            snapshot,
            total_required_bytes=cache_bytes + reserve,
            largest_allocation_bytes=cache_bytes,
        ):
            raise MemoryError(
                "Periodic Ewald structural cache does not fit the guarded device budget including fill reserve."
            )
        try:
            cache = cp.empty((ns, ns, nv), dtype=self.dtype)
        except cp.cuda.memory.OutOfMemoryError as exc:
            raise MemoryError("Periodic Ewald structural cache allocation failed.") from exc
        batches = self._source_batches()
        progress = (
            tqdm(total=ns, desc="Populate periodic structural cache (CuPy)")
            if show_progress
            else None
        )
        try:
            for sources in batches:
                packed = self._packed_sums_for_sources(sources, projection)
                cache[sources.start : sources.stop] = packed
                del packed
                if progress is not None:
                    progress.update(len(sources))
        finally:
            self._workspace = None
            self._self_correction_gpu = None
            if progress is not None:
                progress.close()
        self._ewald_structural_cache_gpu = cache

    def populate(self, *, show_progress: bool = False) -> None:
        """Prepare the cache selected by the periodic coupling policy.

        Rayleigh caches exact-near structural channels for pairs in its
        vertical band. Dense Ewald caches one contiguous device matrix
        ``W[destination_mode, source_mode]`` for BLAS actions. Compact Ewald
        retains source-major structural channels and contracts them during
        each action. Both Ewald caches include all directed particle pairs.
        """
        if self.periodic.options.method == "rayleigh":
            plan = self._rayleigh_plan()
            if show_progress:
                tqdm.write(
                    "[Rayleigh] plan "
                    f"reciprocal_orders={plan.n_modes_reciprocal} "
                    f"z_cut={plan.z_cut:.6g}"
                )
            self._self_block_device()
            self._populate_near_structural_sums_device(show_progress=show_progress)
            self._release_rayleigh_preparation_state()
            return
        if self.cache_structural_sums:
            self._populate_structural_cache_device(show_progress=show_progress)
            return
        if not self.cache_blocks or self._dense_w_cache_gpu is not None:
            return
        cp = self._cupy()
        nm = int(self.n_modes)
        n = int(self.n_particles * nm)
        matrix_bytes = int(n) * int(n) * int(self.dtype.itemsize)
        # Dense cached Ewald is an explicit speed-for-memory choice.  It must
        # remain a true device-resident cache: do not let WDDM/shared memory
        # turn the requested GPU matrix into a host-backed workload.  The fill
        # path also needs bounded source-batch scratch, but that reserve is not
        # one contiguous allocation with the matrix itself.
        transient_reserve_bytes = 256 * 1024**2
        snapshot = cupy_allocator_snapshot(
            cp,
            apply_pool_limit=True,
            required_fresh_allocation_bytes=matrix_bytes,
        )
        required_bytes = matrix_bytes + transient_reserve_bytes
        if not cupy_allocation_fits_guarded_device(
            snapshot,
            total_required_bytes=required_bytes,
            largest_allocation_bytes=matrix_bytes,
        ):
            available_bytes = cupy_guarded_available_bytes(snapshot)
            raise MemoryError(
                "The periodic Ewald dense W cache requires "
                f"{matrix_bytes / float(1024**3):.2f} GiB of persistent device storage "
                f"plus a {transient_reserve_bytes / float(1024**2):.0f} MiB fill reserve "
                f"({required_bytes / float(1024**3):.2f} GiB total), but only "
                f"{available_bytes / float(1024**3):.2f} GiB fit inside the guarded "
                "CuPy device-memory budget. Disable cache_translation_blocks for "
                "bounded-memory Ewald or use the hybrid Rayleigh operator."
            )
        try:
            matrix = cp.empty((n, n), dtype=self.dtype, order="C")
        except cp.cuda.memory.OutOfMemoryError as exc:
            raise MemoryError(
                "The periodic Ewald dense W cache passed the guarded memory preflight "
                "but its contiguous device allocation still failed. Free other GPU "
                "allocations and retry, or disable cache_translation_blocks."
            ) from exc
        progress = (
            tqdm(total=self.n_particles, desc="Populate periodic W cache (CuPy)")
            if show_progress
            else None
        )
        matrix_blocks = matrix.reshape(self.n_particles, nm, self.n_particles, nm).transpose(
            2, 0, 1, 3
        )
        try:
            for sources in self._source_batches():
                blocks = self._compute_blocks_for_sources(sources)
                matrix_blocks[sources.start : sources.stop] = blocks
                del blocks
                if progress is not None:
                    progress.update(len(sources))
        finally:
            self._block_projection_gpu = None
            self._workspace = None
            self._self_correction_gpu = None
            if progress is not None:
                progress.close()
        self._dense_w_cache_gpu = matrix

    def iter_source_block_batches(
        self, *, show_progress: bool = False, for_dense_assembly: bool = False
    ) -> Generator[SourceBlockBatch, None, None]:
        """Yield cached or ephemeral source-major blocks for dense assembly."""
        if self.cache_structural_sums:
            self.populate(show_progress=show_progress)
        batches: Iterable[range] = self._source_batches(for_dense_assembly=True)
        if show_progress:
            batch_size = self._source_batch_size(for_dense_assembly=True)
            batches = tqdm(
                batches,
                total=(self.n_particles + batch_size - 1) // batch_size,
                desc="Build periodic source blocks (CuPy)",
            )
        try:
            for sources in batches:
                blocks = (
                    self._dense_blocks_for_sources(sources)
                    if self._dense_w_cache_gpu is not None
                    else self._compute_blocks_for_sources(sources)
                )
                yield SourceBlockBatch(source_indices=tuple(sources), blocks=blocks)
                # Do not retain the previous ephemeral batch while computing its
                # replacement. Dense-cache views remain owned by the cache itself.
                del blocks
        finally:
            # Block assembly owns this layout only for the duration of the
            # iterator. Repeated structural actions use the channel projection.
            self._block_projection_gpu = None

    def supports_source_block_dense_assembly(self) -> bool:
        """Return whether exact Ewald source blocks match the configured apply."""
        return self.periodic.options.method == "ewald"

    def _apply_gpu(self, x: Array | object) -> Any:
        if self.periodic.options.method == "rayleigh":
            return self._apply_rayleigh_gpu(x)
        cp = self._cupy()
        arr, squeezed = self._reshape_input_device(x)

        if arr.shape[2] == 0 or self.n_particles == 0:
            return self._flatten_rayleigh_output_device(cp.empty_like(arr), squeezed=squeezed)
        if self.cache_blocks:
            self.populate(show_progress=False)
            matrix = self._dense_w_cache_gpu
            if matrix is None:
                raise RuntimeError("Periodic dense block cache population failed.")
            if squeezed:
                return matrix @ arr.reshape(self.n_particles * self.n_modes)
            return matrix @ arr.reshape(self.n_particles * self.n_modes, int(arr.shape[2]))

        return self._apply_structural_ewald_gpu(arr, squeezed=squeezed, adjoint=False)

    def _apply_structural_ewald_gpu(self, arr: Any, *, squeezed: bool, adjoint: bool) -> Any:
        cp = self._cupy()
        y = cp.zeros_like(arr)
        nrhs = int(arr.shape[2])
        if nrhs == 0 or self.n_particles == 0:
            return self._flatten_rayleigh_output_device(y, squeezed=squeezed)
        if self.cache_structural_sums:
            self.populate(show_progress=False)
        projection = self._structural_projection_device()
        states = cp.conjugate(arr) if adjoint else arr
        for sources in self._source_batches(nrhs=nrhs):
            packed = self._packed_sums_for_sources(sources, projection)
            # These batches are contiguous source ranges; no advanced-index copy.
            source_slice = slice(sources.start, sources.stop)
            if adjoint:
                contribution = projection.transpose(packed, states)
                cp.conjugate(contribution, out=contribution)
                y[source_slice] = contribution
                del contribution
            else:
                y += projection.forward(packed, states[source_slice])
            del packed
        return self._flatten_rayleigh_output_device(y, squeezed=squeezed)

    def apply(self, x: Array | object) -> Array | object:
        out = self._apply_gpu(x)
        return out if is_cupy_array(x) else asnumpy(out)

    def _apply_rayleigh_adjoint_gpu(self, x: Array | object) -> Any:
        arr, squeezed = self._reshape_input_device(x)
        if arr.shape[-1] == 0:
            return self._flatten_rayleigh_output_device(
                self._cupy().empty_like(arr), squeezed=squeezed
            )
        y = self._apply_rayleigh_far_adjoint_reshaped_gpu(arr)
        self._apply_rayleigh_near_adjoint_reshaped_gpu(arr, target=y)
        return self._flatten_rayleigh_output_device(y, squeezed=squeezed)

    def _apply_ewald_adjoint_gpu(self, x: Array | object) -> Any:
        """Apply the exact adjoint of the fixed-shell Ewald matvec."""
        cp = self._cupy()
        arr, squeezed = self._reshape_input_device(x)
        if arr.shape[2] == 0 or self.n_particles == 0:
            return self._flatten_rayleigh_output_device(cp.empty_like(arr), squeezed=squeezed)
        if self.cache_blocks:
            self.populate(show_progress=False)
            matrix = self._dense_w_cache_gpu
            if matrix is None:
                raise RuntimeError("Periodic dense block cache population failed.")
            flat = arr.reshape(self.n_particles * self.n_modes, int(arr.shape[2]))
            # W^H x = conj(W.T @ conj(x)); transpose is a view, avoiding a
            # transient conjugated copy of the O(N^2) dense cache.
            result = matrix.T @ cp.conjugate(flat)
            cp.conjugate(result, out=result)
            if squeezed:
                return result[:, 0]
            return result

        return self._apply_structural_ewald_gpu(arr, squeezed=squeezed, adjoint=True)

    def apply_adjoint(self, x: Array | object) -> Array | object:
        """Apply ``W^H`` for the configured periodic discretization."""
        method = self.periodic.options.method
        if method == "rayleigh":
            out = self._apply_rayleigh_adjoint_gpu(x)
        elif method == "ewald":
            out = self._apply_ewald_adjoint_gpu(x)
        else:
            raise NotImplementedError(
                "CuPy periodic coupling adjoints are implemented for methods "
                "'rayleigh' and 'ewald'."
            )
        return out if is_cupy_array(x) else asnumpy(out)


__all__ = ["CuPyPeriodicCouplingOperator"]
