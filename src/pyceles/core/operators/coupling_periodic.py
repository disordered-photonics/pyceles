"""Periodic coupling-operator descriptors."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from tqdm.auto import tqdm

from pyceles._arrays import expose_read_only_view
from pyceles.core.indexing import n_modes, particle_states
from pyceles.core.periodic import PeriodicSpec
from pyceles.core.periodic.directsum import (
    apply_periodic_direct_sum,
    apply_periodic_direct_sum_adjoint,
)
from pyceles.core.periodic.ewald import (
    EwaldShellWorkspace,
    apply_periodic_ewald_sum,
    ewald_self_correction,
    ewald_structural_sums_2d_batch,
    periodic_ewald_blocks_for_source,
    periodic_ewald_sums_for_source,
)
from pyceles.core.periodic.ewald_policy import EwaldPlan, resolve_ewald_plan
from pyceles.core.periodic.rayleigh import (
    RayleighNearCacheEstimate,
    RayleighPlan,
    apply_rayleigh_far_adjoint_numpy,
    apply_rayleigh_far_numpy,
    near_pair_csr,
    prepare_rayleigh_plan,
    rayleigh_near_cache_estimate,
)
from pyceles.core.periodic.scalar import structural_sum_m_normalization
from pyceles.core.periodic.structural import (
    StructuralProjection,
    block_from_structural_sums,
    pack_structural_channels,
    structural_channel_indices,
)
from pyceles.core.periodic.types import snapshot_periodic_geometry
from pyceles.core.radial import passive_wavenumber

from .base import SourceBlockBatch

Array = np.ndarray


@dataclass
class PeriodicCouplingOperator:
    """Bloch-reduced periodic coupling descriptor for rectangular 2D lattices.

    ``dtype`` controls stored coefficients and the public coupling output;
    ``accum_dtype`` controls sensitive Rayleigh scan recurrences. Generic
    Ewald structural sums retain their established complex128 reference
    arithmetic, while the translation contraction and stored blocks use the
    requested operator dtype.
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
    _ewald_structural_cache: Array | None = field(default=None, init=False, repr=False)
    _dense_w_cache: Array | None = field(default=None, init=False, repr=False)
    _ewald_shell_workspace: EwaldShellWorkspace | None = field(default=None, init=False, repr=False)
    _resolved_ewald_plan: EwaldPlan | None = field(default=None, init=False, repr=False)
    _block_projection_cache: StructuralProjection | None = field(
        default=None, init=False, repr=False
    )
    _rayleigh_plan_cache: RayleighPlan | None = field(default=None, init=False, repr=False)
    _near_indptr: Array | None = field(default=None, init=False, repr=False)
    _near_destinations: Array | None = field(default=None, init=False, repr=False)
    _near_structural_sums: Array | None = field(default=None, init=False, repr=False)
    _near_cache_estimate: RayleighNearCacheEstimate | None = field(
        default=None, init=False, repr=False
    )
    _self_block_cache: Array | None = field(default=None, init=False, repr=False)
    _projection_cache: StructuralProjection | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.k = passive_wavenumber(self.k)
        self.positions, self.k_parallel, self.circumscribing_radii = snapshot_periodic_geometry(
            self.positions, self.k_parallel, self.circumscribing_radii
        )
        self.dtype = np.dtype(self.dtype)
        self.accum_dtype = self.dtype if self.accum_dtype is None else np.dtype(self.accum_dtype)
        if self.accum_dtype not in {np.dtype(np.complex64), np.dtype(np.complex128)}:
            raise TypeError(
                "Periodic coupling accumulation requires complex64 or complex128; "
                f"got {self.accum_dtype!r}."
            )
        if self.accum_dtype.itemsize < self.dtype.itemsize:
            raise ValueError(
                "Periodic coupling accumulation dtype cannot be narrower than the "
                f"operator dtype ({self.dtype.name}); got {self.accum_dtype.name}."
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
                "method='rayleigh'; the hybrid operator already caches only its sparse near data."
            )

    @property
    def n_particles(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_modes(self) -> int:
        return n_modes(int(self.lmax))

    def _ewald_plan(self) -> EwaldPlan:
        """Resolve eta and both shell windows once for this operator."""
        if self._resolved_ewald_plan is None:
            rayleigh_z_cut = (
                self._rayleigh_plan().z_cut if self.periodic.options.method == "rayleigh" else None
            )
            self._resolved_ewald_plan = resolve_ewald_plan(
                periodic=self.periodic,
                k=self.k,
                k_parallel=self.k_parallel,
                positions=self.positions,
                structural_order=2 * int(self.lmax),
                max_vertical_offset=rayleigh_z_cut,
            )
        return self._resolved_ewald_plan

    def _block_projection(self) -> StructuralProjection:
        if self._block_projection_cache is None:
            self._block_projection_cache = StructuralProjection.build(
                lmax=self.lmax, ab5=self.ab5, dtype=self.dtype, block_layout=True
            )
        return self._block_projection_cache

    def _workspace(self) -> EwaldShellWorkspace:
        """Return the reusable non-pair Ewald shell workspace for this operator."""
        workspace = self._ewald_shell_workspace
        if workspace is None:
            workspace = EwaldShellWorkspace(
                lattice=self.periodic.lattice,
                k=self.k,
                k_parallel=np.asarray(self.k_parallel, dtype=float).reshape(2),
                eta=self._ewald_plan().eta,
            )
            self._ewald_shell_workspace = workspace
        return workspace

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

    def _near_structure(self) -> tuple[Array, Array]:
        if self._near_indptr is None or self._near_destinations is None:
            indptr, destinations, _sources = near_pair_csr(
                self.positions, self._rayleigh_plan().z_cut
            )
            self._near_indptr = indptr
            self._near_destinations = destinations
            self._near_cache_estimate = rayleigh_near_cache_estimate(
                pair_count=int(destinations.size),
                lmax=int(self.lmax),
                dtype=self.dtype,
            )
        return self._near_indptr, self._near_destinations

    def _projection(self) -> StructuralProjection:
        if self._projection_cache is None:
            self._projection_cache = StructuralProjection.build(
                lmax=self.lmax, ab5=self.ab5, dtype=self.dtype
            )
        return self._projection_cache

    def _release_rayleigh_preparation_state(self) -> None:
        """Drop Ewald-only preparation state once Rayleigh caches are complete."""
        if self._self_block_cache is None or self._near_structural_sums is None:
            return
        # Retain only the sparse projection for repeated exact-near actions.
        self._projection()
        self._ewald_shell_workspace = None
        self._block_projection_cache = None

    def _self_block(self) -> Array:
        """Return the exact periodic self block shared by every particle."""
        block = self._self_block_cache
        if block is not None:
            return block
        order = 2 * int(self.lmax)
        options = self.periodic.options
        origin = np.zeros((3,), dtype=float)
        structural = ewald_structural_sums_2d_batch(
            lmax_struct=int(self.lmax),
            k=self.k,
            destinations=origin[None, :],
            source=origin,
            lattice=self.periodic.lattice,
            k_parallel=self.k_parallel,
            eta=self._ewald_plan().eta,
            real_shells=self._ewald_plan().real_shells,
            reciprocal_shells=self._ewald_plan().reciprocal_shells,
            shell_tolerance=float(options.shell_tolerance),
            max_shells=int(options.max_shells),
            dtype=np.complex128,
            workspace=self._workspace(),
        )[0]
        structural[0, order] += structural_sum_m_normalization(0) * ewald_self_correction(
            self.k, self._ewald_plan().eta
        )
        block = block_from_structural_sums(
            lmax=int(self.lmax), structural_sums=structural, ab5=self.ab5, dtype=self.dtype
        )
        self._self_block_cache = block
        return block

    def _populate_near_structural_sums(self, *, show_progress: bool = False) -> None:
        if self._near_structural_sums is not None:
            return
        indptr, destinations = self._near_structure()
        degrees, orders = structural_channel_indices(2 * int(self.lmax))
        sums = np.empty((destinations.size, degrees.size), dtype=self.dtype)
        options = self.periodic.options
        pos = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        sources: Iterable[int] = range(self.n_particles)
        if show_progress:
            estimate = self._near_cache_estimate
            if estimate is None:
                raise RuntimeError("Periodic near-cache estimation failed.")
            size_gib = float(estimate.structural_bytes) / float(1024**3)
            sources = tqdm(
                sources,
                total=self.n_particles,
                desc=(
                    f"Build periodic near Ewald cache ({estimate.dtype.name}, {size_gib:.2f} GiB)"
                ),
            )
        for source in sources:
            start = int(indptr[source])
            stop = int(indptr[source + 1])
            if start == stop:
                continue
            dest = destinations[start:stop]
            local = periodic_ewald_sums_for_source(
                source_index=source,
                lmax=self.lmax,
                k=self.k,
                positions=pos,
                destination_indices=dest,
                lattice=self.periodic.lattice,
                k_parallel=self.k_parallel,
                eta=self._ewald_plan().eta,
                real_shells=self._ewald_plan().real_shells,
                reciprocal_shells=self._ewald_plan().reciprocal_shells,
                shell_tolerance=options.shell_tolerance,
                max_shells=options.max_shells,
                workspace=self._workspace(),
            )
            sums[start:stop] = pack_structural_channels(
                local, degrees, orders, dtype=self.dtype, xp=np
            )
            del local
        self._near_structural_sums = sums

    def _reshape_rayleigh_input(self, x: Array) -> tuple[Array, bool]:
        values = np.asarray(x, dtype=self.dtype)
        return particle_states(values, self.n_particles, self.lmax), values.ndim == 1

    def _flatten_rayleigh_output(self, values: Array, *, squeezed: bool) -> Array:
        flat = np.asarray(values, dtype=self.dtype).reshape(
            self.n_particles * self.n_modes, int(values.shape[2])
        )
        return flat[:, 0] if squeezed else flat

    def _apply_rayleigh_far_reshaped(self, arr: Array) -> Array:
        return apply_rayleigh_far_numpy(
            self._rayleigh_plan(), arr, accumulation_dtype=self.accum_dtype
        )

    def _apply_rayleigh_near_reshaped(self, arr: Array, *, target: Array | None = None) -> Array:
        self_contribution = np.einsum("ij,ajr->air", self._self_block(), arr, optimize=True)
        y = self_contribution if target is None else target
        if target is not None:
            y += self_contribution
        self._populate_near_structural_sums(show_progress=False)
        self._release_rayleigh_preparation_state()
        indptr, destinations = self._near_structure()
        sums = self._near_structural_sums
        if sums is None:
            raise RuntimeError("Periodic near Ewald cache population failed.")
        projection = self._projection()
        for source in range(self.n_particles):
            start = int(indptr[source])
            stop = int(indptr[source + 1])
            if start == stop:
                continue
            y[destinations[start:stop]] += projection.forward(
                sums[None, start:stop], arr[source : source + 1]
            )
        return np.asarray(y, dtype=self.dtype)

    def _apply_rayleigh_far_adjoint_reshaped(self, arr: Array) -> Array:
        return apply_rayleigh_far_adjoint_numpy(
            self._rayleigh_plan(), arr, accumulation_dtype=self.accum_dtype
        )

    def _apply_rayleigh_near_adjoint_reshaped(
        self, arr: Array, *, target: Array | None = None
    ) -> Array:
        # Apply H actions as conj(M.T @ conj(x)) so the adjoint path can reuse
        # the exact forward self block, structural sums, and contraction tensor.
        arr_conj = np.conjugate(arr)
        self_contribution = np.einsum("ji,ajr->air", self._self_block(), arr_conj, optimize=True)
        np.conjugate(self_contribution, out=self_contribution)
        y = self_contribution if target is None else target
        if target is not None:
            y += self_contribution
        self._populate_near_structural_sums(show_progress=False)
        self._release_rayleigh_preparation_state()
        indptr, destinations = self._near_structure()
        sums = self._near_structural_sums
        if sums is None:
            raise RuntimeError("Periodic near Ewald cache population failed.")
        projection = self._projection()
        for source in range(self.n_particles):
            start = int(indptr[source])
            stop = int(indptr[source + 1])
            if start == stop:
                continue
            contribution = projection.transpose(
                sums[None, start:stop], arr_conj[destinations[start:stop]]
            )[0]
            np.conjugate(contribution, out=contribution)
            y[source] += contribution
        return np.asarray(y, dtype=self.dtype)

    def _apply_rayleigh_near(self, x: Array) -> Array:
        arr, squeezed = self._reshape_rayleigh_input(x)
        return self._flatten_rayleigh_output(
            self._apply_rayleigh_near_reshaped(arr), squeezed=squeezed
        )

    def _apply_rayleigh_far(self, x: Array) -> Array:
        arr, squeezed = self._reshape_rayleigh_input(x)
        return self._flatten_rayleigh_output(
            self._apply_rayleigh_far_reshaped(arr), squeezed=squeezed
        )

    def _apply_rayleigh(self, x: Array) -> Array:
        arr, squeezed = self._reshape_rayleigh_input(x)
        if arr.shape[-1] == 0:
            return self._flatten_rayleigh_output(np.empty_like(arr), squeezed=squeezed)
        y = self._apply_rayleigh_far_reshaped(arr)
        self._apply_rayleigh_near_reshaped(arr, target=y)
        return self._flatten_rayleigh_output(y, squeezed=squeezed)

    def _apply_rayleigh_adjoint(self, x: Array) -> Array:
        arr, squeezed = self._reshape_rayleigh_input(x)
        if arr.shape[-1] == 0:
            return self._flatten_rayleigh_output(np.empty_like(arr), squeezed=squeezed)
        y = self._apply_rayleigh_far_adjoint_reshaped(arr)
        self._apply_rayleigh_near_adjoint_reshaped(arr, target=y)
        return self._flatten_rayleigh_output(y, squeezed=squeezed)

    def apply_adjoint(self, x: Array) -> Array:
        method = self.periodic.options.method
        if method == "rayleigh":
            return self._apply_rayleigh_adjoint(x)
        if method == "directsum":
            return apply_periodic_direct_sum_adjoint(
                lmax=int(self.lmax),
                k=self.k,
                positions=self.positions,
                x=x,
                lattice=self.periodic.lattice,
                k_parallel=self.k_parallel,
                window=int(self.periodic.options.directsum_window),
                ab5=self.ab5,
                dtype=self.dtype,
            )
        return self._apply_ewald(x, adjoint=True)

    def apply(self, x: Array) -> Array:
        """Apply the configured periodic coupling model to stacked coefficients."""
        method = self.periodic.options.method
        if method == "directsum":
            return apply_periodic_direct_sum(
                lmax=int(self.lmax),
                k=self.k,
                positions=self.positions,
                x=x,
                lattice=self.periodic.lattice,
                k_parallel=self.k_parallel,
                window=int(self.periodic.options.directsum_window),
                ab5=self.ab5,
                dtype=self.dtype,
            )
        if method == "rayleigh":
            return self._apply_rayleigh(x)
        return self._apply_ewald(x, adjoint=False)

    def _apply_ewald(self, x: Array, *, adjoint: bool) -> Array:
        values = np.asarray(x, dtype=self.dtype)
        states = particle_states(values, self.n_particles, self.lmax)
        if states.shape[-1] == 0 or self.n_particles == 0:
            return np.empty(values.shape, dtype=self.dtype)
        if self.cache_blocks:
            self.populate()
            matrix = self._dense_w_cache
            assert matrix is not None
            if adjoint:
                result = matrix.T @ np.conjugate(values)
                return np.conjugate(result, out=result)
            return np.asarray(matrix @ values)
        if self.cache_structural_sums:
            self.populate()
        options = self.periodic.options
        return apply_periodic_ewald_sum(
            lmax=int(self.lmax),
            k=self.k,
            positions=self.positions,
            x=values,
            lattice=self.periodic.lattice,
            k_parallel=self.k_parallel,
            eta=self._ewald_plan().eta,
            real_shells=self._ewald_plan().real_shells,
            reciprocal_shells=self._ewald_plan().reciprocal_shells,
            ab5=self.ab5,
            shell_tolerance=float(options.shell_tolerance),
            max_shells=int(options.max_shells),
            dtype=self.dtype,
            structural_cache=self._ewald_structural_cache,
            workspace=None if self.cache_structural_sums else self._workspace(),
            projection=self._projection(),
            adjoint=adjoint,
        )

    def _populate_structural_cache(self, *, show_progress: bool) -> None:
        if self._ewald_structural_cache is not None:
            return
        projection = self._projection()
        ns = self.n_particles
        cache = np.empty((ns, ns, (2 * self.lmax + 1) ** 2), dtype=self.dtype)
        options = self.periodic.options
        sources: Iterable[int] = range(ns)
        if show_progress:
            sources = tqdm(sources, total=ns, desc="Populate periodic structural cache")
        try:
            for source in sources:
                sums = periodic_ewald_sums_for_source(
                    source_index=source,
                    lmax=self.lmax,
                    k=self.k,
                    positions=self.positions,
                    lattice=self.periodic.lattice,
                    k_parallel=self.k_parallel,
                    eta=self._ewald_plan().eta,
                    real_shells=self._ewald_plan().real_shells,
                    reciprocal_shells=self._ewald_plan().reciprocal_shells,
                    shell_tolerance=options.shell_tolerance,
                    max_shells=options.max_shells,
                    workspace=self._workspace(),
                )
                cache[source] = projection.pack(sums)
                del sums
        finally:
            self._ewald_shell_workspace = None
        self._ewald_structural_cache = cache

    def populate(self, *, show_progress: bool = False) -> None:
        """Prepare the cache selected by the periodic coupling policy.

        Rayleigh retains its exact-near structural channels. Ewald can
        retain a contiguous modal matrix for BLAS or structural channels
        for repeated contractions.
        """
        if self.periodic.options.method == "rayleigh":
            plan = self._rayleigh_plan()
            if show_progress:
                tqdm.write(
                    "[Rayleigh] plan "
                    f"reciprocal_orders={plan.n_modes_reciprocal} "
                    f"z_cut={plan.z_cut:.6g}"
                )
            self._self_block()
            self._populate_near_structural_sums(show_progress=show_progress)
            self._release_rayleigh_preparation_state()
            return
        if self.cache_structural_sums:
            self._populate_structural_cache(show_progress=show_progress)
            return
        if (
            self.periodic.options.method != "ewald"
            or not self.cache_blocks
            or self._dense_w_cache is not None
        ):
            return
        ns, nm = self.n_particles, self.n_modes
        matrix = np.empty((ns * nm, ns * nm), dtype=self.dtype)
        matrix_blocks = matrix.reshape(ns, nm, ns, nm).transpose(2, 0, 1, 3)
        sources: Iterable[int] = range(ns)
        if show_progress:
            sources = tqdm(sources, total=ns, desc="Populate periodic W cache")
        try:
            for source in sources:
                matrix_blocks[source] = self._compute_blocks_for_source(source)
        finally:
            self._block_projection_cache = None
            self._ewald_shell_workspace = None
        self._dense_w_cache = expose_read_only_view(matrix)

    def _compute_blocks_for_source(self, source: int) -> Array:
        """Expand one source, borrowing structural channels when already cached."""
        projection = self._block_projection()
        if self._ewald_structural_cache is not None:
            return np.asarray(projection.blocks(self._ewald_structural_cache[source]))
        options = self.periodic.options
        return periodic_ewald_blocks_for_source(
            source_index=source,
            lmax=self.lmax,
            k=self.k,
            positions=self.positions,
            lattice=self.periodic.lattice,
            k_parallel=self.k_parallel,
            eta=self._ewald_plan().eta,
            real_shells=self._ewald_plan().real_shells,
            reciprocal_shells=self._ewald_plan().reciprocal_shells,
            ab5=self.ab5,
            dtype=self.dtype,
            shell_tolerance=float(options.shell_tolerance),
            max_shells=int(options.max_shells),
            workspace=self._workspace(),
            projection=projection,
        )

    def iter_source_block_batches(
        self, *, show_progress: bool = False, for_dense_assembly: bool = False
    ) -> Iterable[SourceBlockBatch]:
        """Borrow resident W blocks or generate them without populating dense W."""
        if self.cache_structural_sums:
            self.populate(show_progress=show_progress)
        ns, nm = self.n_particles, self.n_modes
        matrix = self._dense_w_cache
        matrix_blocks = (
            None if matrix is None else matrix.reshape(ns, nm, ns, nm).transpose(2, 0, 1, 3)
        )
        sources: Iterable[int] = range(ns)
        if show_progress:
            sources = tqdm(sources, total=ns, desc="Build periodic source blocks")
        try:
            for source in sources:
                blocks = (
                    self._compute_blocks_for_source(source)[None, ...]
                    if matrix_blocks is None
                    else matrix_blocks[source : source + 1]
                )
                yield SourceBlockBatch(source_indices=(source,), blocks=blocks)
                del blocks
        finally:
            self._block_projection_cache = None

    def supports_source_block_dense_assembly(self) -> bool:
        """Return whether exact Ewald source blocks match the configured apply."""
        return self.periodic.options.method == "ewald"


__all__ = ["PeriodicCouplingOperator"]
