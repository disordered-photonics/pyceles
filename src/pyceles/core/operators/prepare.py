"""Operator-preparation orchestration for the many-body `A = I - T W` system."""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

from pyceles._arrays import owned_read_only_view
from pyceles._cupy_memory import cupy_allocator_snapshot
from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles._optional import import_cupy
from pyceles.core.geometry_bounds import conservative_set_diameter
from pyceles.core.indexing import n_modes
from pyceles.core.particles import Particle, ParticleCollection, Sphere, particle_t_signature
from pyceles.core.periodic import PeriodicSpec
from pyceles.core.radial import passive_wavenumber
from pyceles.core.tmatrix import particle_T_diagonal, particle_T_matrix_blocks, sphere_T_diagonal
from pyceles.core.translation import RadialLUT, translation_ab5_table

from .base import CouplingOperator, PreparedOperator
from .coupling_pairwise import PairwiseCouplingOperator
from .coupling_pairwise_cupy import CuPyPairwiseCouplingOperator
from .coupling_periodic import PeriodicCouplingOperator
from .coupling_periodic_cupy import CuPyPeriodicCouplingOperator
from .groups import (
    DenseTGroup,
    DiagonalTGroup,
    ParticleTGroupFactories,
    ParticleTGroupPlan,
    ParticleTPreparationContext,
    PreparedParticleTGroup,
    plan_particle_t_groups,
)
from .mlfmm import (
    MLFMMOptions,
    _direct_mlfmm_radial_lut,
    _prepare_sampled_mlfmm_coupling,
    _report_mlfmm_plan,
    build_sampled_mlfmm_hierarchy,
    resolve_mlfmm_plan,
)
from .mlfmm_cupy import CuPyMLFMMHostCachePolicy, prepare_mlfmm_cupy_coupling
from .radial_policy import NativeRadialInterval
from .reception import RegularReception
from .single_body import CompositeParticleTOperator, ParticleTOperator, build_T_mode_diagonal
from .single_body_cupy import wrap_particle_t_groups_cupy

Array = np.ndarray


_CUPY_MLFMM_DEFAULT_OPTIONS = MLFMMOptions(
    max_leaf_particles=32,
    max_depth=12,
    leaf_size_radius_factor=4.0,
    accuracy_level=3,
    order_additive=2,
)
"""CuPy-oriented MLFMM defaults.

These defaults intentionally target a higher leaf occupancy than the NumPy
reference baseline so the resolved tree lands in a shallower (GPU-friendlier)
regime on large workloads, while still honoring the leaf-size floor and max
depth safety cap.
"""


def prepare_mlfmm_reception(
    *,
    lmax_in: int,
    lmax_out: int,
    k: complex,
    positions: np.ndarray,
    circumscribing_radii: np.ndarray,
    lut_dr: float,
    compute_dtype: npt.DTypeLike,
    accum_dtype: npt.DTypeLike,
    backend: str,
    options: MLFMMOptions | None,
    source_backend: str | None = None,
) -> RegularReception:
    """Prepare receiving maps over a source-order hierarchy, without particle T.

    Observables need no surviving Simulation cache. Reconstruct the
    geometry and angular plan with shared particle patterns, then retain it for
    repeated channels. A higher requested receiving order can also raise the
    hierarchy orders needed to represent the received field.
    """
    from .mlfmm_reception import MLFMMRegularReception
    from .reception import PairwiseRegularReception

    compute, accum = resolve_compute_accum_dtypes(
        compute_dtype=compute_dtype, accum_dtype=accum_dtype
    )
    if backend not in {"numpy", "cupy"}:
        raise ValueError("backend must be 'numpy' or 'cupy'")
    # Numerical defaults belong to the original solve backend, even when
    # postprocessing is explicitly evaluated on the other backend.
    original_backend = backend if source_backend is None else source_backend
    resolved_options = options or (
        _CUPY_MLFMM_DEFAULT_OPTIONS if original_backend == "cupy" else MLFMMOptions()
    )
    plan = resolve_mlfmm_plan(
        positions,
        particle_circumscribing_radii=circumscribing_radii,
        options=resolved_options,
    )
    if plan.stage == "direct":
        # The geometry itself resolved to direct work, exactly as in the solve.
        return PairwiseRegularReception(
            positions,
            lmax_in=lmax_in,
            lmax_out=lmax_out,
            k=k,
            lut_dr=lut_dr,
            compute_dtype=compute,
            accum_dtype=accum,
            backend=backend,
        )
    if min(lmax_in, lmax_out) < 1:
        raise ValueError("reception orders must be positive")
    hierarchy = build_sampled_mlfmm_hierarchy(
        lmax=lmax_in,
        k=k,
        positions=positions,
        partition=plan.partition,
        options=resolved_options,
        minimum_grid_order=lmax_out,
    )
    if backend == "cupy":
        from .mlfmm_reception_cupy import CuPyMLFMMRegularReception

        return CuPyMLFMMRegularReception(
            hierarchy,
            lmax_out=lmax_out,
            compute_dtype=compute,
            accum_dtype=accum,
            lut_dr=lut_dr,
            host_cache_policy=CuPyMLFMMHostCachePolicy(
                collect_stream_stats=bool(resolved_options.collect_stream_stats)
            ),
        )
    return MLFMMRegularReception(
        hierarchy, lmax_out=lmax_out, compute_dtype=compute, accum_dtype=accum, lut_dr=lut_dr
    )


def _prepare_diagonal_group(
    *,
    plan: ParticleTGroupPlan,
    context: ParticleTPreparationContext,
) -> DiagonalTGroup:
    """Prepare one diagonal operator per unique archetype in the group."""
    archetypes = context.archetypes_for(plan)
    T_M, T_N = precompute_T_diagonal(
        lmax=context.lmax,
        k=context.k,
        particles=archetypes,
        n_medium=context.n_medium,
        dtype=context.dtype,
    )
    return DiagonalTGroup(
        particle_indices=np.asarray(plan.particle_indices, dtype=np.int64),
        operator_indices=np.asarray(plan.operator_indices, dtype=np.int64),
        T_M=T_M,
        T_N=T_N,
        T_diag=build_T_mode_diagonal(context.lmax, T_M, T_N),
        dtype=context.dtype,
    )


def _default_group_factory(
    *,
    plan: ParticleTGroupPlan,
    context: ParticleTPreparationContext,
) -> PreparedParticleTGroup:
    if plan.representation == "diagonal":
        return _prepare_diagonal_group(plan=plan, context=context)

    if plan.representation in {"dense", "axisymmetric"}:
        # Spheroid construction exploits axisymmetry, but its prepared lab-frame
        # blocks use the same storage and actions as imported dense T matrices.
        archetypes = context.archetypes_for(plan)
        try:
            blocks = particle_T_matrix_blocks(
                lmax=context.lmax,
                k_medium=context.k,
                particles=archetypes,
                n_medium=context.n_medium,
                dtype=context.dtype,
            )
        except TypeError as exc:
            raise NotImplementedError(
                f"{plan.representation} particle-T preparation requires canonical "
                "spherical-basis T blocks for every particle in the selected group."
            ) from exc
        return DenseTGroup(
            particle_indices=np.asarray(plan.particle_indices, dtype=np.int64),
            operator_indices=np.asarray(plan.operator_indices, dtype=np.int64),
            T_blocks=blocks,
            dtype=context.dtype,
        )

    particle_labels = ", ".join(
        f"{int(i)}:{type(context.particles[int(i)]).__name__}"
        for i in np.asarray(plan.particle_indices)
    )
    raise NotImplementedError(
        "Single-body operator planning selected the "
        f"'{plan.representation}' representation for particle(s) {particle_labels}, "
        "but no preparation factory was provided for that representation."
    )


def _prepare_particle_t_operator(
    *,
    lmax: int,
    k: complex,
    particles: Sequence[Particle],
    n_medium: complex,
    dtype: np.dtype,
    group_factories: ParticleTGroupFactories | None = None,
) -> CompositeParticleTOperator:
    """Prepare the particle-local operator using the selected representation groups."""
    part = ParticleCollection.from_particles(particles)
    context = ParticleTPreparationContext(
        lmax=int(lmax),
        k=k,
        particles=part,
        n_medium=complex(n_medium),
        dtype=dtype,
    )
    plans = plan_particle_t_groups(part)
    factories = ParticleTGroupFactories() if group_factories is None else group_factories
    groups: list[PreparedParticleTGroup] = []
    for plan in plans:
        factory = factories.for_representation(plan.representation)
        groups.append(
            _default_group_factory(plan=plan, context=context)
            if factory is None
            else factory(plan, context)
        )

    return CompositeParticleTOperator(
        lmax=int(lmax),
        n_particles=len(part),
        groups=tuple(groups),
        dtype=dtype,
    )


def _prepare_finite_coupling(
    *,
    positions: np.ndarray,
    circumscribing_radii: np.ndarray,
    lmax: int,
    k: complex,
    dr: float,
    dtype: np.dtype,
    use_cupy: bool,
    coupling_name: str,
    mlfmm_options: MLFMMOptions | None,
    cache_translation_blocks: bool,
    show_progress: bool,
) -> CouplingOperator:
    lut: RadialLUT | None = None
    if coupling_name == "mlfmm":
        started = perf_counter()
        options = mlfmm_options or (_CUPY_MLFMM_DEFAULT_OPTIONS if use_cupy else MLFMMOptions())
        plan = resolve_mlfmm_plan(
            positions, particle_circumscribing_radii=circumscribing_radii, options=options
        )
        if show_progress:
            _report_mlfmm_plan(plan, started)
        if plan.stage != "direct":
            coupling = _prepare_sampled_mlfmm_coupling(
                positions,
                plan,
                lmax=lmax,
                k=k,
                options=options,
                dr=dr,
                dtype=dtype,
                cache_translation_blocks=cache_translation_blocks,
                show_progress=show_progress,
            )
            if show_progress:
                tqdm.write(f"[MLFMM] prepare total elapsed_s={perf_counter() - started:.2f}")
            if use_cupy:
                return cast(
                    CouplingOperator,
                    prepare_mlfmm_cupy_coupling(
                        coupling,
                        host_cache_policy=CuPyMLFMMHostCachePolicy(
                            collect_stream_stats=options.collect_stream_stats
                        ),
                    ),
                )
            return coupling
        lut = _direct_mlfmm_radial_lut(
            positions, plan.partition, lmax=lmax, k=k, dr=dr, dtype=dtype
        )
    elif len(positions) > 1:
        # Bound actual pair queries at preparation so repeated lookups can
        # stay unchecked. The host and native kernels use different arithmetic.
        upper = conservative_set_diameter(positions)
        lut = RadialLUT(max_degree=2 * lmax, k=k, r_max=upper, dr=dr or 1e-2 / abs(k), dtype=dtype)
        distances, _ = cKDTree(positions).query(positions, k=[2])
        lower = float(distances.min())
        if use_cupy:
            NativeRadialInterval.from_lut(lut).validate(lower, upper, context="Pairwise")
        else:
            lut.validate_interval(lower, upper)

    if use_cupy:
        return cast(CouplingOperator, CuPyPairwiseCouplingOperator(lmax, k, positions, lut, dtype))
    return PairwiseCouplingOperator(
        lmax=lmax,
        k=k,
        positions=positions,
        ab5=translation_ab5_table(lmax, dtype=dtype) if lut is not None else None,
        radial_lut=lut,
        dtype=dtype,
        cache_translation_blocks=cache_translation_blocks,
    )


def prepare_matvec(
    *,
    lmax: int,
    k: complex,
    particles: Sequence[Particle],
    n_medium: complex = 1.0 + 0j,
    radial_lut_dr: float,
    cache_translation_blocks: bool = False,
    operator_dtype: npt.DTypeLike = np.complex128,
    accum_dtype: npt.DTypeLike | None = None,
    particle_t_group_factories: ParticleTGroupFactories | None = None,
    coupling_backend: Literal["pairwise", "mlfmm"] = "pairwise",
    mlfmm_options: MLFMMOptions | None = None,
    periodic: PeriodicSpec | None = None,
    k_parallel: npt.ArrayLike | None = None,
    backend: Literal["numpy", "cupy"] = "numpy",
    show_progress: bool = False,
) -> PreparedOperator:
    """Prepare reusable `A = I - T W` data from a particle collection.

    ``operator_dtype`` controls stored operator arrays. ``accum_dtype`` is an
    optional wider precision budget for sensitive reductions; it is consumed by
    periodic coupling operators and defaults to the operator dtype here.
    """
    part = ParticleCollection.from_particles(particles)
    positions = part.positions
    circumscribing_radii = part.circumscribing_radii
    coupling_name = str(coupling_backend).lower()
    if coupling_name not in {"pairwise", "mlfmm"}:
        raise ValueError(
            f"Unknown coupling backend '{coupling_backend}'. Use 'pairwise' or 'mlfmm'."
        )
    backend_name = str(backend).lower()
    if backend_name not in {"numpy", "cupy"}:
        raise ValueError(f"Unknown operator backend '{backend}'. Use 'numpy' or 'cupy'.")

    op_dtype = np.dtype(operator_dtype)
    _, op_accum_dtype = resolve_compute_accum_dtypes(
        compute_dtype=op_dtype,
        accum_dtype=op_dtype if accum_dtype is None else accum_dtype,
    )
    k_value = passive_wavenumber(k)
    periodic_spec = periodic
    k_parallel_arr: np.ndarray | None = None
    if periodic_spec is not None:
        if coupling_name == "mlfmm":
            raise NotImplementedError(
                "Periodic MLFMM is not implemented. Use coupling_backend='pairwise' "
                "with the periodic Rayleigh/Ewald operator."
            )
        if k_parallel is None:
            raise ValueError("`k_parallel` is required when preparing a periodic operator.")
        k_parallel_values = np.asarray(k_parallel, dtype=float).reshape(2)
        if not np.all(np.isfinite(k_parallel_values)):
            raise ValueError("`k_parallel` must contain exactly two finite values.")
        k_parallel_arr = owned_read_only_view(k_parallel_values, dtype=np.dtype(float))
        if backend_name == "cupy" and periodic_spec.options.method not in {"ewald", "rayleigh"}:
            raise NotImplementedError(
                "CuPy periodic workflows currently support Ewald or Rayleigh coupling."
            )

    dr_user = float(radial_lut_dr)
    if not np.isfinite(dr_user) or dr_user < 0.0:
        raise ValueError(f"radial_lut_dr must be >= 0, got {dr_user}.")

    use_cupy = backend_name == "cupy"
    if use_cupy:
        cupy, _ = import_cupy()
        # Establish the common CuPy pool ceiling before persistent operator data.
        cupy_allocator_snapshot(cupy, apply_pool_limit=True)
        if cache_translation_blocks and periodic_spec is None:
            raise NotImplementedError(
                "`cache_translation_blocks=True` is not supported with finite `operator_backend='cupy'` "
                "(direct raw-kernel coupling path)."
            )
    cpu_particle_t = _prepare_particle_t_operator(
        lmax=int(lmax),
        k=k_value,
        particles=part,
        n_medium=n_medium,
        dtype=op_dtype,
        group_factories=particle_t_group_factories,
    )
    particle_t: ParticleTOperator = cpu_particle_t
    if use_cupy:
        particle_t = cast(
            ParticleTOperator,
            wrap_particle_t_groups_cupy(
                cpu_particle_t.groups,
                lmax=int(lmax),
                n_particles=len(part),
                dtype=op_dtype,
            ),
        )

    if periodic_spec is None:
        coupling = _prepare_finite_coupling(
            positions=positions,
            circumscribing_radii=circumscribing_radii,
            lmax=int(lmax),
            k=k_value,
            dr=dr_user,
            dtype=op_dtype,
            use_cupy=use_cupy,
            coupling_name=coupling_name,
            mlfmm_options=mlfmm_options,
            cache_translation_blocks=bool(cache_translation_blocks),
            show_progress=bool(show_progress),
        )
    else:
        assert k_parallel_arr is not None
        periodic_operator = CuPyPeriodicCouplingOperator if use_cupy else PeriodicCouplingOperator
        coupling = cast(
            CouplingOperator,
            periodic_operator(
                lmax=int(lmax),
                k=k_value,
                positions=positions,
                ab5=translation_ab5_table(int(lmax), dtype=op_dtype),
                periodic=periodic_spec,
                k_parallel=k_parallel_arr,
                dtype=op_dtype,
                accum_dtype=op_accum_dtype,
                cache_blocks=bool(cache_translation_blocks),
                circumscribing_radii=circumscribing_radii,
            ),
        )

    return PreparedOperator(
        lmax=int(lmax),
        k=k_value,
        positions=positions,
        particle_t=particle_t,
        coupling=coupling,
        dtype=op_dtype,
    )


def precompute_T_diagonal(
    *,
    lmax: int,
    k: complex,
    particles: Sequence[Particle],
    n_medium: complex = 1.0 + 0j,
    dtype: npt.DTypeLike = np.complex128,
) -> tuple[Array, Array]:
    """Precompute per-particle diagonal T entries for the current geometry."""
    lmax = int(lmax)
    out_dtype = np.dtype(dtype)
    ns = len(particles)
    T_M = np.zeros((ns, lmax + 1), dtype=out_dtype)
    T_N = np.zeros((ns, lmax + 1), dtype=out_dtype)

    max_tmemo_entries = 100_000
    diagonal_memo: dict[tuple[object, ...], tuple[Array, Array]] = {}
    for i, p in enumerate(particles):
        key = (
            particle_t_signature(p),
            complex(k),
            complex(n_medium),
            int(lmax),
        )
        cached = diagonal_memo.get(key)
        if cached is None:
            if isinstance(p, Sphere):
                Td = sphere_T_diagonal(lmax, k, p.radius, p.refractive_index, n_medium)
            else:
                Td = particle_T_diagonal(lmax=lmax, k_medium=k, particle=p, n_medium=n_medium)
            cached = (
                np.asarray(Td[1], dtype=out_dtype).copy(),
                np.asarray(Td[2], dtype=out_dtype).copy(),
            )
            if len(diagonal_memo) < max_tmemo_entries:
                diagonal_memo[key] = cached

        T_M[i, :] = cached[0]
        T_N[i, :] = cached[1]

    return T_M, T_N


def rhs_Tb_numpy(
    lmax: int,
    b: Array,
    *,
    T_M: Array,
    T_N: Array,
    T_diag: Array | None = None,
    dtype: npt.DTypeLike = np.complex128,
) -> Array:
    """Compute r = T b (NumPy) where b is stacked incident coefficients per sphere."""
    out_dtype = np.dtype(dtype)
    lmax = int(lmax)
    nm = n_modes(lmax)

    arr = np.asarray(b, dtype=out_dtype)
    ns = arr.size // nm
    arr = arr.reshape(ns, nm)

    diag = (
        build_T_mode_diagonal(lmax, T_M, T_N)
        if T_diag is None
        else np.asarray(T_diag, dtype=out_dtype)
    )
    r = diag * arr
    return cast(np.ndarray, r.reshape(ns * nm))


__all__ = ["build_T_mode_diagonal", "precompute_T_diagonal", "prepare_matvec", "rhs_Tb_numpy"]
