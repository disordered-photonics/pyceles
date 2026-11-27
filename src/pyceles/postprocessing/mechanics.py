"""Optical force and torque on particles in finite and periodic solutions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy.constants import epsilon_0

from pyceles._arrays import owned_read_only_view
from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles._optional import asnumpy, import_cupy
from pyceles.core.indexing import n_modes, n_scalar
from pyceles.core.operators.prepare import prepare_mlfmm_reception
from pyceles.core.operators.reception import PairwiseRegularReception, RegularReception
from pyceles.core.optical_mechanics import (
    LoadContractions,
    SurfaceLoadPlan,
    prepare_load_contractions,
    prepare_surface_load_plan,
)
from pyceles.core.particles import LayeredSphere, ParticleCollection, PECSphere, Sphere
from pyceles.core.periodic.reception import apply_periodic_reception
from pyceles.core.periodic.types import periodic_source_k_parallel
from pyceles.core.sources import DipoleCollection, DipoleSource
from pyceles.core.sources.common import _dipole_expansion_coefficients, _validated_int
from pyceles.core.sources.embedded import (
    DipolePlacement,
    EmbeddedDipoleResponse,
    PlacedDipole,
    locate_dipole_source,
    prepare_embedded_dipole,
)
from pyceles.postprocessing.nearfield.excitation import spherical_reaction_coefficients

if TYPE_CHECKING:
    from pyceles.core.sources import Source
    from pyceles.simulation import ChannelResult

ReceptionMethod = Literal["pairwise", "mlfmm", "ewald", "rayleigh", "directsum"]
LoadScope = Literal["particle", "particle_and_emitters"]


@dataclass(frozen=True)
class OpticalForceTorque:
    """Time-averaged optical force and torque on selected particles.

    Arrays have shape (selected particles, 3). Fields are peak phasors E and
    Z0*H; lengths use the simulation's coordinate unit. Multiply force by
    epsilon0*E_unit**2*length_unit**2 and torque by one further length_unit
    to obtain SI loads. ``in_si`` performs this conversion explicitly.

    Torque is about ``torque_origins``, defaulting to each expansion centre.
    Use ``about_origin`` to include the force's moment about another point.
    Periodic results describe the selected objects in their stated cell.

    The default scope describes particle material; ``particle_and_emitters``
    includes its enclosed prescribed sources. Both use Minkowski stress.
    In absorbing hosts, ``boundary_radii`` records the actual native spherical
    surfaces. Host index, scope and expansion orders remain with the result
    when changing its torque origin or exporting it with ``to_mapping``.
    """

    particle_indices: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    torque_origins: np.ndarray
    n_medium: complex
    outgoing_lmax: int
    exciting_lmax: int
    compute_dtype: str
    accum_dtype: str
    reception: str
    k_parallel: np.ndarray | None
    unit_cell_area: float | None
    load_scope: LoadScope
    reaction_lmax: int | None = None
    boundary_radii: np.ndarray | None = None
    enclosed_source_lmax: int | None = None

    @property
    def stress_model(self) -> Literal["minkowski"]:
        """Electromagnetic stress used for all reported loads."""
        return "minkowski"

    def to_mapping(self) -> dict[str, object]:
        """Return arrays and their normalization/receiving metadata for I/O."""
        return dict(
            particle_indices=self.particle_indices,
            force=self.force,
            torque=self.torque,
            torque_origins=self.torque_origins,
            n_medium=self.n_medium,
            outgoing_lmax=self.outgoing_lmax,
            exciting_lmax=self.exciting_lmax,
            compute_dtype=self.compute_dtype,
            accum_dtype=self.accum_dtype,
            reception=self.reception,
            k_parallel=self.k_parallel,
            unit_cell_area=self.unit_cell_area,
            load_scope=self.load_scope,
            reaction_lmax=self.reaction_lmax,
            stress_model=self.stress_model,
            boundary_radii=self.boundary_radii,
            enclosed_source_lmax=self.enclosed_source_lmax,
            force_normalization="epsilon0 * E_unit**2 * length_unit**2",
            torque_normalization="epsilon0 * E_unit**2 * length_unit**3",
        )

    def about_origin(self, origin: np.ndarray) -> OpticalForceTorque:
        """Change torque origins without reconstructing fields or coefficients.

        Supply one three-vector for a common origin, or one per selected
        particle. Force is shared with this result; torque is a new array.
        """
        origins = np.asarray(origin, dtype=float)
        if origins.shape not in {(3,), self.torque_origins.shape} or not np.all(
            np.isfinite(origins)
        ):
            raise ValueError("origin must be a finite three-vector or one per selected particle")
        origins = np.broadcast_to(origins, self.torque_origins.shape).copy()
        torque = self.torque + np.cross(self.torque_origins - origins, self.force)
        return replace(self, torque=torque, torque_origins=origins)

    def in_si(
        self, *, length_unit_m: float, field_unit_v_per_m: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return force [N] and torque [N m] for explicit coordinate/field units."""
        for name, value in (
            ("length_unit_m", length_unit_m),
            ("field_unit_v_per_m", field_unit_v_per_m),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        scale = epsilon_0 * field_unit_v_per_m**2 * length_unit_m**2
        return scale * self.force, scale * length_unit_m * self.torque


class PreparedForceTorque:
    """Reusable force and torque preparation for a fixed experiment.

    ``compute`` accepts channels sharing the original configuration and particle
    collection, including repeated runs and channels of a block solve. Each
    call reads the current source and solved coefficients. Changing geometry
    requires a new simulation and preparation.
    Finite receiving tables are retained; periodic reception is prepared for
    the current channel's Bloch vector on each evaluation.
    """

    def __init__(
        self,
        run: ChannelResult,
        *,
        particle_indices: np.ndarray | None = None,
        batch_size: int = 128,
        reception: ReceptionMethod | None = None,
        load_scope: LoadScope = "particle",
        field_lmax: int | None = None,
    ) -> None:
        if load_scope not in {"particle", "particle_and_emitters"}:
            raise ValueError("load_scope must be 'particle' or 'particle_and_emitters'")
        self._load_scope = load_scope
        config = run.config
        self._receiving_lmax = (
            config.lmax + 1
            if field_lmax is None
            else _validated_int("field_lmax", field_lmax, minimum=config.lmax + 1)
        )
        host = complex(config.n_medium)
        if not np.isfinite(host) or host.imag < 0 or host.real <= 0:
            raise ValueError("Force and torque require a finite passive host index")
        method = (
            (config.coupling_backend if config.periodic is None else config.periodic.options.method)
            if reception is None
            else reception
        )
        allowed = (
            {"pairwise", "mlfmm"} if config.periodic is None else {"ewald", "rayleigh", "directsum"}
        )
        if method not in allowed:
            raise ValueError(f"reception must be one of {sorted(allowed)} for this geometry")
        self._method = method
        self._periodic = (
            None
            if config.periodic is None
            else replace(
                config.periodic,
                options=replace(
                    config.periodic.options,
                    method=cast(Literal["ewald", "rayleigh", "directsum"], method),
                ),
            )
        )
        self._config = config
        self._particles = ParticleCollection.from_particles(run.particles)
        indices = (
            np.arange(run.n_particles) if particle_indices is None else np.asarray(particle_indices)
        )
        if indices.ndim != 1:
            raise ValueError("particle_indices must be a one-dimensional integer array")
        if indices.size == 0:
            indices = np.empty(0, dtype=np.intp)
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("particle_indices must contain integers")
        if np.any(indices < 0) or np.any(indices >= run.n_particles):
            raise IndexError("particle_indices must be valid particle indices")
        self._particle_indices = owned_read_only_view(np.asarray(indices, dtype=np.intp))
        if host.imag != 0:
            archetypes = np.unique(self._particles.archetype_indices[indices])
            if any(
                not isinstance(
                    self._particles.archetypes[index], (Sphere, LayeredSphere, PECSphere)
                )
                for index in archetypes
            ):
                raise ValueError(
                    "Absorbing-host loads require the actual boundary of a native sphere, "
                    "layered sphere or PEC sphere; a circumscribing radius is insufficient"
                )
        self._batch_size = _validated_int("batch_size", batch_size, minimum=1)
        self._compute, self._accum = resolve_compute_accum_dtypes(
            compute_dtype=config.compute_dtype, accum_dtype=config.accum_dtype
        )
        self._backend = config.resolved_postprocessing_backend()
        self._xp = import_cupy()[0] if self._backend == "cupy" else np
        self._maps = (
            prepare_load_contractions(config.lmax, accum_dtype=self._accum, backend=self._backend)
            if host.imag == 0
            else None
        )
        self._surface_maps = self._surface_plan(config.lmax) if host.imag != 0 else None
        self._enclosed_surface_maps: SurfaceLoadPlan | None = None
        self._emitter_maps: LoadContractions | None = None
        self._reception: RegularReception | None = None
        if self._periodic is None and len(indices):
            self._reception = self._finite_reception(
                run.k,
                self._particles.positions,
                self._particles.circumscribing_radii,
                lmax_in=config.lmax,
                lmax_out=self._receiving_lmax,
            )
        elif method == "directsum" and self._backend == "cupy":
            raise NotImplementedError("Finite-image periodic reception is available on NumPy")

    @property
    def particle_indices(self) -> np.ndarray:
        """Selected particle indices in output order, including repeated queries."""
        return self._particle_indices

    @property
    def reception(self) -> str:
        """Selected receiving policy; MLFMM may use its ordinary pairwise fallback."""
        return self._method

    @property
    def load_scope(self) -> LoadScope:
        """Mechanical system whose net electromagnetic load is reported."""
        return self._load_scope

    def _surface_plan(self, outgoing_lmax: int) -> SurfaceLoadPlan:
        return prepare_surface_load_plan(
            outgoing_lmax,
            exciting_lmax=self._receiving_lmax,
            wavelength=self._config.wavelength,
            n_medium=self._config.n_medium,
            accum_dtype=self._accum,
            backend=self._backend,
        )

    def _finite_reception(
        self,
        k: complex,
        positions: np.ndarray,
        radii: np.ndarray,
        *,
        lmax_in: int,
        lmax_out: int,
    ) -> RegularReception:
        common: dict[str, Any] = dict(
            positions=positions,
            lmax_out=lmax_out,
            lmax_in=lmax_in,
            k=k,
            lut_dr=self._config.radial_lut_dr,
            compute_dtype=self._compute,
            accum_dtype=self._accum,
            backend=self._backend,
        )
        return (
            PairwiseRegularReception(**common)
            if self._method == "pairwise"
            else prepare_mlfmm_reception(
                **common,
                circumscribing_radii=radii,
                options=self._config.mlfmm_options,
                source_backend=self._config.operator_backend,
            )
        )

    def _host_enclosure_loads(
        self, run: ChannelResult, placement: DipolePlacement, q: np.ndarray | None
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Sum small-surface loads within optically homogeneous enclosures.

        Dipoles retain their exact degree-one origins. Receive true degree two
        there and sum moments about the body centre, avoiding an unnecessary
        truncated translation of their radiation to that centre.
        """
        periodic = self._periodic
        outside, enclosed, owners = placement.partition_host_enclosures(
            self.particle_indices,
            lattice=None if periodic is None else periodic.lattice,
            k_parallel=q,
        )
        if not len(owners):
            return {}
        active = np.any(run.coeffs != 0, axis=1)
        order = self._config.lmax
        n_particles = int(active.sum())
        dipoles = enclosed.outgoing_coeffs(dtype=self._compute)
        bodies, inverse = np.unique(owners, return_inverse=True)
        force = np.zeros((len(bodies), 3), dtype=self._accum.type(0).real.dtype)
        torque = np.zeros_like(force)
        maps = prepare_load_contractions(1, accum_dtype=self._accum, backend=self._backend)
        xp = self._xp
        outgoing = xp.asarray(dipoles, dtype=self._compute)
        mutual = xp.zeros((len(owners), n_modes(2)), dtype=self._accum)
        if periodic is None:
            # Mutual near forces and their moments can nearly cancel in the
            # enclosing load. Sample their low-order Green fields natively;
            # interpolating independent Hankel degrees spoils that balance.
            native = np.zeros((len(owners), n_modes(2)), dtype=np.complex128)
            host_positions = np.concatenate(
                (outside.source_positions(), enclosed.source_positions())
            )
            host_moments = np.concatenate(
                (outside.dipole_moments_array(), enclosed.dipole_moments_array())
            )
            for point, moment in zip(host_positions, host_moments, strict=True):
                if not np.any(moment):
                    continue
                distinct = np.any(enclosed.source_positions() != point, axis=1)
                native[distinct] += _dipole_expansion_coefficients(
                    receiver_positions=enclosed.source_positions()[distinct],
                    source_positions=point[None],
                    moments=moment[None],
                    lmax=2,
                    k_medium=run.k,
                    k0=run.k0,
                    dtype=np.dtype(np.complex128),
                )
            mutual = xp.asarray(native.astype(self._compute), dtype=self._accum)

        def consume(rows, exciting):
            f, t = maps.apply(
                exciting + mutual[rows],
                outgoing[rows],
                k=float(run.k.real),
                n_medium=self._config.n_medium,
            )
            f, t = asnumpy(f), asnumpy(t)
            lever = (
                enclosed.source_positions()[rows] - self._particles.positions[owners[rows]]
            ).astype(force.dtype)
            np.add.at(force, inverse[rows], f)
            np.add.at(torque, inverse[rows], t + np.cross(lever, f))

        if periodic is None:
            if n_particles:
                positions = self._particles.positions[active]
                receiver = None
                values = np.asarray(run.coeffs[active], dtype=self._compute)
                selected = np.arange(len(owners))
                if self._method == "mlfmm":
                    points = np.r_[positions, enclosed.source_positions()]
                    candidate = self._finite_reception(
                        run.k,
                        points,
                        np.r_[self._particles.circumscribing_radii[active], np.zeros(len(owners))],
                        lmax_in=order,
                        lmax_out=2,
                    )
                    if not isinstance(candidate, PairwiseRegularReception):
                        receiver = candidate
                        coefficients = np.zeros((len(points), n_modes(order)), dtype=self._compute)
                        coefficients[:n_particles] = values
                        values = coefficients
                        selected = np.arange(n_particles, len(points))
                if receiver is None:
                    receiver = PairwiseRegularReception(
                        positions,
                        points=enclosed.source_positions(),
                        lmax_in=order,
                        lmax_out=2,
                        k=run.k,
                        lut_dr=self._config.radial_lut_dr,
                        compute_dtype=self._compute,
                        accum_dtype=self._accum,
                        backend=self._backend,
                    )
                receiver.visit_batches(
                    xp.asarray(values), selected, consume, batch_size=self._batch_size
                )
            else:
                consume(slice(None), xp.zeros_like(mutual))
        else:
            assert q is not None
            positions = np.concatenate(
                (
                    self._particles.positions[active],
                    outside.source_positions(),
                    enclosed.source_positions(),
                )
            )
            radii = np.r_[
                self._particles.circumscribing_radii[active],
                np.zeros(len(positions) - n_particles),
            ]
            coefficients = np.zeros((len(positions), n_modes(order)), dtype=self._compute)
            coefficients[:n_particles] = run.coeffs[active]
            # The periodic receiver consumes one common source order. Embed
            # each degree-one polarization without changing its mode positions.
            start = n_particles
            for sources in (outside.outgoing_coeffs(dtype=self._compute), dipoles):
                stop = start + len(sources)
                coefficients[start:stop, :3] = sources[:, :3]
                coefficients[start:stop, n_scalar(order) : n_scalar(order) + 3] = sources[:, 3:]
                start = stop
            targets = np.arange(len(positions) - len(owners), len(positions))
            exciting = apply_periodic_reception(
                positions[targets],
                positions,
                coefficients,
                lmax_in=order,
                lmax_out=2,
                k=run.k,
                periodic=periodic,
                k_parallel=q,
                exclude_self=True,
                circumscribing_radii=radii,
                compute_dtype=self._compute,
                accum_dtype=self._accum,
                backend=self._backend,
                point_batch_size=self._batch_size,
            )
            consume(slice(None), xp.asarray(exciting))
        return {int(body): (force[row], torque[row]) for row, body in enumerate(bodies)}

    def _incident(
        self, run: ChannelResult, source: Source, positions: np.ndarray, q: np.ndarray | None
    ) -> np.ndarray:
        if self._periodic is not None and isinstance(source, (DipoleSource, DipoleCollection)):
            assert q is not None
            return apply_periodic_reception(
                positions,
                source.source_positions(),
                source.outgoing_coeffs(),
                lmax_out=self._receiving_lmax,
                lmax_in=1,
                k=run.k,
                periodic=self._periodic,
                k_parallel=q,
                compute_dtype=self._compute,
                accum_dtype=self._accum,
                backend=self._backend,
                point_batch_size=self._batch_size,
            )
        polar, azimuth = self._config.source_angular_grids()
        return source.incident_coeffs(
            positions,
            self._receiving_lmax,
            polar_angles=polar,
            azimuthal_angles=azimuth,
            dtype=self._compute,
        )

    def _native_emitter_load(
        self,
        run: ChannelResult,
        owner: int,
        exciting: Any,
        responses: list[EmbeddedDipoleResponse],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Local lossless-source flux, summed about the containing body centre."""
        if self._emitter_maps is None:
            # Native interface/reaction arrays are host-owned. Keep this tiny
            # fixed-degree contraction beside them, avoiding a device round trip.
            self._emitter_maps = prepare_load_contractions(1, accum_dtype=self._accum)
        points = np.array([response.local_source.position for response in responses])
        regular = spherical_reaction_coefficients(
            points,
            particle=cast(Sphere | LayeredSphere, self._particles[owner]),
            incident=asnumpy(exciting),
            wavelength=self._config.wavelength,
            n_medium=self._config.n_medium,
            incident_lmax=self._receiving_lmax,
            receiving_lmax=2,
            source_responses=responses,
            accum_dtype=self._accum,
        )
        radiation = np.concatenate(
            [response.local_source.outgoing_coeffs(dtype=self._compute) for response in responses]
        )
        local_n = np.array([response.local_source.medium_n for response in responses])
        force = np.zeros(3, dtype=self._accum.type(0).real.dtype)
        torque = np.zeros_like(force)
        for material in np.unique(local_n):
            selected = local_n == material
            f, t = self._emitter_maps.apply(
                regular[selected],
                radiation[selected],
                k=float(run.k0 * material.real),
                n_medium=material,
            )
            force += f.sum(axis=0)
            torque += (t + np.cross(points[selected] - self._particles.positions[owner], f)).sum(
                axis=0
            )
        return force, torque

    def _enclosed_emission(
        self, run: ChannelResult, placement: DipolePlacement, q: np.ndarray | None
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Regular excitation and outgoing emission at host-matched boundaries.

        Enclosed sources have no material response of their own. Recenter
        their radiation separately from the solved particle coefficients and
        exclude the entire central expansion when receiving periodic images.
        """
        enclosures = {}
        periodic = self._periodic
        for owner in np.intersect1d(self.particle_indices, placement.matched_enclosing_particles):
            outside, enclosed, _ = placement.partition_host_enclosures(
                np.array([owner]),
                lattice=None if periodic is None else periodic.lattice,
                k_parallel=q,
            )
            if self._load_scope == "particle" and np.any(enclosed.dipole_moments_array() != 0):
                raise ValueError(
                    "Material-only recoil-partition for an ideal point emitter requires a "
                    "nonabsorbing local material; use load_scope='particle_and_emitters' "
                    "for the combined load"
                )
            point = self._particles.positions[owner : owner + 1]
            radiation = _dipole_expansion_coefficients(
                receiver_positions=point,
                source_positions=enclosed.source_positions(),
                moments=enclosed.dipole_moments_array(),
                lmax=self._receiving_lmax,
                k_medium=run.k,
                k0=run.k0,
                inward=False,
                dtype=self._compute,
            )[0]
            regular = self._incident(run, outside, point, q).astype(self._accum)
            if periodic is not None:
                assert q is not None
                regular += apply_periodic_reception(
                    point,
                    point,
                    radiation[None],
                    lmax_in=self._receiving_lmax,
                    lmax_out=self._receiving_lmax,
                    k=run.k,
                    periodic=periodic,
                    k_parallel=q,
                    exclude_self=True,
                    compute_dtype=self._compute,
                    accum_dtype=self._accum,
                    backend=self._backend,
                )
            # Keep coefficient rows, not outside-source geometry per body.
            enclosures[int(owner)] = regular[0], radiation
        return enclosures

    def compute(
        self,
        run: ChannelResult,
        *,
        torque_origins: np.ndarray | None = None,
        reaction_lmax: int | None = None,
    ) -> OpticalForceTorque:
        """Calculate loads for a channel of the prepared experiment.

        The preparation fixes selection, receiving order and load scope.
        ``reaction_lmax`` can refine a native emitter's interface response
        for material-only loads, defaulting to solved order L+1. This leaves
        the scattering solution and external receiving order unchanged.
        Supply ``torque_origins`` to report moments about different points.
        """
        if run.config is not self._config or run.particles is not self._particles:
            raise ValueError(
                "Prepared force reception requires the same configuration and particle collection"
            )
        reaction_order = (
            self._config.lmax + 1
            if reaction_lmax is None
            else _validated_int("reaction_lmax", reaction_lmax, minimum=self._config.lmax)
        )
        indices = self.particle_indices
        periodic = self._periodic
        q = None if periodic is None else periodic_source_k_parallel(periodic, run.source)
        source = run.source
        placement = None
        native_groups: tuple[PlacedDipole, ...] = ()
        if isinstance(source, (DipoleSource, DipoleCollection)):
            placement = (
                run._dipole_source.placement
                if run._dipole_source is not None
                else locate_dipole_source(
                    self._particles,
                    source,
                    lattice=None if periodic is None else periodic.lattice,
                    k_parallel=q,
                )
            )
            if self._load_scope == "particle":
                native_groups = placement.embedded_groups(
                    indices, lattice=None if periodic is None else periodic.lattice, k_parallel=q
                )
                if any(
                    placement.local_refractive_indices[item.emitter_index].imag != 0
                    for item in native_groups
                ):
                    raise ValueError(
                        "Material-only recoil-partition for an ideal point emitter requires a "
                        "nonabsorbing local material; use load_scope='particle_and_emitters' "
                        "for the combined load"
                    )
            # Interface-dressed native emission is already in run.coeffs.
            source = placement.host_source
        xp = self._xp
        native_responses: dict[int, list[EmbeddedDipoleResponse]] = {}
        for item in native_groups:
            native_responses.setdefault(item.particle_index, []).append(
                prepare_embedded_dipole(item.particle, item.local_source, lmax=reaction_order)
            )
        emitter_loads: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        outgoing = xp.asarray(run.coeffs, dtype=self._compute)
        matched = {}
        if self._surface_maps is None and placement is not None and placement.matched:
            if self._load_scope == "particle_and_emitters":
                matched = self._host_enclosure_loads(run, placement, q)
            else:
                # An optically absent, lossless body has no material load.
                # The enclosing flux belongs entirely to its impressed emitters.
                matched = {
                    owner: (np.zeros(3), np.zeros(3))
                    for owner in placement.matched_enclosing_particles
                }
        force = np.empty((len(indices), 3), dtype=self._accum.type(0).real.dtype)
        torque = np.empty_like(force)
        for owner, (f, t) in matched.items():
            force[indices == owner], torque[indices == owner] = f, t
        active_rows = np.flatnonzero(~np.isin(indices, tuple(matched)))
        receiving_indices = indices[active_rows]
        enclosures = (
            self._enclosed_emission(run, placement, q)
            if self._surface_maps is not None and placement is not None
            else {}
        )

        def incident(owners):
            positions = self._particles.positions[owners]
            if not enclosures:
                return self._incident(run, source, positions, q)
            values = np.empty((len(owners), n_modes(self._receiving_lmax)), dtype=self._accum)
            ordinary = ~np.isin(owners, tuple(enclosures))
            if np.any(ordinary):
                values[ordinary] = self._incident(run, source, positions[ordinary], q)
            for owner in np.intersect1d(owners, tuple(enclosures)):
                values[owners == owner] = enclosures[owner][0]
            return values

        periodic_incident = None
        if periodic is not None and isinstance(source, (DipoleSource, DipoleCollection)):
            periodic_incident = incident(receiving_indices)

        def consume(rows: slice | np.ndarray, received: Any) -> None:
            output_rows = active_rows[rows]
            owners = indices[output_rows]
            exciting = (
                periodic_incident[rows] if periodic_incident is not None else incident(owners)
            )
            exciting = xp.asarray(exciting, dtype=self._accum) + xp.asarray(
                received, dtype=self._accum
            )
            if self._surface_maps is None:
                assert self._maps is not None
                regular = exciting.reshape(len(owners), 2, -1)[
                    :, :, : n_scalar(self._config.lmax + 1)
                ].reshape(len(owners), -1)
                local_force, local_torque = self._maps.apply(
                    regular,
                    outgoing[owners],
                    k=float(complex(run.k).real),
                    n_medium=self._config.n_medium,
                )
            else:
                maps, radiation = self._surface_maps, outgoing[owners]
                enclosed = np.intersect1d(owners, tuple(enclosures))
                if len(enclosed):
                    if self._enclosed_surface_maps is None:
                        self._enclosed_surface_maps = self._surface_plan(self._receiving_lmax)
                    maps = self._enclosed_surface_maps
                    radiation = xp.zeros_like(exciting)
                    radiation.reshape(len(owners), 2, -1)[:, :, : n_scalar(self._config.lmax)] = (
                        outgoing[owners].reshape(len(owners), 2, -1)
                    )
                    for owner in enclosed:
                        radiation[owners == owner] += xp.asarray(enclosures[owner][1])
                local_force, local_torque = maps.apply(
                    exciting, radiation, radii=self._particles.circumscribing_radii[owners]
                )
            force[output_rows], torque[output_rows] = asnumpy(local_force), asnumpy(local_torque)
            if not native_responses:
                return
            for row in np.flatnonzero(np.isin(owners, tuple(native_responses))):
                owner = int(owners[row])
                if owner not in emitter_loads:
                    emitter_loads[owner] = self._native_emitter_load(
                        run, owner, exciting[row], native_responses[owner]
                    )
                f, t = emitter_loads[owner]
                force[output_rows[row]] -= f
                torque[output_rows[row]] -= t

        if periodic is None and len(receiving_indices):
            assert self._reception is not None
            self._reception.visit_batches(
                outgoing, receiving_indices, consume, batch_size=self._batch_size
            )
        elif periodic is not None and len(receiving_indices):
            assert q is not None
            # One scan/source aggregation over all selected points preserves
            # Rayleigh scaling. Only the small force contractions are chunked.
            received = apply_periodic_reception(
                self._particles.positions[receiving_indices],
                self._particles.positions,
                run.coeffs,
                lmax_out=self._receiving_lmax,
                lmax_in=self._config.lmax,
                k=run.k,
                periodic=periodic,
                k_parallel=q,
                exclude_self=True,
                circumscribing_radii=self._particles.circumscribing_radii,
                compute_dtype=self._compute,
                accum_dtype=self._accum,
                backend=self._backend,
                point_batch_size=self._batch_size,
            )
            for start in range(0, len(receiving_indices), self._batch_size):
                rows = slice(start, min(start + self._batch_size, len(receiving_indices)))
                consume(rows, received[rows])
        result = OpticalForceTorque(
            particle_indices=indices,
            force=force,
            torque=torque,
            torque_origins=self._particles.positions[indices].copy(),
            n_medium=complex(self._config.n_medium),
            outgoing_lmax=self._config.lmax,
            exciting_lmax=self._receiving_lmax,
            compute_dtype=self._compute.name,
            accum_dtype=self._accum.name,
            reception=self._method,
            k_parallel=None if q is None else q.copy(),
            unit_cell_area=None if periodic is None else float(periodic.lattice.area),
            load_scope=self._load_scope,
            reaction_lmax=reaction_order if native_groups else None,
            boundary_radii=(
                None
                if self._surface_maps is None
                else self._particles.circumscribing_radii[indices].copy()
            ),
            enclosed_source_lmax=self._receiving_lmax if enclosures else None,
        )
        return result if torque_origins is None else result.about_origin(torque_origins)


def prepare_force_torque(
    run: ChannelResult,
    *,
    particle_indices: np.ndarray | None = None,
    batch_size: int = 128,
    reception: ReceptionMethod | None = None,
    load_scope: LoadScope = "particle",
    field_lmax: int | None = None,
) -> PreparedForceTorque:
    """Prepare repeated force and torque queries on the same particle geometry.

    Choose the particles, load scope and regular-field order here, then call
    ``compute`` for each matching solved channel. Finite receiving tables are
    reused. Periodic calls reuse load maps and selection while preparing
    reception for the current source's Bloch vector.
    """
    return PreparedForceTorque(
        run,
        particle_indices=particle_indices,
        batch_size=batch_size,
        reception=reception,
        load_scope=load_scope,
        field_lmax=field_lmax,
    )


def compute_force_torque(
    run: ChannelResult,
    *,
    particle_indices: np.ndarray | None = None,
    torque_origins: np.ndarray | None = None,
    batch_size: int = 128,
    reception: ReceptionMethod | None = None,
    load_scope: LoadScope = "particle",
    reaction_lmax: int | None = None,
    field_lmax: int | None = None,
) -> OpticalForceTorque:
    """Calculate the time-averaged optical load on selected particles.

    Return one force and torque vector per selected particle, preserving
    selection order and repeats. Torque defaults to each expansion centre;
    ``torque_origins`` accepts a common point or one per selected particle.
    Use the result's ``in_si`` method for explicit length and field scales.

    The default ``load_scope="particle"`` describes material alone. Use
    ``"particle_and_emitters"`` for the combined load of each body and its
    enclosed prescribed sources. Material-only separation requires lossless
    immediate source material; other layers and the exterior may absorb.
    Absorbing-host targets require actual native spherical boundaries.
    All loads use the same Minkowski electromagnetic stress definition.

    ``field_lmax`` receives the regular field through at least L+1 and defaults
    to that order. It also resolves recentered host-matched emission in an
    absorbing host. Higher degrees can refine transmitted emitter reaction
    even in a lossless exterior. ``reaction_lmax`` separately refines the
    native emitter/interface response for material-only loads and defaults
    independently to L+1. Neither control changes the solved outgoing order L.

    Minimal-retention channels contain the required solution data. For another
    channel of the same experiment, reuse ``prepare_force_torque``. Reception
    follows the solve method unless ``reception`` selects another compatible
    method; that choice does not repair errors in the solved coefficients.
    """
    return prepare_force_torque(
        run,
        particle_indices=particle_indices,
        batch_size=batch_size,
        reception=reception,
        load_scope=load_scope,
        field_lmax=field_lmax,
    ).compute(run, torque_origins=torque_origins, reaction_lmax=reaction_lmax)


__all__ = [
    "OpticalForceTorque",
    "PreparedForceTorque",
    "compute_force_torque",
    "prepare_force_torque",
]
