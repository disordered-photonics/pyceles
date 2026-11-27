"""External regular excitation and native spherical interior reception."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles.core.indexing import n_modes, n_scalar
from pyceles.core.operators.reception import PairwiseRegularReception
from pyceles.core.particles import LayeredSphere, ParticleCollection, Sphere
from pyceles.core.periodic.reception import apply_periodic_reception
from pyceles.core.periodic.types import PeriodicSpec
from pyceles.core.sources import DipoleCollection, DipoleSource, Source
from pyceles.core.sources.embedded import EmbeddedDipoleResponse, source_expansion_coefficients
from pyceles.core.spherical_response import (
    spherical_material_profile,
    spherical_response_coefficients,
)
from pyceles.core.svwf import expansion_fields
from pyceles.core.translation import translate_coefficients


def spherical_reaction_coefficients(
    points: np.ndarray,
    *,
    particle: Sphere | LayeredSphere,
    incident: np.ndarray,
    wavelength: float,
    n_medium: complex,
    incident_lmax: int,
    receiving_lmax: int,
    source_responses: Iterable[EmbeddedDipoleResponse],
    accum_dtype: npt.DTypeLike = np.complex128,
) -> np.ndarray:
    """Local regular reception with each point's entire bulk source omitted.

    The homogeneous interface response, including the target's own reflection,
    remains. Other emitters add a bare field only in their actual emitting layer.
    Native preparation uses double precision; fixed local receiving order has
    O(lmax**2) storage/work and does not build a full square translation.
    """
    radii, indices = spherical_material_profile(particle, n_medium)
    responses = tuple(source_responses)
    lmax = max((incident_lmax, *(response.lmax for response in responses)))
    regular = np.zeros((len(indices), n_modes(lmax)), dtype=np.complex128)
    outgoing = np.zeros_like(regular)

    def add(target: np.ndarray, values: np.ndarray, order: int) -> None:
        target.reshape(len(indices), 2, -1)[:, :, : n_scalar(order)] += values.reshape(
            len(indices), 2, -1
        )

    # Keep the external field at its receiving order. Refining source-interface
    # reaction must not silently change the globally truncated scattering model.
    transmitted = spherical_response_coefficients(
        wavelength=wavelength, radii=radii, indices=indices, lmax=incident_lmax, incident=incident
    )
    add(regular, transmitted[0], incident_lmax)
    add(outgoing, transmitted[1], incident_lmax)
    for response in responses:
        add(regular, response.regular, response.lmax)
        add(outgoing, response.outgoing, response.lmax)
    regions = np.searchsorted(radii, np.linalg.norm(points - particle.position, axis=1), "right")
    result = np.zeros((len(points), n_modes(receiving_lmax)), dtype=np.complex128)
    for row, (point, region) in enumerate(zip(points, regions, strict=True)):
        k = 2 * np.pi / wavelength * indices[region]
        common = dict(
            lmax_in=lmax,
            lmax_out=receiving_lmax,
            k=k,
            displacement=point - np.asarray(particle.position),
        )
        result[row] = translate_coefficients(regular[region], family="interior", **common)
        if np.any(outgoing[region] != 0):
            result[row] += translate_coefficients(
                outgoing[region], family="outgoing_to_regular", **common
            )
        for response in responses:
            if response.emitter_layer == region and not np.array_equal(
                point, response.local_source.position
            ):
                result[row] += source_expansion_coefficients(
                    response.local_source, centre=point, lmax=receiving_lmax, inward=True
                )
    return np.asarray(result, dtype=accum_dtype)


def exciting_coefficients(
    owners: np.ndarray,
    *,
    particles: ParticleCollection,
    host_source: Source,
    coeffs: np.ndarray,
    k: complex,
    lmax: int,
    lut_dr: float,
    compute_dtype: npt.DTypeLike,
    accum_dtype: npt.DTypeLike,
    backend: str = "numpy",
    periodic: PeriodicSpec | None = None,
    k_parallel: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct b_host + W*a only at the requested particle centres."""
    compute_dtype, accum_dtype = resolve_compute_accum_dtypes(
        compute_dtype=compute_dtype, accum_dtype=accum_dtype
    )
    positions = particles.positions
    if periodic is not None:
        assert k_parallel is not None
        if not isinstance(host_source, (DipoleSource, DipoleCollection)):
            raise TypeError("Rectangular source reception requires electric dipoles")
        incoming = apply_periodic_reception(
            positions[owners],
            host_source.source_positions(),
            host_source.outgoing_coeffs(),
            lmax_out=lmax,
            lmax_in=1,
            k=k,
            periodic=periodic,
            k_parallel=k_parallel,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
            backend=backend,
        )
        incoming += apply_periodic_reception(
            positions[owners],
            positions,
            coeffs,
            lmax_out=lmax,
            lmax_in=lmax,
            k=k,
            periodic=periodic,
            k_parallel=k_parallel,
            exclude_self=True,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
            backend=backend,
            circumscribing_radii=particles.circumscribing_radii,
        )
        return incoming
    incoming = host_source.incident_coeffs(positions[owners], lmax, dtype=compute_dtype).astype(
        accum_dtype
    )
    if len(particles) < 2 or not len(owners):
        return incoming
    reception = PairwiseRegularReception(
        positions,
        lmax_out=lmax,
        lmax_in=lmax,
        k=k,
        lut_dr=lut_dr,
        compute_dtype=compute_dtype,
        accum_dtype=accum_dtype,
        backend=backend,
    )
    incoming += reception.apply(coeffs, owners)
    return incoming


def spherical_exciting_fields(
    points: np.ndarray,
    *,
    particle: Sphere | LayeredSphere,
    incident: np.ndarray,
    wavelength: float,
    n_medium: complex,
    lmax: int,
    compute_dtype: npt.DTypeLike,
    accum_dtype: npt.DTypeLike,
    backend: str = "numpy",
    source_responses: Iterable[EmbeddedDipoleResponse] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Physical internal response to regular excitation and native emission.

    Match the incident field directly, including at material matching and
    scattering zeros. No scattered-to-internal T-entry ratio is required.
    """
    radii, indices = spherical_material_profile(particle, n_medium)
    regular, outgoing = spherical_response_coefficients(
        wavelength=wavelength,
        radii=radii,
        indices=indices,
        lmax=lmax,
        incident=incident,
    )
    regions = np.searchsorted(radii, np.linalg.norm(points - particle.position, axis=1), "right")
    e = np.zeros((len(points), 3), dtype=accum_dtype)
    h = np.zeros_like(e)
    for region in np.unique(regions):
        selected = regions == region
        e[selected], h[selected] = expansion_fields(
            points[selected],
            centre=np.asarray(particle.position),
            regular=regular[region],
            outgoing=outgoing[region],
            k=2 * np.pi / wavelength * indices[region],
            n=indices[region],
            lmax=lmax,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
            backend=backend,
        )
    for response in source_responses:
        regions = np.searchsorted(
            response.radii, np.linalg.norm(points - response.centre, axis=1), "right"
        )
        singular = np.all(points == response.local_source.source_positions()[0], axis=1)
        e[singular], h[singular] = np.nan, np.nan
        for region in np.unique(regions):
            rows = (regions == region) & ~singular
            if not np.any(rows):
                continue
            local_e, local_h = response.region_fields(
                points[rows],
                int(region),
                compute_dtype=compute_dtype,
                accum_dtype=accum_dtype,
                backend=backend,
            )
            e[rows] += local_e
            h[rows] += local_h
    return e, h
