"""Host-shell momentum and spin deposition from Maxwell's equations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pyceles as pcl
from pyceles.core.indexing import n_modes
from pyceles.core.optical_mechanics import prepare_surface_load_contractions
from pyceles.core.sources import Source
from pyceles.core.svwf import expansion_fields
from pyceles.postprocessing.nearfield.initial import compute_initial_field


def _directions(order):
    cosine, weights = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2 * order) * np.pi / order
    transverse = np.sqrt(1 - cosine[:, None] ** 2)
    directions = np.stack(
        np.broadcast_arrays(transverse * np.cos(phi), transverse * np.sin(phi), cosine[:, None]),
        axis=-1,
    ).reshape(-1, 3)
    return directions, np.repeat(weights, len(phi)) * np.pi / order


def _electric_field(run, points, incident):
    # Direct native exterior fields, with no surface-load angular maps, LUT
    # interpolation, interior masks or finite-difference stress divergence.
    electric, _ = expansion_fields(
        points,
        centre=run.positions[0],
        regular=np.zeros_like(run.coeffs[0]),
        outgoing=run.coeffs[0],
        k=run.k,
        n=run.config.n_medium,
        lmax=run.config.lmax,
    )
    if incident is not None:
        # Plane-wave E is analytic; the polarization and wavevector come from
        # the source's canonical homogeneous-wave geometry.
        polar, azimuth = run.config.source_angular_grids()
        initial, _ = compute_initial_field(
            points,
            k=run.k,
            n_medium=run.config.n_medium,
            beam=incident,
            polar_angles=polar,
            azimuthal_angles=azimuth,
            show_progress=False,
        )
        electric += initial
    return electric


def _shell_deposition(run, incident, inner_radius, outer_radius, origin, radial_order, step):
    directions, angular_weights = _directions(radial_order)
    nodes, weights = np.polynomial.legendre.leggauss(radial_order)
    radii = (inner_radius + outer_radius) / 2 + (outer_radius - inner_radius) / 2 * nodes
    weights = (outer_radius - inner_radius) / 2 * weights * radii**2
    points = (run.positions[0] + radii[:, None, None] * directions).reshape(-1, 3)
    volume_weights = (weights[:, None] * angular_weights).reshape(-1)
    electric = _electric_field(run, points, incident)
    gradient = np.empty((*electric.shape, 3), dtype=complex)
    for axis in range(3):
        offset = np.eye(3)[axis] * step
        gradient[:, :, axis] = (
            -_electric_field(run, points + 2 * offset, incident)
            + 8 * _electric_field(run, points + offset, incident)
            - 8 * _electric_field(run, points - offset, incident)
            + _electric_field(run, points - 2 * offset, incident)
        ) / (12 * step)
    absorption = (run.config.n_medium**2).imag / 2
    force_density = absorption * np.einsum("bi,bij->bj", electric.conj(), gradient).imag
    spin_density = absorption * np.cross(electric.conj(), electric).imag
    orbital_density = np.cross(points - origin, force_density)
    return np.array(
        [
            volume_weights @ force_density,
            volume_weights @ (orbital_density + spin_density),
            volume_weights @ orbital_density,
            volume_weights @ spin_density,
        ]
    )


@pytest.mark.parametrize("illumination", ["plane", "embedded"])
def test_spherical_boundary_load_difference_equals_host_shell_absorption(illumination):
    host, centre = 1.33 + 0.08j, np.array([0.02, -0.03, 0.04])
    config = pcl.SimulationConfig(
        wavelength=1, n_medium=host, lmax=4, solver_method="direct", verbose=False
    )
    particle: pcl.Sphere | pcl.LayeredSphere
    source: Source
    incident: Source | None
    if illumination == "plane":
        particle = pcl.Sphere(tuple(centre), 0.1, 1.8 + 0.1j)
        source = pcl.PlaneWave(
            1, medium_n=host, polar_angle=0.4, azimuthal_angle=0.3, polarization=(0.6, 0.8j)
        )
        incident = source
    else:
        particle = pcl.LayeredSphere(tuple(centre), (0.06, 0.1), (1.6, 1.8 + 0.1j))
        source = pcl.DipoleSource(
            1,
            medium_n=host,
            position=tuple(centre + np.array([0.018, 0.01, 0.005])),
            dipole_moment=(1, 0.7j, 0.2),
        )
        # The solved outgoing block already contains dressed emission.
        incident = None
    run = pcl.Simulation(config, particles=[particle]).run(
        source, include_farfield=False, retention=pcl.ResultRetention.minimal()
    )
    field_order, inner_radius, outer_radius = 8, 0.1, 0.21
    origin = centre + np.array([0.15, -0.12, 0.08])
    inner = pcl.compute_force_torque(
        run, field_lmax=field_order, load_scope="particle_and_emitters", torque_origins=origin
    )
    regular = (
        np.zeros(n_modes(field_order), dtype=complex)
        if incident is None
        else incident.incident_coeffs(centre[None], field_order)[0]
    )
    outer_f, outer_t = prepare_surface_load_contractions(
        config.lmax,
        exciting_lmax=field_order,
        radius=outer_radius,
        wavelength=config.wavelength,
        n_medium=host,
    ).apply(regular, run.coeffs[0])
    outer_t += np.cross(centre - origin, outer_f)
    difference = np.array([outer_f - inner.force[0], outer_t - inner.torque[0]])
    # A fourth-order centered derivative balances truncation and roundoff at
    # h ~ eps**(1/5) times the smaller radial/phase length. All samples lie in
    # the homogeneous host, outside the particle and away from its source.
    step = np.finfo(float).eps ** 0.2 * min(inner_radius, 1 / abs(run.k))
    for radial_order in (12, 16):
        deposited = _shell_deposition(
            run, incident, inner_radius, outer_radius, origin, radial_order, step
        )
        for actual, expected in zip(difference, deposited[:2], strict=True):
            assert_allclose(actual, expected, rtol=2e-8, atol=2e-9 * np.linalg.norm(expected))
    # Neither orbital angular momentum nor absorbed spin may be silently
    # omitted from the remote-origin balance.
    assert np.linalg.norm(deposited[2]) > 0.05 * np.linalg.norm(deposited[1])
    assert np.linalg.norm(deposited[3]) > 0.05 * np.linalg.norm(deposited[1])
