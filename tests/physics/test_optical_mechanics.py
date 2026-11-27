"""Optical momentum balance, response generality and force postprocessing."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from numpy.testing import assert_allclose
from scipy.constants import c, epsilon_0

import pyceles as pcl
from pyceles.core.optical_mechanics import prepare_surface_load_contractions
from pyceles.core.tmatrix import mie_ab, particle_T_matrix_block


@pytest.mark.parametrize("absorption", [0.0, 1e-12, 0.08])
def test_regular_plane_wave_flux_equals_momentum_deposited_in_host_volume(absorption):
    # First-principles divergence of the Minkowski stress:
    # div(T)_z = Re(n)^2 Im(k) |E0|^2 exp(-2 Im(k) z).
    host, radius, order = 1.33 + 1j * absorption, 0.35, 12
    source = pcl.PlaneWave(1.0, medium_n=host, polarization=(1j / np.sqrt(2), 1 / np.sqrt(2)))
    exciting = source.incident_coeffs(np.zeros((1, 3)), order)[0]
    maps = prepare_surface_load_contractions(
        0, exciting_lmax=order, radius=radius, wavelength=1.0, n_medium=host
    )
    force, torque = maps.apply(exciting, np.empty(0, dtype=complex))
    k_imag = 2 * np.pi * absorption
    nodes, weights = leggauss(24)
    # Integrate the known one-dimensional disk cross section of the ball;
    # there are no reconstructed fields or surface-stress formulas here.
    volume = (
        np.pi * radius**3 * np.sum(weights * (1 - nodes**2) * np.exp(-2 * k_imag * radius * nodes))
    )
    expected = np.array([0, 0, host.real**2 * k_imag * volume])
    roundoff = 200 * np.finfo(float).eps * host.real**2 * radius**2
    assert_allclose(force, expected, rtol=2e-10, atol=roundoff)
    expected_torque = np.array([0, 0, host.real * host.imag * volume])
    assert_allclose(torque, expected_torque, rtol=2e-10, atol=roundoff * radius)
    # A host-matched absorbing sphere still receives its volume's momentum
    # and spin. This exercises the public actual-boundary path with no scattering.
    config = pcl.SimulationConfig(
        wavelength=1.0, n_medium=host, lmax=2, solver_method="direct", verbose=False
    )
    run = pcl.Simulation(config, particles=[pcl.Sphere((0, 0, 0), radius, host)]).run(
        source, include_farfield=False, retention=pcl.ResultRetention.minimal()
    )
    load = pcl.compute_force_torque(run, field_lmax=order)
    assert_allclose(load.force[0], expected, rtol=2e-10, atol=roundoff)
    assert_allclose(load.torque[0], expected_torque, rtol=2e-10, atol=roundoff * radius)


def _config(**kwargs):
    return pcl.SimulationConfig(
        wavelength=1.0,
        n_medium=1.33,
        lmax=3,
        solver_method="direct",
        radial_lut_dr=1 / 16384,
        polar_angles=np.linspace(0, np.pi, 65),
        azimuthal_angles=np.arange(32) * np.pi / 16,
        verbose=False,
        **kwargs,
    )


def _source():
    return pcl.PlaneWave(
        1.0, medium_n=1.33, polarization=(0.6, 0.8j), polar_angle=0.4, azimuthal_angle=0.3
    )


def _surface_fields(run, centre, radius, *, n_polar):
    mu, w = leggauss(n_polar)
    phi = np.arange(2 * n_polar) * np.pi / n_polar
    transverse = np.sqrt(1 - mu**2)[:, None]
    normals = np.stack(
        np.broadcast_arrays(transverse * np.cos(phi), transverse * np.sin(phi), mu[:, None]),
        axis=-1,
    ).reshape(-1, 3)
    points = centre + radius * normals
    weights = np.repeat(w, len(phi)) * np.pi / n_polar * radius**2
    nf = pcl.compute_near_field(run, points=points, show_progress=False)
    assert not np.any(nf.inside_mask)
    return points, normals, weights, nf.E_total, nf.H_total


def _surface_load(run, centre, radius, *, n_polar, origin=None):
    # Independent field-based Maxwell stress: no angular momentum tables or
    # local receiving coefficients. The surface lies entirely in the host.
    points, normals, weights, e, h = _surface_fields(run, centre, radius, n_polar=n_polar)
    n2 = run.config.n_medium.real**2
    energy = n2 * np.sum(abs(e) ** 2, axis=1) + np.sum(abs(h) ** 2, axis=1)
    traction = (
        0.5
        * np.real(
            n2 * e * np.sum(e.conj() * normals, axis=1)[:, None]
            + h * np.sum(h.conj() * normals, axis=1)[:, None]
            - 0.5 * energy[:, None] * normals
        )
        * weights[:, None]
    )
    origin = centre if origin is None else origin
    return traction.sum(axis=0), np.cross(points - origin, traction).sum(axis=0)


def test_sphere_pressure_and_spin_do_not_require_extra_response_order():
    config = _config()
    particle = pcl.Sphere((0, 0, 0), 0.1, 1.8 + 0.15j)
    source = pcl.PlaneWave(1.0, medium_n=1.33, polarization=(1j / np.sqrt(2), 1 / np.sqrt(2)))
    run = pcl.Simulation(config, particles=[particle]).run(
        source, include_farfield=False, retention=pcl.ResultRetention.minimal()
    )
    loads = pcl.compute_force_torque(run)
    assert loads.outgoing_lmax == config.lmax
    assert loads.exciting_lmax == config.lmax + 1
    assert run.initial_coeffs is None and run.rhs is None
    a, b = mie_ab(config.lmax, run.k, particle.radius, particle.refractive_index, config.n_medium)
    degree = np.arange(1, config.lmax + 1)
    ext = np.sum((2 * degree + 1) * (a[1:] + b[1:]).real)
    sca = np.sum((2 * degree + 1) * (abs(a[1:]) ** 2 + abs(b[1:]) ** 2))
    ell = degree[:-1]
    adjacent = np.sum(
        ell * (ell + 2) / (ell + 1) * (a[1:-1] * a[2:].conj() + b[1:-1] * b[2:].conj()).real
    )
    mixed = np.sum((2 * degree + 1) / (degree * (degree + 1)) * (a[1:] * b[1:].conj()).real)
    pref = 2 * np.pi / run.k.real**2
    expected_force = 0.5 * config.n_medium.real**2 * pref * (ext - 2 * (adjacent + mixed))
    expected_torque = 0.5 * config.n_medium.real**2 * pref * (ext - sca) / run.k.real
    assert_allclose(loads.force[0], [0, 0, expected_force], rtol=2e-12, atol=1e-15)
    assert_allclose(loads.torque[0], [0, 0, expected_torque], rtol=2e-12, atol=1e-15)
    length_unit, field_unit = 1e-6, 1e6
    force_si, torque_si = loads.in_si(length_unit_m=length_unit, field_unit_v_per_m=field_unit)
    intensity = 0.5 * epsilon_0 * c * config.n_medium.real * field_unit**2
    c_pr = pref * (ext - 2 * (adjacent + mixed)) * length_unit**2
    p_abs = intensity * pref * (ext - sca) * length_unit**2
    omega = 2 * np.pi * c / (config.wavelength * length_unit)
    assert_allclose(force_si[0, 2], config.n_medium.real * intensity * c_pr / c, rtol=2e-12)
    assert_allclose(torque_si[0, 2], p_abs / omega, rtol=2e-12)


def test_native_and_dense_imported_sphere_have_identical_loads():
    config = _config()
    sphere = pcl.Sphere((0, 0, 0), 0.08, 1.8 + 0.1j)
    block = particle_T_matrix_block(
        config.lmax, 2 * np.pi * config.n_medium, sphere, config.n_medium
    )
    dense = pcl.TMatrixParticle(sphere.position, sphere.radius, config.lmax, block)
    loads = [
        pcl.compute_force_torque(
            pcl.Simulation(config, particles=[particle]).run(_source(), include_farfield=False)
        )
        for particle in (sphere, dense)
    ]
    assert_allclose(loads[0].force, loads[1].force, rtol=2e-13, atol=1e-15)
    assert_allclose(loads[0].torque, loads[1].torque, rtol=2e-13, atol=1e-15)


def test_five_particle_loads_match_refined_surfaces_and_cluster_momentum_flux():
    positions = np.array(
        [
            [-0.45, -0.15, -0.1],
            [0.45, -0.15, -0.1],
            [0.1, 0.4, 0.12],
            [-0.4, 0.3, 0.35],
            [0.5, 0.25, 0.5],
        ]
    )
    particles = [pcl.Sphere(tuple(position), 0.06, 1.8 + 0.05j) for position in positions]
    run = pcl.Simulation(_config(), particles=particles).run(_source(), include_farfield=False)
    loads = pcl.compute_force_torque(run, batch_size=2)
    for owner in (0, 2):
        coarse = _surface_load(run, positions[owner], 0.11, n_polar=8)
        fine = _surface_load(run, positions[owner], 0.11, n_polar=16)
        assert_allclose(fine[0], loads.force[owner], rtol=2e-6, atol=2e-11)
        assert_allclose(fine[1], loads.torque[owner], rtol=2e-6, atol=2e-11)
        assert (
            np.linalg.norm(fine[0] - loads.force[owner])
            <= np.linalg.norm(coarse[0] - loads.force[owner]) + 2e-11
        )
    origin = np.array([0, 0.1, 0.2])
    force, torque = _surface_load(run, origin, 1.2, n_polar=32)
    assert_allclose(loads.force.sum(axis=0), force, rtol=2e-6, atol=2e-11)
    assert_allclose(loads.about_origin(origin).torque.sum(axis=0), torque, rtol=2e-6, atol=2e-11)


def test_rotated_spheroid_transverse_torque_matches_field_stress():
    particle = pcl.Spheroid(
        (0, 0, 0),
        equatorial_radius=0.045,
        polar_radius=0.075,
        refractive_index=1.8,
        euler_angles=(0, 0.5, 0),
    )
    source = pcl.PlaneWave(1.0, medium_n=1.33, polarization="TM")
    run = pcl.Simulation(_config(), particles=[particle]).run(source, include_farfield=False)
    loads = pcl.compute_force_torque(run)
    force, torque = _surface_load(run, np.zeros(3), 0.13, n_polar=20)
    assert loads.torque[0, 1] > 0  # A prolate particle aligns its long axis with E.
    assert_allclose(loads.force[0], force, rtol=2e-6, atol=2e-11)
    assert_allclose(loads.torque[0], torque, rtol=2e-6, atol=2e-11)


def test_layered_sphere_net_load_matches_host_surface_stress():
    particle = pcl.LayeredSphere((0, 0, 0), (0.06, 0.1), (1.8 + 0.1j, 1.5 + 0.02j))
    run = pcl.Simulation(_config(), particles=[particle]).run(_source(), include_farfield=False)
    loads = pcl.compute_force_torque(run)
    force, torque = _surface_load(run, np.zeros(3), 0.15, n_polar=20)
    assert_allclose(loads.force[0], force, rtol=2e-6, atol=2e-11)
    assert_allclose(loads.torque[0], torque, rtol=2e-6, atol=2e-11)


@pytest.mark.parametrize(
    "particle,matched",
    [
        (pcl.Sphere((0, 0, 0), 0.1, 1.8 + 0.15j), False),
        (pcl.LayeredSphere((0, 0, 0), (0.055, 0.1), (1.8 + 0.1j, 1.5 + 0.02j)), False),
        (pcl.Sphere((0, 0, 0), 0.1, 1.33), True),
        (pcl.LayeredSphere((0, 0, 0), (0.055, 0.1), (1.33, 1.33)), True),
    ],
)
def test_combined_native_emitter_load_matches_exterior_stress_and_radiated_spin(particle, matched):
    # A centred circular electric dipole remains a pure l=1, m=+1 source
    # outside concentric native layers, including absorbing layers. The net
    # enclosure loses angular momentum at the outward radiated rate P/omega.
    source = pcl.DipoleSource(1.0, medium_n=1.33, dipole_moment=(1, 1j, 0))
    run = pcl.Simulation(_config(), particles=[particle]).run(
        source, include_farfield=False, retention=pcl.ResultRetention.minimal()
    )
    if matched:
        material = pcl.compute_force_torque(run)
        assert_allclose(material.force, 0, atol=0)
        assert_allclose(material.torque, 0, atol=0)
    else:
        with pytest.raises(ValueError, match="recoil-partition"):
            pcl.compute_force_torque(run)
    loads = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    assert loads.load_scope == "particle_and_emitters"
    assert loads.torque[0, 2] < 0
    torque_scale = abs(loads.torque[0, 2])
    assert_allclose(loads.force[0], 0, atol=2e-12 * run.k.real * torque_scale)
    assert_allclose(loads.torque[0, :2], 0, atol=2e-12 * torque_scale)
    # Binary radii are exact nodes of the dr=1/16384 outgoing-field LUT.
    # This isolates the spin/stress identity from radial interpolation error.
    for radius in (0.125, 0.25):
        force, torque = _surface_load(run, np.zeros(3), radius, n_polar=12)
        assert_allclose(force, loads.force[0], atol=2e-10 * run.k.real * torque_scale)
        assert_allclose(torque, loads.torque[0], rtol=2e-10, atol=2e-10 * torque_scale)
    _, normals, weights, electric, magnetic = _surface_fields(run, np.zeros(3), 0.25, n_polar=12)
    outward_power = 0.5 * np.sum(
        weights * np.sum(np.cross(electric, magnetic.conj()).real * normals, axis=1)
    )
    assert outward_power > 0
    # These are normalized loads: angular_frequency() is vacuum k0. The SI
    # factors turn this identity into torque_z = -P_out / physical_omega.
    assert_allclose(loads.torque[0, 2], -outward_power / source.angular_frequency(), rtol=2e-10)


def test_displaced_emitter_combined_load_uses_matching_channel_and_exterior_field():
    particles = [
        pcl.LayeredSphere((0, 0, 0), (0.055, 0.1), (1.8 + 0.1j, 1.5 + 0.02j)),
        pcl.Sphere((0.45, 0.15, 0.07), 0.07, 1.7 + 0.04j),
    ]
    source = pcl.DipoleSource(
        1.0,
        medium_n=1.33,
        position=(0.065, 0.01, -0.015),
        dipole_moment=(1, 0.6j, 0.2),
    )
    sim = pcl.Simulation(replace(_config(), lmax=4), particles=particles)
    run = sim.run(source, include_farfield=False, retention=pcl.ResultRetention.minimal())
    plan = pcl.prepare_force_torque(run, load_scope="particle_and_emitters")
    assert plan.load_scope == "particle_and_emitters"
    loads = plan.compute(run)
    uncached = plan.compute(replace(run))
    assert_allclose(uncached.force, loads.force, rtol=2e-12, atol=0)
    assert_allclose(uncached.torque, loads.torque, rtol=2e-12, atol=0)
    assert np.linalg.norm(loads.force[0]) > 0 and np.linalg.norm(loads.torque[0]) > 0
    for radius in (0.13, 0.18):
        force, torque = _surface_load(run, np.zeros(3), radius, n_polar=18)
        assert np.linalg.norm(force - loads.force[0]) < 3e-6 * np.linalg.norm(force)
        assert np.linalg.norm(torque - loads.torque[0]) < 3e-6 * np.linalg.norm(torque)
    # A non-emitting target has the same particle load under either scope.
    passive = pcl.compute_force_torque(run, particle_indices=np.array([1]))
    assert_allclose(passive.force[0], loads.force[1], rtol=2e-13, atol=0)
    assert_allclose(passive.torque[0], loads.torque[1], rtol=2e-13, atol=0)
    scaled = sim.run(
        replace(source, amplitude=2j),
        include_farfield=False,
        retention=pcl.ResultRetention.minimal(),
    )
    again = plan.compute(scaled)
    assert_allclose(again.force, 4 * loads.force, rtol=2e-12, atol=0)
    assert_allclose(again.torque, 4 * loads.torque, rtol=2e-12, atol=0)
    assert loads.about_origin(np.array([0.1, -0.15, 0.07])).load_scope == loads.load_scope


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_matched_enclosures_receive_only_external_excitation_with_multiple_emitters(
    backend, request
):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    particles = [
        pcl.Sphere((0, 0, 0), 0.1, 1.33),
        pcl.LayeredSphere((0.45, 0, 0.03), (0.04, 0.08), (1.33, 1.33)),
        pcl.Sphere((0.15, 0.5, 0.08), 0.065, 1.8 + 0.05j),
    ]
    source = pcl.DipoleCollection(
        1.0,
        medium_n=1.33,
        positions=np.array(
            [[0.02, 0.01, 0], [0.45, 0, 0.03], [-0.3, -0.4, -0.2], [0.015, -0.01, 0.005]]
        ),
        dipole_moments=np.array([[1, 0.4j, 0.2], [1, 1j, 0], [0, 0.4, 0.1j], [0.2, -0.3j, 0.1]]),
    )
    run = pcl.Simulation(replace(_config(), operator_backend=backend), particles=particles).run(
        source, include_farfield=False, retention=pcl.ResultRetention.minimal()
    )
    original = run.coeffs.copy()
    targets = np.array([1, 0, 1, 2])
    prepared = pcl.prepare_force_torque(
        run, particle_indices=targets, load_scope="particle_and_emitters", batch_size=2
    )
    loads = prepared.compute(run)
    uncached = prepared.compute(replace(run))
    assert_allclose(uncached.force, loads.force, rtol=2e-12, atol=0)
    assert_allclose(uncached.torque, loads.torque, rtol=2e-12, atol=0)
    assert_allclose(loads.force[0], loads.force[2], rtol=0, atol=0)
    assert_allclose(run.coeffs, original, rtol=0, atol=0)
    for output, owner in ((0, 1), (1, 0)):
        force, torque = _surface_load(run, np.array(particles[owner].position), 0.25, n_polar=32)
        for actual, expected in ((loads.force[output], force), (loads.torque[output], torque)):
            assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 4e-6
    material = pcl.compute_force_torque(run, particle_indices=targets)
    assert_allclose(material.force[:3], 0, atol=0)
    assert_allclose(material.torque[:3], 0, atol=0)
    assert_allclose(material.force[3], loads.force[3], rtol=2e-13, atol=0)
    assert_allclose(material.torque[3], loads.torque[3], rtol=2e-13, atol=0)
    assert loads.to_mapping()["load_scope"] == "particle_and_emitters"


def test_emitter_load_has_a_continuous_host_matched_limit():
    source = pcl.DipoleSource(
        1.0,
        medium_n=1.33,
        position=(0.01, 0.005, 0.006),
        dipole_moment=(1, 0.4j, 0.2),
    )

    def load(contrast):
        particles = [
            pcl.Sphere((0, 0, 0), 0.1, 1.33 + contrast),
            pcl.Sphere((0.45, 0.15, 0.07), 0.07, 1.7 + 0.04j),
        ]
        run = pcl.Simulation(replace(_config(), lmax=5), particles=particles).run(
            source, include_farfield=False, retention=pcl.ResultRetention.minimal()
        )
        result = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
        return np.r_[result.force.ravel(), result.torque.ravel()]

    matched = load(0)
    errors = [
        np.linalg.norm(load(contrast) - matched) / np.linalg.norm(matched)
        for contrast in (1e-5, 1e-7)
    ]
    assert errors[1] < errors[0] / 50
    assert errors[1] < 1e-6


def test_focused_beam_restores_displacements_and_equilibrium_is_downstream():
    beam = pcl.FocusedLaguerreGaussianBeam(
        1.0, medium_n=1.33, beam_width=1.0, focal_length=1.0, numerical_aperture=1.15
    )
    samples = np.array(
        [[0, 0, 0], [0, 0, 0.1], [0.15, 0, 0], [-0.15, 0, 0], [0, 0.15, 0], [0, -0.15, 0]]
    )
    forces = []
    for count in (65, 129):
        config = replace(_config(), polar_angles=np.linspace(0, np.arcsin(1.15 / 1.33), count))
        sim = pcl.Simulation(config, particles=[pcl.Sphere((0, 0, 0), 0.05, 1.59)])
        first = sim.run(beam, include_farfield=False, retention=pcl.ResultRetention.minimal())
        prepared = pcl.prepare_force_torque(first)
        force = np.stack(
            [
                prepared.compute(
                    sim.run(
                        replace(beam, focal_point=tuple(-point)),
                        include_farfield=False,
                        retention=pcl.ResultRetention.minimal(),
                    )
                ).force[0]
                for point in samples
            ]
        )
        assert force[0, 2] > 0 and force[1, 2] < 0
        assert force[2, 0] < 0 < force[3, 0]
        assert force[4, 1] < 0 < force[5, 1]
        assert_allclose(force[2, 0], -force[3, 0], rtol=2e-12)
        assert_allclose(force[4, 1], -force[5, 1], rtol=2e-12)
        forces.append(force)
    # Source quadrature has its own error control, separate from the exact
    # coefficient contraction. These grids resolve the smooth pupil integral.
    assert_allclose(forces[0], forces[1], rtol=5e-4, atol=1e-13)


def test_reusable_force_preparation_handles_new_channels_and_origin_changes():
    sim = pcl.Simulation(
        _config(),
        particles=[
            pcl.Sphere((-0.2, 0, 0), 0.07, 1.8 + 0.1j),
            pcl.Sphere((0.3, 0.1, 0.1), 0.06, 1.6),
        ],
    )
    channels = sim.run_sources(
        {"first": _source(), "second": replace(_source(), amplitude=2j)}, include_farfield=False
    )
    first = channels["first"]
    plan = pcl.prepare_force_torque(first, particle_indices=np.array([1, 0, 1]), batch_size=1)
    expected = pcl.compute_force_torque(first)
    selected = plan.compute(first)
    assert_allclose(selected.force, expected.force[[1, 0, 1]], rtol=2e-13)
    shifted = selected.about_origin(np.zeros(3))
    assert_allclose(
        shifted.torque, selected.torque + np.cross(selected.torque_origins, selected.force)
    )
    second = channels["second"]
    again = plan.compute(second)
    assert_allclose(again.force, 4 * selected.force, rtol=2e-12, atol=1e-15)
    assert_allclose(again.torque, 4 * selected.torque, rtol=2e-12, atol=1e-15)
    again.force[:] = 0
    assert_allclose(plan.compute(first).force, selected.force, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_backend_force_receives_extra_shell_without_changing_dense_response(backend, request):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    config = _config()
    native = pcl.Sphere((-0.2, 0, 0), 0.07, 1.8 + 0.1j)
    block = particle_T_matrix_block(
        config.lmax, 2 * np.pi * config.n_medium, native, config.n_medium
    )
    particles = [
        pcl.TMatrixParticle(native.position, native.radius, config.lmax, block),
        pcl.PECSphere((0.3, 0.1, 0.1), 0.06),
    ]
    baseline = pcl.Simulation(config, particles=particles).run(_source(), include_farfield=False)
    expected = pcl.compute_force_torque(baseline)
    run = replace(
        baseline, config=replace(config, postprocessing_backend=backend, compute_dtype="complex64")
    )
    actual = pcl.compute_force_torque(run, batch_size=2)
    assert actual.force.dtype == np.float64  # Accumulation remains complex128.
    assert_allclose(actual.force, expected.force, rtol=8e-6, atol=2e-10)
    assert_allclose(actual.torque, expected.torque, rtol=8e-6, atol=2e-10)
