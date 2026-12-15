"""Particle loads, Bloch boundaries and per-cell momentum balance."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from numpy.testing import assert_allclose

import pyceles as pcl


def _periodic_run(method="ewald", backend="numpy", source=None, particles=None, k_parallel=None):
    config = pcl.SimulationConfig(
        wavelength=1.0,
        n_medium=1.33,
        lmax=2,
        solver_method="direct",
        operator_backend=backend,
        periodic=pcl.PeriodicSpec(
            pcl.RectangularLattice2D(1.3, 1.2),
            options=pcl.PeriodicOptions(
                method=method,
                shell_tolerance=1e-9,
                # Automatic plan selection has separate numerical tests.
                eta=np.sqrt(np.pi / (1.3 * 1.2)),
                real_shells=8,
                reciprocal_shells=16,
            ),
            k_parallel=k_parallel,
        ),
        polar_angles=np.linspace(0, np.pi, 17),
        azimuthal_angles=np.arange(16) * np.pi / 8,
        verbose=False,
    )
    if particles is None:
        particles = [
            pcl.Sphere((0.2, 0.3, 0), 0.06, 1.8 + 0.05j),
            pcl.Sphere((0.6, 0.7, 1.6), 0.065, 1.7 + 0.03j),
            pcl.Sphere((0.4, 0.6, 3.2), 0.055, 1.9 + 0.04j),
        ]
    if source is None:
        source = pcl.PlaneWave(
            1.0, medium_n=1.33, polarization=(0.6, 0.8j), polar_angle=0.2, azimuthal_angle=0.4
        )
    return pcl.Simulation(config, particles=particles).run(source, include_farfield=False)


def _surface_load(run, particle_index, radius=0.11):
    """Integrate exterior stress independently of the coefficient contractions."""
    mu, w = leggauss(12)
    phi = np.arange(24) * np.pi / 12
    st = np.sqrt(1 - mu**2)[:, None]
    normal = np.stack(
        np.broadcast_arrays(st * np.cos(phi), st * np.sin(phi), mu[:, None]), axis=-1
    ).reshape(-1, 3)
    points = run.positions[particle_index] + radius * normal
    weight = np.repeat(w, len(phi)) * np.pi / 12 * radius**2
    fields = pcl.compute_periodic_near_field(run, points=points, show_progress=False)
    e, h = fields.E_total, fields.H_total
    n2 = run.config.n_medium.real**2
    energy = n2 * (abs(e) ** 2).sum(axis=1) + (abs(h) ** 2).sum(axis=1)
    traction = (
        0.5
        * np.real(
            n2 * e * (e.conj() * normal).sum(axis=1)[:, None]
            + h * (h.conj() * normal).sum(axis=1)[:, None]
            - 0.5 * energy[:, None] * normal
        )
        * weight[:, None]
    )
    return traction.sum(axis=0), np.cross(radius * normal, traction).sum(axis=0)


@pytest.fixture(scope="module")
def periodic_mechanics_reference():
    return _periodic_run()


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("method", ["ewald", "rayleigh"])
def test_periodic_loads_match_backend_reference_and_cell_momentum_balance(
    periodic_mechanics_reference, backend, method, request
):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    reference = periodic_mechanics_reference
    expected = pcl.compute_force_torque(reference)
    run = reference if (method, backend) == ("ewald", "numpy") else _periodic_run(method, backend)
    actual = pcl.compute_force_torque(run, batch_size=2)
    assert_allclose(actual.force, expected.force, rtol=2e-7, atol=2e-11)
    assert_allclose(actual.torque, expected.torque, rtol=2e-7, atol=2e-11)
    assert actual.unit_cell_area == 1.3 * 1.2
    assert actual.k_parallel is not None and run.periodic is not None
    assert_allclose(actual.k_parallel, run.periodic.incident_k_parallel)
    orders = run.periodic
    k = run.k.real
    incoming = (
        np.r_[
            orders.incident_k_parallel,
            np.sqrt(k * k - np.dot(orders.incident_k_parallel, orders.incident_k_parallel)),
        ]
        / k
    )
    reflected = np.column_stack((orders.order_k_parallel, -orders.order_kz.real)) / k
    transmitted = np.column_stack((orders.order_k_parallel, orders.order_kz.real)) / k
    momentum_out = (
        orders.reflected_flux_per_order[:, None] * reflected
        + orders.transmitted_flux_per_order[:, None] * transmitted
    ).sum(axis=0)
    flux_force = (
        run.config.n_medium.real
        * orders.unit_cell_area
        * (orders.incident_flux * incoming - momentum_out)
    )
    assert_allclose(actual.force.sum(axis=0), flux_force, rtol=2e-7, atol=3e-11)


def test_periodic_local_stress_torque_and_wrap_invariance(periodic_mechanics_reference):
    run = periodic_mechanics_reference
    loads = pcl.compute_force_torque(run)
    force, torque = _surface_load(run, 1)
    assert_allclose(force, loads.force[1], rtol=3e-7, atol=3e-11)
    assert_allclose(torque, loads.torque[1], rtol=3e-7, atol=3e-11)
    shifted = [
        replace(particle, position=tuple(np.asarray(particle.position) + np.array([1.3, 0, 0])))
        for particle in run.particles
    ]
    other = _periodic_run(particles=shifted)
    translated = pcl.compute_force_torque(other)
    assert_allclose(translated.force, loads.force, rtol=3e-8, atol=2e-12)
    assert_allclose(translated.torque, loads.torque, rtol=3e-8, atol=2e-12)


def test_periodic_preparation_resolves_bloch_vector_for_each_channel(periodic_mechanics_reference):
    first = periodic_mechanics_reference
    simulation = pcl.Simulation(first.config, particles=first.particles)
    base = simulation.run(first.source, include_farfield=False)
    prepared = pcl.prepare_force_torque(base)
    second = simulation.run(replace(first.source, polar_angle=0.32), include_farfield=False)
    actual = prepared.compute(second)
    expected = pcl.compute_force_torque(second)
    base_q = prepared.compute(base).k_parallel
    assert actual.k_parallel is not None and base_q is not None
    assert not np.array_equal(actual.k_parallel, base_q)
    assert_allclose(actual.force, expected.force, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["ewald", "rayleigh"])
def test_periodic_embedded_emission_is_received_once_without_source_partition(method):
    particles = [
        pcl.Sphere((0.2, 0.3, 0), 0.06, 1.8 + 0.05j),
        pcl.Sphere((0.6, 0.7, 1.6), 0.065, 1.7 + 0.03j),
    ]
    source = pcl.DipoleCollection(
        1.0,
        medium_n=1.33,
        positions=np.array([[0.2, 0.3, 0], [0.8, 0.8, -0.4]]),
        dipole_moments=np.array([[1e-20, 0, 0], [0, 1e-20, 0]]),
    )
    run = _periodic_run(method=method, source=source, particles=particles)
    with pytest.raises(ValueError, match="recoil-partition"):
        pcl.compute_force_torque(run)
    target = np.array([1])
    actual = pcl.compute_force_torque(run, particle_indices=target)
    uncached = pcl.compute_force_torque(replace(run), particle_indices=target)
    assert_allclose(actual.force, uncached.force, rtol=2e-12, atol=0)
    assert_allclose(actual.torque, uncached.torque, rtol=2e-12, atol=0)
    ewald = pcl.compute_force_torque(run, particle_indices=target, reception="ewald")
    assert_allclose(actual.force, ewald.force, rtol=3e-7, atol=0)


def test_periodic_emitter_enclosure_and_passive_target_match_surface_stress():
    particles = [
        pcl.Sphere((0.2, 0.3, 0), 0.06, 1.8 + 0.05j),
        pcl.Sphere((0.6, 0.7, 1.6), 0.065, 1.7 + 0.03j),
    ]
    q = (0.23, -0.17)
    source = pcl.DipoleCollection(
        1.0,
        medium_n=1.33,
        positions=np.array([[0.212, 0.309, 0.006], [0.8, 0.8, -0.4]]),
        dipole_moments=1e-20 * np.array([[1, 0.3j, 0.2], [0, 0.8, 0.2j]]),
    )
    run = _periodic_run(source=source, particles=particles, k_parallel=q)
    with pytest.raises(ValueError, match="recoil-partition"):
        pcl.compute_force_torque(run)

    loads = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    assert loads.load_scope == "particle_and_emitters"
    assert loads.k_parallel is not None
    assert_allclose(loads.k_parallel, q, rtol=0, atol=0)
    for index in (0, 1):
        # The first surface encloses the native body and its impressed emitter;
        # the second encloses only a passive target. Host dipoles stay outside.
        force, torque = _surface_load(run, index)
        for actual, expected in ((loads.force[index], force), (loads.torque[index], torque)):
            scale = np.linalg.norm(expected)
            assert scale > 0
            assert np.linalg.norm(actual - expected) / scale < 3e-7

    particle_only = pcl.compute_force_torque(run, particle_indices=np.array([1]))
    assert particle_only.load_scope == "particle"
    assert_allclose(particle_only.force[0], loads.force[1], rtol=2e-12, atol=0)
    assert_allclose(particle_only.torque[0], loads.torque[1], rtol=2e-12, atol=0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("method", ["ewald", "rayleigh"])
def test_matched_periodic_enclosure_loads_include_other_cells_and_match_surface(
    method, backend, request
):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    particles = [
        pcl.LayeredSphere((0.2, 0.3, 0), (0.03, 0.06), (1.33, 1.33)),
        pcl.Sphere((0.6, 0.7, 1.6), 0.065, 1.7 + 0.03j),
    ]
    # The contained emitter is supplied in another cell, away from its centre.
    source = pcl.DipoleCollection(
        1.0,
        medium_n=1.33,
        positions=np.array([[0.212 + 1.3, 0.309 - 1.2, 0.006], [0.8, 0.8, -0.4]]),
        dipole_moments=1e-20 * np.array([[1, 0.3j, 0.2], [0, 0.8, 0.2j]]),
    )
    run = _periodic_run(
        method=method, backend=backend, particles=particles, source=source, k_parallel=(0.23, -0.17)
    )
    loads = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    f, t = _surface_load(run, 0)
    assert np.linalg.norm(loads.force[0] - f) / np.linalg.norm(f) < 4e-7
    assert np.linalg.norm(loads.torque[0] - t) / np.linalg.norm(t) < 4e-7
    material = pcl.compute_force_torque(run)
    assert_allclose(material.force[0], 0, atol=0)
    assert_allclose(material.torque[0], 0, atol=0)
    assert_allclose(material.force[1], loads.force[1], rtol=2e-12, atol=0)
    assert_allclose(material.torque[1], loads.torque[1], rtol=2e-12, atol=0)
