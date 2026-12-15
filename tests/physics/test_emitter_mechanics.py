"""Material/source momentum partition and local lossless cavity balances."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pyceles as pcl
from pyceles.core.optical_mechanics import prepare_load_contractions
from pyceles.core.svwf import expansion_fields


def test_coherent_dipoles_exchange_force_and_balance_directional_radiation():
    host, wavelength, spacing = 1.33, 1.0, 0.3
    k0, k = 2 * np.pi / wavelength, 2 * np.pi * host / wavelength
    mu, weights = np.polynomial.legendre.leggauss(24)
    phi = np.arange(48) * np.pi / 24
    directions = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - mu[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - mu[:, None] ** 2) * np.sin(phi),
            mu[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    solid_angle = np.repeat(weights, len(phi)) * np.pi / 24
    maps = prepare_load_contractions(1)
    for relative_phase in (1, 1j):
        sources = [
            pcl.DipoleSource(
                wavelength, medium_n=host, position=(x, 0, 0), dipole_moment=(0, amplitude, 0)
            )
            for x, amplitude in ((0, 1), (spacing, relative_phase))
        ]
        forces = []
        for target, other in ((sources[0], sources[1]), (sources[1], sources[0])):
            regular = other.incident_coeffs(target.source_positions(), 2)
            force, _ = maps.apply(regular, target.outgoing_coeffs(), k=k, n_medium=host)
            forces.append(force[0])
        assert np.linalg.norm(forces[0]) > 0
        # Independent far-zone electric dipole pattern and array factor.
        amplitude = 1 + relative_phase * np.exp(-1j * k * spacing * directions[:, 0])
        intensity = k0**4 / (16 * np.pi**2) * (1 - directions[:, 1] ** 2) * abs(amplitude) ** 2
        expected = (
            -(host**2) / 2 * np.sum(solid_angle[:, None] * intensity[:, None] * directions, axis=0)
        )
        assert_allclose(
            np.sum(forces, axis=0), expected, atol=2e-12 * np.linalg.norm(forces[0]), rtol=2e-12
        )
        if relative_phase == 1:
            assert_allclose(forces[0], -forces[1], rtol=2e-12, atol=2e-12)
        else:
            assert np.linalg.norm(expected) > 0.1 * np.linalg.norm(forces[0])


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("compute_dtype", ["complex64", "complex128"])
def test_lossless_core_absorbing_shell_material_torque_equals_absorbed_spin(
    backend, compute_dtype, request
):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    particle = pcl.LayeredSphere((0, 0, 0), (0.06, 0.11), (1.6, 1.8 + 0.2j))
    config = pcl.SimulationConfig(
        wavelength=1,
        n_medium=1.33,
        lmax=3,
        operator_backend=backend,
        compute_dtype=compute_dtype,
        accum_dtype="complex128",
        solver_method="direct",
        verbose=False,
    )
    source = pcl.DipoleSource(1, medium_n=1.33, dipole_moment=(1, 1j, 0))
    run = pcl.Simulation(config, particles=[particle]).run(
        source, include_farfield=False, retention=pcl.ResultRetention.minimal()
    )
    material = pcl.compute_force_torque(run)
    combined = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    work = pcl.compute_dipole_source_work(run)
    mu, weights = np.polynomial.legendre.leggauss(12)
    phi = np.arange(24) * np.pi / 12
    normals = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - mu[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - mu[:, None] ** 2) * np.sin(phi),
            mu[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    surface_weights = np.repeat(weights, len(phi)) * np.pi / 12 * 0.2**2
    e, h = expansion_fields(
        0.2 * normals,
        centre=np.zeros(3),
        regular=np.zeros_like(run.coeffs[0]),
        outgoing=run.coeffs[0],
        k=run.k,
        n=1.33,
        lmax=config.lmax,
    )
    outward_power = 0.5 * np.sum(
        surface_weights * np.sum(np.cross(e, h.conj()).real * normals, axis=1)
    )
    absorbed = work.power_total[0] - outward_power
    assert absorbed > 0
    assert material.torque[0, 2] > 0
    tolerance = 2e-6 if compute_dtype == "complex64" else 2e-12
    assert_allclose(material.torque[0, 2], absorbed / run.k0, rtol=tolerance)
    assert_allclose(combined.torque[0, 2], -outward_power / run.k0, rtol=2e-12)
    assert_allclose(material.force, 0, atol=2e-12 * run.k0 * abs(combined.torque[0, 2]))
    assert material.reaction_lmax == config.lmax + 1
    # The source/interface cache is optional; current coefficients remain the
    # authoritative solution and survive both scopes and repeated queries.
    uncached = pcl.compute_force_torque(replace(run), reaction_lmax=5)
    assert_allclose(uncached.torque, material.torque, rtol=2e-12, atol=1e-13)


@pytest.mark.parametrize("method", ["finite", "ewald", "rayleigh"])
@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_native_material_loads_preserve_coherence_selection_and_periodic_representatives(
    method, backend, request
):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    q, shift = np.array([0.23, -0.17]), np.array([1.3, -1.2, 0])
    periodic = (
        None
        if method == "finite"
        else pcl.PeriodicSpec(
            pcl.RectangularLattice2D(1.3, 1.2),
            k_parallel=(float(q[0]), float(q[1])),
            # Keep these coherence checks focused on source and load handling;
            # automatic Ewald selection is exercised separately.
            options=pcl.PeriodicOptions(
                method=method,
                shell_tolerance=1e-10,
                eta=np.sqrt(np.pi / (1.3 * 1.2)),
                real_shells=9,
                reciprocal_shells=16,
            ),
        )
    )
    if periodic is None:
        shift[:] = 0
    point = np.array([0.012, 0.007, 0.003])
    moments = np.array([[1, 0.3j, 0.2], [0.2j, 0.4, 0.1]])
    extra_point, extra_moment = np.array([0.095, 0, 0]), np.array([0.2, 0.3j, 0.1])
    config = pcl.SimulationConfig(
        wavelength=1,
        n_medium=1.33,
        lmax=2,
        periodic=periodic,
        operator_backend=backend,
        solver_method="direct",
        radial_lut_dr=1 / 16384,
        verbose=False,
    )
    simulation = pcl.Simulation(
        config,
        particles=[
            pcl.LayeredSphere((0, 0, 0), (0.04, 0.075, 0.11), (1.6, 1.8 + 0.1j, 1.7)),
            pcl.Sphere((0.4, 0.3, 1.6), 0.06, 1.8 + 0.05j),
        ],
    )
    split = pcl.DipoleCollection(
        1,
        medium_n=1.33,
        positions=np.stack((point, point + shift, extra_point)),
        dipole_moments=np.vstack(
            (moments[0], moments[1] * np.exp(1j * (shift[:2] @ q)), extra_moment)
        ),
    )
    grouped = pcl.DipoleCollection(
        1,
        medium_n=1.33,
        positions=np.stack((point, extra_point)),
        dipole_moments=np.stack((moments.sum(axis=0), extra_moment)),
    )
    first = simulation.run(split, include_farfield=False, retention=pcl.ResultRetention.minimal())
    second = simulation.run(grouped, include_farfield=False)
    original = first.coeffs.copy()
    plan = pcl.prepare_force_torque(first, particle_indices=np.array([1, 0, 0]), batch_size=1)
    actual, expected = plan.compute(first, reaction_lmax=4), plan.compute(second, reaction_lmax=4)
    for values, reference in ((actual.force, expected.force), (actual.torque, expected.torque)):
        assert_allclose(values, reference, rtol=2e-12, atol=2e-12 * np.linalg.norm(reference))
        # GPU periodic reductions can differ in their last bits between rows.
        roundoff = 32 * np.finfo(float).eps
        assert_allclose(
            values[1], values[2], rtol=roundoff, atol=roundoff * np.linalg.norm(reference)
        )
    assert_allclose(first.coeffs, original, rtol=0, atol=0)
    combined = pcl.compute_force_torque(
        first, particle_indices=np.array([1]), load_scope="particle_and_emitters"
    )
    assert_allclose(actual.force[0], combined.force[0], rtol=2e-12, atol=1e-13)
    assert actual.to_mapping()["reaction_lmax"] == 4
    refined = plan.compute(second, reaction_lmax=5)
    assert refined.reaction_lmax == 5 and refined.exciting_lmax == 3


def test_canceled_coherent_group_has_no_lossy_point_partition_to_subtract():
    source = pcl.DipoleCollection(
        1,
        medium_n=1.33,
        positions=np.zeros((2, 3)),
        dipole_moments=np.array(((1, 1j, 0), (-1, -1j, 0))),
    )
    run = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=1, n_medium=1.33, lmax=2, solver_method="direct", verbose=False
        ),
        particles=[pcl.Sphere((0, 0, 0), 0.1, 1.8 + 0.2j)],
    ).run(source, include_farfield=False)
    loads = pcl.compute_force_torque(run)
    assert_allclose(loads.force, 0, atol=0)
    assert_allclose(loads.torque, 0, atol=0)


def test_centered_rotating_emitter_in_lossless_sphere_has_only_combined_spin_recoil():
    source = pcl.DipoleSource(1, medium_n=1.33, dipole_moment=(1, 1j, 0))
    run = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=1, n_medium=1.33, lmax=2, solver_method="direct", verbose=False
        ),
        particles=[pcl.Sphere((0, 0, 0), 0.1, 1.6)],
    ).run(source, include_farfield=False)
    material = pcl.compute_force_torque(run)
    combined = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    assert combined.torque[0, 2] < 0
    scale = abs(combined.torque[0, 2])
    assert_allclose(combined.force, 0, atol=2e-12 * run.k0 * scale)
    assert_allclose(material.force, 0, atol=2e-12 * run.k0 * scale)
    assert_allclose(material.torque, 0, atol=2e-12 * scale)


def _surface_flux(run, centre, radius, material):
    mu, weights = np.polynomial.legendre.leggauss(16)
    phi = np.arange(32) * np.pi / 16
    normal = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - mu[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - mu[:, None] ** 2) * np.sin(phi),
            mu[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    field = pcl.compute_near_field(run, points=centre + radius * normal, show_progress=False)
    e, h = field.E_total, field.H_total
    pressure = (material**2 * np.sum(abs(e) ** 2, axis=1) + np.sum(abs(h) ** 2, axis=1)) / 2
    traction = (
        0.5
        * (
            material**2 * e * np.sum(e.conj() * normal, axis=1)[:, None]
            + h * np.sum(h.conj() * normal, axis=1)[:, None]
        ).real
        - 0.5 * pressure[:, None] * normal
    )
    weighted = traction * np.repeat(weights, len(phi))[:, None] * np.pi / 16 * radius**2
    return weighted.sum(axis=0), np.cross(radius * normal, weighted).sum(axis=0)


def test_displaced_emitter_material_load_matches_outer_minus_local_field_stress():
    point = np.array([0.018, 0.01, 0.005])
    run = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=1,
            n_medium=1.33,
            lmax=4,
            solver_method="direct",
            radial_lut_dr=1 / 16384,
            verbose=False,
        ),
        particles=[pcl.LayeredSphere((0, 0, 0), (0.06, 0.11), (1.6, 1.8 + 0.1j))],
    ).run(
        pcl.DipoleSource(1, medium_n=1.33, position=tuple(point), dipole_moment=(1, 0.7j, 0.2)),
        include_farfield=False,
    )
    material = pcl.compute_force_torque(run, reaction_lmax=4)
    # Match the native interior reference order, then integrate two different
    # auxiliary source surfaces. No field derivatives or load matrices enter
    # this independent surface reduction.
    outer_f, outer_t = _surface_flux(run, np.zeros(3), 0.125, 1.33)
    for radius in (0.025, 0.03):
        local_f, local_t = _surface_flux(run, point, radius, 1.6)
        expected_f = outer_f - local_f
        expected_t = outer_t - local_t - np.cross(point, local_f)
        assert_allclose(
            material.force[0], expected_f, rtol=2e-8, atol=2e-8 * np.linalg.norm(expected_f)
        )
        assert_allclose(
            material.torque[0], expected_t, rtol=2e-8, atol=2e-8 * np.linalg.norm(expected_t)
        )
    origin = np.array([0.1, -0.15, 0.07])
    shifted = material.about_origin(origin)
    assert_allclose(shifted.torque[0], material.torque[0] - np.cross(origin, material.force[0]))
