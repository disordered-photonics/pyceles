"""Full multilevel solves followed by selected optical load reconstruction."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pyceles as pcl
from pyceles.core.operators.mlfmm import MLFMMOptions
from pyceles.core.particles import Particle
from pyceles.core.tmatrix import particle_T_matrix_block


def _simulation(backend):
    corners = np.array([[x, y, z] for x in (-8.0, 8.0) for y in (-8.0, 8.0) for z in (-8.0, 8.0)])
    positions = np.vstack(
        [
            corners + offset
            for offset in ([0, 0, 0], [0.4, 0.3, 0.2], [1.0, 0.6, 0.5], [1.2, 1.0, 0.8])
        ]
        + [corners[0] + [[2.2, 0.4, 0.2], [4.6, 0.9, 0.6], [1.2, 2.4, 0.6]]]
    )
    first = pcl.Sphere(tuple(positions[0]), 0.07, 1.8 + 0.03j)
    particles: list[Particle] = [
        pcl.TMatrixParticle(
            first.position, first.radius, 1, particle_T_matrix_block(1, 1.33, first, 1.33)
        ),
        *(pcl.Sphere(tuple(pos), 0.07, 1.8 + 0.03j) for pos in positions[1:]),
    ]
    return pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=2 * np.pi,
            n_medium=1.33,
            lmax=1,
            solver_method="gmres",
            solver_rtol=1e-9,
            solver_maxiter=80,
            coupling_backend="mlfmm",
            operator_backend=backend,
            mlfmm_options=MLFMMOptions(
                max_leaf_particles=2,
                max_depth=3,
                accuracy_level=3,
                order_additive=2,
                interpolation_half_width=3,
            ),
            radial_lut_dr=2 * np.pi / 8192,
            polar_angles=np.linspace(0, np.pi, 17),
            azimuthal_angles=np.arange(16) * np.pi / 8,
            verbose=False,
        ),
        particles=particles,
    )


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_multilevel_solution_loads_match_exact_reception_without_extending_dense_t(
    backend, request
):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    sim = _simulation(backend)
    source = pcl.PlaneWave(2 * np.pi, medium_n=1.33, polarization=(0.6, 0.8j), polar_angle=0.3)
    run = sim.run(source, include_farfield=False, retention=pcl.ResultRetention.minimal())
    assert run.solver_result.relative_residual < 1e-9
    targets = np.array([17, 34, 17])
    prepared = pcl.prepare_force_torque(run, particle_indices=targets, batch_size=2)
    actual = prepared.compute(run)
    exact = pcl.compute_force_torque(run, particle_indices=targets, reception="pairwise")
    assert actual.reception == "mlfmm" and actual.exciting_lmax == 2 and run.config.lmax == 1
    assert_allclose(actual.force, exact.force, rtol=3e-5, atol=2e-11)
    assert_allclose(actual.torque, exact.torque, rtol=3e-5, atol=2e-11)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_absorbing_embedded_source_drives_loads_on_other_bodies_through_mlfmm(backend, request):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    sim = _simulation(backend)
    # The emitting body needs a native interface response; other objects may
    # retain arbitrary T matrices. Absorbing local self-power is not requested.
    particles = list(sim.particles)
    particles[0] = pcl.Sphere(particles[0].position, 0.07, 1.8 + 0.03j)
    sim = pcl.Simulation(sim.config, particles=particles)
    source = pcl.DipoleSource(
        2 * np.pi, medium_n=1.33, position=particles[0].position, dipole_moment=(1e-20, 0, 0)
    )
    run = sim.run(source, include_farfield=False, retention=pcl.ResultRetention.minimal())
    with pytest.raises(ValueError, match="recoil-partition"):
        pcl.compute_force_torque(run, particle_indices=np.array([0]))
    target = np.array([34])
    actual = pcl.compute_force_torque(run, particle_indices=target)
    exact = pcl.compute_force_torque(run, particle_indices=target, reception="pairwise")
    for reference, result in ((exact.force, actual.force), (exact.torque, actual.torque)):
        assert np.linalg.norm(reference) > 0
        assert np.linalg.norm(result - reference) / np.linalg.norm(reference) < 1e-4
    combined = pcl.compute_force_torque(
        run, particle_indices=np.array([0]), load_scope="particle_and_emitters"
    )
    reference_loads = pcl.compute_force_torque(
        run,
        particle_indices=np.array([0]),
        load_scope="particle_and_emitters",
        reception="pairwise",
    )
    for expected, result in (
        (reference_loads.force, combined.force),
        (reference_loads.torque, combined.torque),
    ):
        assert np.linalg.norm(result - expected) / np.linalg.norm(expected) < 1e-4


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_mlfmm_matched_emitter_enclosure_matches_exact_point_reception(backend, request):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    base = _simulation(backend)
    particles = list(base.particles)
    particles[0] = pcl.Sphere(particles[0].position, 0.07, 1.33)
    source = pcl.DipoleSource(
        2 * np.pi,
        medium_n=1.33,
        position=tuple(np.asarray(particles[0].position) + np.array([0.01, 0.005, 0.006])),
        dipole_moment=(1e-20, 0.5e-20j, 0),
    )
    run = pcl.Simulation(base.config, particles=particles).run(
        source, include_farfield=False, retention=pcl.ResultRetention.minimal()
    )
    actual = pcl.compute_force_torque(
        run, particle_indices=np.array([0]), load_scope="particle_and_emitters"
    )
    expected = pcl.compute_force_torque(
        run,
        particle_indices=np.array([0]),
        load_scope="particle_and_emitters",
        reception="pairwise",
    )
    for a, b in ((actual.force, expected.force), (actual.torque, expected.torque)):
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 1e-4
    material = pcl.compute_force_torque(run, particle_indices=np.array([0]))
    assert_allclose(material.force, 0, atol=0)
    assert_allclose(material.torque, 0, atol=0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_native_material_load_uses_independent_mlfmm_reaction_order(backend, request):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    base = _simulation(backend)
    particles = list(base.particles)
    particles[0] = pcl.LayeredSphere(particles[0].position, (0.04, 0.07), (1.6, 1.8 + 0.03j))
    point = np.asarray(particles[0].position) + np.array([0.01, 0.005, 0.004])
    source = pcl.DipoleSource(
        2 * np.pi, medium_n=1.33, position=tuple(point), dipole_moment=(1e-20, 0.5e-20j, 0)
    )
    run = pcl.Simulation(base.config, particles=particles).run(source, include_farfield=False)
    actual = pcl.compute_force_torque(run, particle_indices=np.array([0]), reaction_lmax=3)
    expected = pcl.compute_force_torque(
        run, particle_indices=np.array([0]), reaction_lmax=3, reception="pairwise"
    )
    assert actual.reaction_lmax == 3 and actual.exciting_lmax == 2
    for value, reference in ((actual.force, expected.force), (actual.torque, expected.torque)):
        assert np.linalg.norm(value - reference) / np.linalg.norm(reference) < 1e-4
