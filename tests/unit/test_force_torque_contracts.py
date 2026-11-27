"""Force reception boundaries, selection and retained-state contracts."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pyceles as pcl
from pyceles.core.indexing import n_modes


def _simulation(particles):
    config = pcl.SimulationConfig(
        wavelength=1.0,
        n_medium=1.33,
        lmax=2,
        solver_method="direct",
        polar_angles=np.linspace(0, np.pi, 17),
        azimuthal_angles=np.arange(16) * np.pi / 8,
        radial_lut_dr=1 / 8192,
        verbose=False,
    )
    return pcl.Simulation(config, particles=particles)


def test_transparent_dense_response_requires_no_tmatrix_inverse():
    particle = pcl.TMatrixParticle(
        (0, 0, 0), 0.1, 2, np.zeros((n_modes(2), n_modes(2)), dtype=complex)
    )
    run = _simulation([particle]).run(pcl.PlaneWave(1.0, medium_n=1.33), include_farfield=False)
    loads = pcl.compute_force_torque(run)
    assert_allclose(loads.force, 0, atol=0)
    assert_allclose(loads.torque, 0, atol=0)
    assert pcl.compute_force_torque(run, particle_indices=np.array([], dtype=int)).force.shape == (
        0,
        3,
    )


def test_preparation_owns_selection_and_requires_matching_experiment():
    run = _simulation([pcl.Sphere((0, 0, 0), 0.1, 1.6)]).run(
        pcl.PlaneWave(1.0, medium_n=1.33), include_farfield=False
    )
    indices = np.array([0, 0])
    plan = pcl.prepare_force_torque(run, particle_indices=indices)
    indices[:] = 20
    assert_allclose(plan.particle_indices, [0, 0])
    assert not plan.particle_indices.flags.writeable
    with pytest.raises(ValueError, match="same configuration"):
        plan.compute(replace(run, config=replace(run.config, radial_lut_dr=1 / 4096)))
    with pytest.raises(IndexError, match="valid particle"):
        pcl.compute_force_torque(run, particle_indices=np.array([1]))
    with pytest.raises(TypeError, match="integers"):
        pcl.compute_force_torque(run, particle_indices=np.array([0.5]))
    with pytest.raises(ValueError, match="load_scope"):
        pcl.prepare_force_torque(run, load_scope="emitter_only")  # type: ignore[arg-type]


def test_absorbing_host_requires_an_actual_material_boundary():
    host = 1.33 + 0.08j
    particle = pcl.TMatrixParticle(
        (0, 0, 0), 0.1, 2, np.zeros((n_modes(2), n_modes(2)), dtype=complex)
    )
    config = replace(_simulation([]).config, n_medium=host)
    run = pcl.Simulation(config, particles=[particle]).run(
        pcl.PlaneWave(1.0, medium_n=host), include_farfield=False
    )
    with pytest.raises(ValueError, match="actual boundary"):
        pcl.compute_force_torque(run)


def test_absorbing_native_selection_allows_other_particle_representations():
    host = 1.33 + 0.08j
    config = replace(_simulation([]).config, n_medium=host, lmax=1)
    run = pcl.Simulation(
        config,
        particles=[
            pcl.Sphere((0, 0, 0), 0.1, 1.6),
            pcl.TMatrixParticle((0.5, 0, 0), 0.08, 1, np.zeros((6, 6), dtype=complex)),
        ],
    ).run(pcl.PlaneWave(1, medium_n=host), include_farfield=False)
    loads = pcl.compute_force_torque(run, particle_indices=np.array([0]), field_lmax=4)
    assert np.all(np.isfinite(loads.force)) and np.any(loads.force != 0)
    assert loads.exciting_lmax == 4 and loads.outgoing_lmax == 1
    empty = pcl.compute_force_torque(run, particle_indices=np.array([], dtype=int))
    assert empty.force.shape == (0, 3)
    with pytest.raises(ValueError, match="field_lmax"):
        pcl.prepare_force_torque(run, particle_indices=np.array([0]), field_lmax=1)


def test_reception_choice_does_not_require_a_new_scattering_solve():
    run = _simulation(
        [pcl.Sphere((0, 0, 0), 0.1, 1.6), pcl.Sphere((0.4, 0.1, 0.1), 0.06, 1.8)]
    ).run(pcl.PlaneWave(1.0, medium_n=1.33), include_farfield=False)
    targets = np.array([1, 0, 1])
    expected = pcl.compute_force_torque(run, particle_indices=targets)
    mlfmm_run = replace(run, config=replace(run.config, coupling_backend="mlfmm"))
    actual = pcl.compute_force_torque(mlfmm_run, particle_indices=targets, reception="pairwise")
    assert_allclose(actual.force, expected.force, rtol=0, atol=0)
    assert_allclose(actual.torque, expected.torque, rtol=0, atol=0)
    assert actual.reception == "pairwise"
    # A legitimately shallow hierarchy resolves to the same direct action.
    direct = pcl.compute_force_torque(mlfmm_run, particle_indices=targets)
    assert_allclose(direct.force, expected.force, rtol=0, atol=0)
    with pytest.raises(ValueError, match="for this geometry"):
        pcl.compute_force_torque(run, reception="ewald")


def test_embedded_source_load_partition_is_explicit_but_external_targets_work():
    sim = _simulation(
        [pcl.Sphere((0, 0, 0), 0.1, 1.6 + 0.1j), pcl.Sphere((0.4, 0.1, 0.1), 0.06, 1.8)]
    )
    source = pcl.DipoleSource(1.0, medium_n=1.33, position=(0, 0, 0), dipole_moment=(1e-20, 0, 0))
    run = sim.run(source, include_farfield=False, retention=pcl.ResultRetention.minimal())
    with pytest.raises(ValueError, match="recoil-partition"):
        pcl.compute_force_torque(run, particle_indices=np.array([0]))
    outside = pcl.compute_force_torque(run, particle_indices=np.array([1]))
    assert np.all(np.isfinite(outside.force)) and np.any(outside.force != 0)
    # Losing the optional execution cache must not rebuild or double-count the
    # singular embedded source when receiving at an external target.
    uncached = pcl.compute_force_torque(replace(run), particle_indices=np.array([1]))
    assert_allclose(uncached.force, outside.force, rtol=2e-12, atol=0)
    assert_allclose(uncached.torque, outside.torque, rtol=2e-12, atol=0)


def test_matched_material_has_zero_load_with_an_off_centre_emitter():
    sim = _simulation([pcl.Sphere((0, 0, 0), 0.1, 1.33), pcl.Sphere((0.4, 0, 0), 0.06, 1.8)])
    source = pcl.DipoleSource(
        1.0, medium_n=1.33, position=(0.03, 0, 0), dipole_moment=(1e-20, 0, 0)
    )
    run = sim.run(source, include_farfield=False, retention=pcl.ResultRetention.minimal())
    material = pcl.compute_force_torque(run, particle_indices=np.array([0]))
    assert_allclose(material.force, 0, atol=0)
    assert_allclose(material.torque, 0, atol=0)
    # The source remains a host source for unrelated target particles.
    outside = pcl.compute_force_torque(run, particle_indices=np.array([1]))
    assert np.all(np.isfinite(outside.force)) and np.any(outside.force != 0)

    # A shallow MLFMM hierarchy falls back to exact reception also for the
    # separate emitter origins used by a host-matched enclosure.
    combined = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    shallow = replace(run, config=replace(run.config, coupling_backend="mlfmm"))
    received = pcl.compute_force_torque(shallow, load_scope="particle_and_emitters")
    assert_allclose(received.force, combined.force, rtol=2e-12, atol=0)
    assert_allclose(received.torque, combined.torque, rtol=2e-12, atol=0)


def test_cancelled_embedded_sources_leave_absorbing_host_volume_loads():
    host = 1.33 + 0.08j
    config = replace(_simulation([]).config, n_medium=host, lmax=1)
    centres = np.array([[0, 0, 0], [0.6, 0.2, 0.3]])
    simulation = pcl.Simulation(
        config, particles=[pcl.Sphere(tuple(point), 0.1, host) for point in centres]
    )
    external = pcl.DipoleSource(
        1, medium_n=host, position=(0.3, -0.3, 0.2), dipole_moment=(1, 0.2j, 0.1)
    )
    reference = pcl.compute_force_torque(simulation.run(external, include_farfield=False))
    point = np.array([0.01, 0.005, 0])
    moments = np.array([[1, 0.4j, 0.2], [-1, -0.4j, -0.2]])
    source = pcl.DipoleCollection(
        1,
        medium_n=host,
        positions=np.vstack(
            (
                centres[0] + point,
                centres[0] + point,
                centres[1] + point,
                centres[1] + point,
                external.position,
            )
        ),
        dipole_moments=np.vstack((moments, moments, external.dipole_moments())),
    )
    run = simulation.run(source, include_farfield=False)
    assert np.linalg.norm(reference.force) > 0
    for scope in ("particle", "particle_and_emitters"):
        actual = pcl.compute_force_torque(run, load_scope=scope, batch_size=1)
        assert_allclose(
            actual.force, reference.force, rtol=2e-12, atol=2e-12 * np.linalg.norm(reference.force)
        )
        assert_allclose(
            actual.torque,
            reference.torque,
            rtol=2e-12,
            atol=2e-12 * np.linalg.norm(reference.torque),
        )


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_coincident_enclosed_emitters_are_coherently_coalesced(periodic, reverse):
    centre = np.array([0.2, 0.3, 0])
    q = np.array([0.23, -0.17])
    shift = np.array([1.3, -1.2, 0]) if periodic else np.zeros(3)
    moments = np.array([[1, 0.2j, 0.1], [0.4j, 0.6, 0]])
    positions = np.stack((centre, centre + shift))
    if reverse:
        positions, moments = positions[::-1], moments[::-1]
    source = pcl.DipoleCollection(1.0, medium_n=1.33, positions=positions, dipole_moments=moments)
    config = replace(_simulation([]).config, lmax=1)
    if periodic:
        config = replace(
            config,
            periodic=pcl.PeriodicSpec(pcl.RectangularLattice2D(1.3, 1.2), k_parallel=tuple(q)),
        )
    sim = pcl.Simulation(config, particles=[pcl.Sphere(tuple(centre), 0.1, 1.33)])
    run = sim.run(source, include_farfield=False, retention=pcl.ResultRetention.minimal())
    actual = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    phases = np.exp(-1j * ((positions - centre)[:, :2] @ q)) if periodic else np.ones(2)
    combined = pcl.DipoleSource(
        1.0,
        medium_n=1.33,
        position=tuple(centre),
        dipole_moment=tuple((moments * phases[:, None]).sum(axis=0)),
    )
    reference = pcl.compute_force_torque(
        sim.run(combined, include_farfield=False), load_scope="particle_and_emitters"
    )
    assert_allclose(actual.force, reference.force, rtol=2e-12, atol=2e-12)
    assert_allclose(actual.torque, reference.torque, rtol=2e-12, atol=2e-12)


def test_opposite_coincident_emitters_have_zero_combined_load():
    source = pcl.DipoleCollection(
        1.0,
        medium_n=1.33,
        positions=np.zeros((2, 3)),
        dipole_moments=np.array([[1, 0.2j, 0.1], [-1, -0.2j, -0.1]]),
    )
    run = _simulation([pcl.Sphere((0, 0, 0), 0.1, 1.33)]).run(source, include_farfield=False)
    result = pcl.compute_force_torque(run, load_scope="particle_and_emitters")
    assert_allclose(result.force, 0, rtol=0, atol=0)
    assert_allclose(result.torque, 0, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_matched_enclosure_single_compute_precision_keeps_double_accumulation(backend, request):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    particles = [
        pcl.Sphere((0, 0, 0), 0.1, 1.33),
        pcl.Sphere((0.45, 0.15, 0.07), 0.07, 1.7 + 0.04j),
    ]
    source = pcl.DipoleSource(
        1.0, medium_n=1.33, position=(0.03, 0.01, 0.02), dipole_moment=(1, 0.4j, 0.2)
    )
    config = _simulation(particles).config
    results = []
    for dtype in ("complex128", "complex64"):
        run = pcl.Simulation(
            replace(
                config, operator_backend=backend, compute_dtype=dtype, accum_dtype="complex128"
            ),
            particles=particles,
        ).run(source, include_farfield=False)
        results.append(pcl.compute_force_torque(run, load_scope="particle_and_emitters"))
    assert results[1].force.dtype == np.float64 and results[1].torque.dtype == np.float64
    for first, second in (
        (results[0].force, results[1].force),
        (results[0].torque, results[1].torque),
    ):
        assert np.linalg.norm(first - second) / np.linalg.norm(first) < 5e-5
