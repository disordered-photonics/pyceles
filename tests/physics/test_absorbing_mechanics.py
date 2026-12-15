"""Actual spherical boundary loads and source partition in absorbing hosts."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pyceles as pcl
from pyceles.core.sources.embedded import locate_dipole_source
from pyceles.core.svwf import expansion_fields
from pyceles.postprocessing.nearfield.initial import compute_initial_field


def _surface(centre, radius):
    mu, weights = np.polynomial.legendre.leggauss(16)
    phi = np.arange(32) * np.pi / 16
    normals = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - mu[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - mu[:, None] ** 2) * np.sin(phi),
            mu[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    return centre + radius * normals, normals, np.repeat(weights, len(phi)) * np.pi / 16 * radius**2


def _stress_flux(e, h, points, normals, weights, origin, material):
    epsilon = complex(material) ** 2
    pressure = (epsilon.real * np.sum(abs(e) ** 2, axis=-1) + np.sum(abs(h) ** 2, axis=-1)) / 2
    traction = (
        (
            epsilon.conjugate() * e * np.sum(e.conj() * normals, axis=-1)[:, None]
            + h * np.sum(h.conj() * normals, axis=-1)[:, None]
        ).real
        - pressure[:, None] * normals
    ) / 2
    weighted = weights[:, None] * traction
    return weighted.sum(axis=0), np.cross(points - origin, weighted).sum(axis=0)


def _boundary_flux(run, owner):
    # Evaluate the exterior limit directly. Near-field interior masking is not
    # the exterior stress at an actual material boundary.
    centre, radius = run.positions[owner], run.circumscribing_radii[owner]
    points, normals, weights = _surface(centre, radius)
    source = run.source
    if isinstance(source, (pcl.DipoleSource, pcl.DipoleCollection)):
        source = locate_dipole_source(run.particles, source).host_source
    polar, azimuth = run.config.source_angular_grids()
    e, h = compute_initial_field(
        points,
        k=run.k,
        n_medium=run.config.n_medium,
        beam=source,
        polar_angles=polar,
        azimuthal_angles=azimuth,
        show_progress=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
        backend="numpy",
    )
    for position, outgoing in zip(run.positions, run.coeffs, strict=True):
        es, hs = expansion_fields(
            points,
            centre=position,
            regular=np.zeros_like(outgoing),
            outgoing=outgoing,
            k=run.k,
            n=run.config.n_medium,
            lmax=run.config.lmax,
        )
        e += es
        h += hs
    return _stress_flux(e, h, points, normals, weights, centre, run.config.n_medium)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_polydisperse_native_boundary_loads_match_exterior_field_stress(backend, request):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    host = 1.33 + 0.08j
    config = pcl.SimulationConfig(
        wavelength=1,
        n_medium=host,
        lmax=3,
        operator_backend=backend,
        solver_method="direct",
        radial_lut_dr=1 / 32768,
        verbose=False,
    )
    run = pcl.Simulation(
        config,
        particles=[
            pcl.Sphere((0, 0, 0), 0.09, 1.8 + 0.1j),
            pcl.LayeredSphere((0.7, 0.2, 0.3), (0.04, 0.07), (1.6, 1.9 + 0.1j)),
            pcl.PECSphere((-0.5, 0.6, 0.2), 0.06),
        ],
    ).run(
        pcl.PlaneWave(1, medium_n=host, polarization=(0.6, 0.8j)),
        include_farfield=False,
        retention=pcl.ResultRetention.minimal(),
    )
    selected = np.array([2, 0, 1, 0])
    plan = pcl.prepare_force_torque(run, particle_indices=selected, field_lmax=7, batch_size=2)
    loads = plan.compute(run)
    expected = np.array([_boundary_flux(run, owner) for owner in selected])
    for actual, reference in ((loads.force, expected[:, 0]), (loads.torque, expected[:, 1])):
        assert_allclose(actual, reference, rtol=2e-7, atol=2e-9 * np.linalg.norm(reference))
    assert loads.n_medium == host
    assert loads.stress_model == "minkowski"
    assert loads.boundary_radii is not None
    assert_allclose(loads.boundary_radii, run.circumscribing_radii[selected], rtol=0, atol=0)
    # Mutable solution arrays remain authoritative; the prepared evaluator owns
    # geometry/maps, while successive output arrays remain independent.
    saved = loads.force.copy(), loads.torque.copy()
    original = run.coeffs.copy()
    run.coeffs[:] = 0
    changed = plan.compute(run)
    assert np.linalg.norm(changed.force - loads.force) > 0
    run.coeffs[:] = original
    repeated = plan.compute(replace(run))
    for value, reference, previous in zip(
        (repeated.force, repeated.torque), saved, (loads.force, loads.torque), strict=True
    ):
        assert_allclose(value, reference, rtol=2e-12, atol=2e-12 * np.linalg.norm(reference))
        assert_allclose(previous, reference, rtol=0, atol=0)


def test_lossless_core_material_load_in_absorbing_host_is_outer_minus_local_flux():
    host, point = 1.33 + 0.08j, np.array([0.018, 0.01, 0.005])
    run = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=1, n_medium=host, lmax=4, solver_method="direct", verbose=False
        ),
        particles=[pcl.LayeredSphere((0, 0, 0), (0.06, 0.11), (1.6, 1.8 + 0.1j))],
    ).run(
        pcl.DipoleSource(1, medium_n=host, position=tuple(point), dipole_moment=(1, 0.7j, 0.2)),
        include_farfield=False,
    )
    loads = pcl.compute_force_torque(run, field_lmax=6, reaction_lmax=4)
    outer_f, outer_t = _boundary_flux(run, 0)
    points, normals, weights = _surface(point, 0.025)
    fields = pcl.compute_near_field(run, points=points, show_progress=False)
    local_f, local_t = _stress_flux(
        fields.E_total, fields.H_total, points, normals, weights, point, 1.6
    )
    expected_f, expected_t = outer_f - local_f, outer_t - local_t - np.cross(point, local_f)
    assert_allclose(loads.force[0], expected_f, rtol=3e-8, atol=3e-8 * np.linalg.norm(expected_f))
    assert_allclose(loads.torque[0], expected_t, rtol=3e-8, atol=3e-8 * np.linalg.norm(expected_t))
    shifted = loads.about_origin(np.array([0.1, -0.15, 0.07]))
    assert shifted.stress_model == loads.stress_model
    assert shifted.boundary_radii is not None and loads.boundary_radii is not None
    assert_allclose(shifted.boundary_radii, loads.boundary_radii)
    assert shifted.to_mapping()["n_medium"] == host


def test_fixed_minkowski_model_has_a_continuous_lossless_host_limit():
    results = []
    for absorption in (0, 1e-4, 1e-8):
        host = 1.33 + 1j * absorption
        config = pcl.SimulationConfig(
            wavelength=1, n_medium=host, lmax=3, solver_method="direct", verbose=False
        )
        run = pcl.Simulation(config, particles=[pcl.Sphere((0, 0, 0), 0.1, 1.8 + 0.1j)]).run(
            pcl.PlaneWave(1, medium_n=host, polarization=(0.6, 0.8j)), include_farfield=False
        )
        results.append(pcl.compute_force_torque(run, field_lmax=7))
    for name in ("force", "torque"):
        reference, coarse, fine = [getattr(row, name) for row in results]
        coarse_error, fine_error = (
            np.linalg.norm(coarse - reference),
            np.linalg.norm(fine - reference),
        )
        assert fine_error < coarse_error / 1000
        assert fine_error < 1e-6 * np.linalg.norm(reference)


@pytest.mark.gpu
def test_absorbing_periodic_enclosures_keep_source_images_and_bloch_phase():
    host, q = 1.33 + 0.08j, np.array([0.23, -0.17])
    source = pcl.DipoleSource(
        1, medium_n=host, position=(0.012, 0.007, 0.003), dipole_moment=(1, 0.7j, 0.2)
    )
    lattice = pcl.RectangularLattice2D(1.6, 1.4)
    bodies = [pcl.Sphere((0, 0, 0), 0.1, host), pcl.Sphere((0.6, 0.2, 1.6), 0.06, 1.7 + 0.03j)]
    config = pcl.SimulationConfig(
        wavelength=1,
        n_medium=host,
        lmax=2,
        solver_method="direct",
        verbose=False,
        periodic=pcl.PeriodicSpec(
            lattice,
            k_parallel=tuple(q),
            # A fixed, converged plan isolates the source-image physics here.
            options=pcl.PeriodicOptions(
                method="ewald",
                shell_tolerance=1e-10,
                eta=np.sqrt(2 * np.pi / (lattice.ax * lattice.ay)),
                real_shells=8,
                reciprocal_shells=16,
            ),
        ),
    )
    reference_run = pcl.Simulation(config, particles=bodies).run(source, include_farfield=False)
    reference = pcl.compute_force_torque(reference_run, load_scope="particle_and_emitters")
    periodic = config.periodic
    assert periodic is not None
    gpu_config = replace(
        config,
        operator_backend="cupy",
        periodic=replace(periodic, options=replace(periodic.options, method="rayleigh")),
    )
    simulation = pcl.Simulation(gpu_config, particles=bodies)
    run = simulation.run(source, include_farfield=False)
    plan = pcl.prepare_force_torque(run, load_scope="particle_and_emitters")
    actual = plan.compute(run)
    shift = np.array([lattice.ax, -lattice.ay, 0])
    moved = replace(
        source,
        position=tuple(np.asarray(source.position) + shift),
        amplitude=source.amplitude * np.exp(1j * (q @ shift[:2])),
    )
    translated = plan.compute(replace(run, source=moved))
    for name in ("force", "torque"):
        expected = getattr(reference, name)
        assert_allclose(
            getattr(actual, name), expected, rtol=2e-7, atol=2e-9 * np.linalg.norm(expected)
        )
        assert_allclose(
            getattr(translated, name),
            getattr(actual, name),
            rtol=2e-11,
            atol=2e-11 * np.linalg.norm(expected),
        )
    assert actual.enclosed_source_lmax == config.lmax + 1
    with pytest.raises(ValueError, match="nonabsorbing local material"):
        pcl.compute_force_torque(run)
