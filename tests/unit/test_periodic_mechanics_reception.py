"""Finite-image reception excludes only the reference-cell self expansion."""

import numpy as np
from numpy.testing import assert_allclose

import pyceles as pcl
from pyceles.core.indexing import n_modes
from pyceles.core.optical_mechanics import prepare_load_contractions
from pyceles.core.periodic.reception import apply_periodic_reception
from pyceles.core.translation import translation_block_rect


def test_finite_image_force_matches_explicit_translations_with_self_images():
    positions = np.array([[0.2, 0.3, 0], [0.6, 0.7, 1.6]])
    particles = [pcl.Sphere(tuple(pos), 0.06, 1.8 + 0.05j) for pos in positions]
    periodic = pcl.PeriodicSpec(
        pcl.RectangularLattice2D(1.3, 1.2),
        options=pcl.PeriodicOptions(method="directsum", directsum_window=1),
    )
    source = pcl.PlaneWave(
        1.0, medium_n=1.33, polar_angle=0.2, azimuthal_angle=0.4, polarization=(0.6, 0.8j)
    )
    config = pcl.SimulationConfig(
        wavelength=1.0,
        n_medium=1.33,
        lmax=2,
        periodic=periodic,
        solver_method="direct",
        polar_angles=np.linspace(0, np.pi, 9),
        azimuthal_angles=np.arange(8) * np.pi / 4,
        verbose=False,
    )
    run = pcl.Simulation(config, particles=particles).run(source, include_farfield=False)
    assert run.periodic is not None
    q = run.periodic.incident_k_parallel
    expected = np.zeros((2, n_modes(3)), dtype=complex)
    for receiver in range(2):
        for emitter in range(2):
            for m in (-1, 0, 1):
                for n in (-1, 0, 1):
                    if receiver == emitter and m == n == 0:
                        continue
                    shift = np.array([m * 1.3, n * 1.2, 0])
                    expected[receiver] += (
                        translation_block_rect(
                            3, 2, run.k, positions[receiver] - positions[emitter] - shift
                        )
                        @ run.coeffs[emitter]
                        * np.exp(1j * np.dot(q, shift[:2]))
                    )
    actual = apply_periodic_reception(
        positions,
        positions,
        run.coeffs,
        lmax_out=3,
        lmax_in=2,
        k=run.k,
        periodic=periodic,
        k_parallel=q,
        exclude_self=True,
    )
    assert_allclose(actual, expected, rtol=3e-13, atol=1e-15)
    exciting = source.incident_coeffs(positions, 3) + expected
    force, torque = prepare_load_contractions(2).apply(
        exciting, run.coeffs, k=run.k.real, n_medium=config.n_medium
    )
    result = pcl.compute_force_torque(run)
    assert_allclose(result.force, force, rtol=3e-13, atol=1e-15)
    assert_allclose(result.torque, torque, rtol=3e-13, atol=1e-15)
