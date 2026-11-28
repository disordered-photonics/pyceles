from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import pyceles as pcl
import pyceles.postprocessing.dipole_metrics as dipole_metrics
from pyceles.core.particles import spheres_from_arrays


def _run_no_scatterers(
    cfg: pcl.SimulationConfig, source: pcl.DipoleSource | pcl.DipoleCollection
) -> pcl.SimulationResult:
    return pcl.Simulation(cfg, particles=[]).run(source)


def _single_sphere(radius: float, n_particle: complex):
    return spheres_from_arrays(
        positions=np.array([[0.0, 0.0, 0.0]], dtype=float),
        radii=np.array([radius], dtype=float),
        refractive_indices=np.array([n_particle], dtype=np.complex128),
    )


def test_dipole_source_work_no_scatterers_single_dipole():
    source = pcl.DipoleSource(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        position=(10.0, 0.0, -20.0),
        dipole_moment=(1.0 + 0.2j, -0.3 + 0.1j, 0.4 - 0.2j),
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=1,
        solver_method="direct",
        verbose=False,
    )
    run = _run_no_scatterers(cfg, source)
    out = pcl.compute_dipole_source_work(run)

    np.testing.assert_allclose(out.E_reaction_at_dipoles, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out.delta_power, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out.power_total, out.power_homogeneous, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(out.power_ratio, 1.0, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(
        pcl.compute_dipole_ldos_enhancement(run),
        1.0,
        rtol=1e-13,
        atol=0.0,
    )


@pytest.mark.parametrize("method", ["direct", "gmres", "bicgstab"])
def test_absorbing_host_dipole_fields_and_source_blocks_exclude_self_power(method):
    host = 1.33 + 0.1j
    source = pcl.DipoleSource(
        600,
        medium_n=host,
        position=(0, 0, -170),
        dipole_moment=(1, 0.2j, 0.3),
        amplitude=0.8 + 0.1j,
    )
    simulation = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=600,
            n_medium=host,
            lmax=2,
            solver_method=method,
            solver_rtol=1e-10,
            radial_lut_dr=600 / 4096,
            polar_angles=np.linspace(0, np.pi, 9),
            azimuthal_angles=np.arange(12) * np.pi / 6,
            verbose=False,
        ),
        particles=[
            pcl.Sphere((0, 0, 0), 40, 1.7 + 0.03j),
            pcl.Sphere((160, 20, 30), 35, 1.6 + 0.02j),
        ],
    )
    run = simulation.run(source)
    fields = pcl.compute_near_field(
        run,
        points=np.array([[0, 0, 0], [160, 20, 30], [100, 70, 20], source.position]),
        show_progress=False,
    )
    assert np.isfinite(fields.E_total[:3]).all() and np.isfinite(fields.H_total[:3]).all()
    assert np.isnan(fields.E_initial[-1]).all() and np.isnan(fields.H_initial[-1]).all()
    assert run.power is None and run.cross_sections is None
    assert run.farfield.initial is not None and run.farfield.total is not None
    block = simulation.run_sources(source.cartesian_basis_sources())
    mixed = block["px"].coeffs + 0.2j * block["py"].coeffs + 0.3 * block["pz"].coeffs
    assert np.linalg.norm(run.coeffs - mixed) / np.linalg.norm(run.coeffs) < 1e-8
    for diagnostic in (pcl.compute_dipole_source_work, pcl.compute_dipole_ldos_enhancement):
        with pytest.raises(ValueError, match=r"self-power/LDOS.*nonabsorbing local material"):
            diagnostic(run)


def test_coherent_collection_source_work_equals_total_radiation():
    source = pcl.DipoleCollection(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        positions=np.array([[0.0, 0.0, 0.0], [120.0, -30.0, 80.0]], dtype=float),
        dipole_moments=np.array(
            [[1.0 + 0.0j, 0.0 + 0.0j, 0.2 + 0.1j], [0.0 + 0.0j, -0.8 + 0.2j, 0.1 - 0.1j]],
            dtype=np.complex128,
        ),
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=1,
        solver_method="direct",
        verbose=False,
    )
    run = _run_no_scatterers(cfg, source)
    out = pcl.compute_dipole_source_work(run)

    p0_ref = source.dissipated_power_homogeneous_background_per_dipole()
    np.testing.assert_allclose(out.power_homogeneous, p0_ref, rtol=1e-13, atol=0.0)
    # The coherent collection includes direct mutual work, even in a uniform
    # medium. Compare with the independent radiation integral of its far field.
    from numpy.polynomial.legendre import leggauss

    ct, weights = leggauss(20)
    phi = np.arange(40) * 2 * np.pi / 40
    st = np.sqrt(1 - ct**2)
    directions = np.stack(
        np.broadcast_arrays(st[:, None] * np.cos(phi), st[:, None] * np.sin(phi), ct[:, None]),
        axis=-1,
    ).reshape(-1, 3)
    amplitude = np.zeros_like(directions, dtype=complex)
    k0 = 2 * np.pi / source.wavelength
    for position, moment in zip(source.positions, source.dipole_moments_array(), strict=True):
        amplitude += (moment - directions * (directions @ moment)[:, None]) * np.exp(
            -1j * k0 * (directions @ position)
        )[:, None]
    radiation = (
        k0**4
        / (32 * np.pi**2)
        * np.dot(np.repeat(weights, 40) * 2 * np.pi / 40, np.sum(np.abs(amplitude) ** 2, axis=1))
    )
    np.testing.assert_allclose(out.power_total.sum(), radiation, rtol=3e-13, atol=0)
    with pytest.raises(ValueError, match="one active emitter"):
        pcl.compute_dipole_ldos_enhancement(run)


def test_dipole_run_reports_local_absorbed_power_no_scatterers():
    source = pcl.DipoleSource(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        position=(15.0, -10.0, 40.0),
        dipole_moment=(1.0 + 0.2j, -0.3 + 0.1j, 0.4 - 0.2j),
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=1,
        solver_method="direct",
        verbose=False,
    )
    run = _run_no_scatterers(cfg, source)
    assert run.power is not None
    assert run.power.local_absorbed_power is not None
    np.testing.assert_allclose(float(run.power.local_absorbed_power), 0.0, rtol=0.0, atol=0.0)
    pvec = np.asarray(run.power.local_absorbed_power_per_particle, dtype=float)
    assert pvec.shape == (0,)


def test_dipole_run_lossless_sphere_local_absorption_is_nearly_zero():
    source = pcl.DipoleSource(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        position=(220.0, 0.0, 0.0),
        dipole_moment=(1.0 + 0j, 0.0 + 0j, 0.0 + 0j),
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
    )
    run = pcl.Simulation(cfg, particles=_single_sphere(80.0, 1.5 + 0.0j)).run(source)
    assert run.power is not None
    assert run.power.local_absorbed_power is not None
    np.testing.assert_allclose(float(run.power.local_absorbed_power), 0.0, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        np.asarray(run.power.local_absorbed_power_per_particle, dtype=float),
        np.zeros((1,), dtype=float),
        rtol=0.0,
        atol=1e-10,
    )


def test_dipole_run_absorbing_sphere_reports_positive_local_absorption():
    source = pcl.DipoleSource(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        position=(220.0, 0.0, 0.0),
        dipole_moment=(1.0 + 0j, 0.0 + 0j, 0.0 + 0j),
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
    )
    run = pcl.Simulation(cfg, particles=_single_sphere(80.0, 1.5 + 0.01j)).run(source)
    assert run.power is not None
    assert run.power.local_absorbed_power is not None
    p_abs = float(run.power.local_absorbed_power)
    pvec = np.asarray(run.power.local_absorbed_power_per_particle, dtype=float)
    assert p_abs > 0.0
    assert pvec.shape == (1,)
    np.testing.assert_allclose(np.sum(pvec), p_abs, rtol=1e-13, atol=1e-13)


def test_embedded_absorbing_material_rejects_absolute_point_ldos():
    source = pcl.DipoleSource(550, position=(10, 0, 0))
    cfg = pcl.SimulationConfig(wavelength=550, lmax=3, solver_method="direct", verbose=False)
    run = pcl.Simulation(cfg, particles=_single_sphere(100, 1.5 + 0.01j)).run(
        source, include_farfield=False
    )
    for diagnostic in (pcl.compute_dipole_source_work, pcl.compute_dipole_ldos_enhancement):
        with pytest.raises(ValueError, match="nonabsorbing local material"):
            diagnostic(run)


def test_dipole_near_field_masks_exact_source_position():
    source = pcl.DipoleSource(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        position=(0.0, 0.0, 0.0),
        dipole_moment=(1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j),
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=1,
        solver_method="direct",
        verbose=False,
    )
    run = _run_no_scatterers(cfg, source)
    points = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], dtype=float)

    nf = pcl.compute_near_field(run, points=points, show_progress=False)
    assert np.all(np.isnan(nf.E_initial[0]))
    assert np.all(np.isnan(nf.H_initial[0]))
    assert np.all(np.isnan(nf.E_total[0]))
    assert np.all(np.isnan(nf.H_total[0]))
    assert np.all(np.isfinite(nf.E_total[1]))
    assert np.all(np.isfinite(nf.H_total[1]))


def test_dipole_ldos_uses_channel_source_from_postprocess_sources():
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=1,
        solver_method="direct",
        verbose=False,
    )
    sim = pcl.Simulation(cfg, particles=[])

    probe = pcl.DipoleSource(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        position=(30.0, 0.0, -40.0),
        dipole_moment=(1.0 + 0j, 0.0 + 0j, 0.0 + 0j),
    )
    solved = sim.solve_sources(probe.cartesian_basis_sources())
    multi = sim.postprocess_sources(solved, include_farfield=False)

    assert isinstance(multi["px"].source, pcl.DipoleSource)
    assert isinstance(multi["py"].source, pcl.DipoleSource)
    assert isinstance(multi["pz"].source, pcl.DipoleSource)
    np.testing.assert_allclose(
        pcl.compute_dipole_ldos_enhancement(multi["px"]),
        1.0,
        rtol=1e-13,
        atol=0.0,
    )


@pytest.mark.fake_gpu
def test_dipole_source_work_inherits_resolved_postprocessing_backend(monkeypatch):
    source = pcl.DipoleSource(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        position=(10.0, 0.0, -20.0),
        dipole_moment=(1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j),
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=1,
        solver_method="direct",
        operator_backend="numpy",
        postprocessing_backend="cupy",
        verbose=False,
    )
    run = pcl.Simulation(cfg, particles=[]).run(source, include_farfield=False)

    seen: dict[str, str] = {}

    def _fake_compute_scattered_field(*args, **kwargs):
        seen["scattered_backend"] = kwargs["backend"]
        pts = np.asarray(args[0], dtype=float)
        zeros = np.zeros((pts.shape[0], 3), dtype=np.complex128)
        return zeros, zeros

    def _fake_dipole_fields(*args, **kwargs):
        seen["mutual_backend"] = kwargs["backend"]
        points = np.asarray(args[0]).reshape(-1, 3)
        zeros = np.zeros((points.shape[0], 3), dtype=np.complex128)
        return zeros, zeros

    monkeypatch.setattr(dipole_metrics, "compute_scattered_field", _fake_compute_scattered_field)
    monkeypatch.setattr(dipole_metrics, "dipole_fields", _fake_dipole_fields)
    out = pcl.compute_dipole_source_work(run)

    assert seen == {"scattered_backend": "cupy", "mutual_backend": "cupy"}
    np.testing.assert_allclose(out.power_ratio, 1.0, rtol=1e-13, atol=0.0)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_coherent_host_mutual_work_matches_numpy_on_gpu(dtype):
    source = pcl.DipoleCollection(
        550,
        medium_n=1.33,
        positions=np.array([[0, 0, 0], [100, 20, -30]]),
        dipole_moments=np.array([[1, 0.2j, 0.3], [-0.7, 0.1, -0.4j]]),
    )
    cfg = pcl.SimulationConfig(
        wavelength=550,
        n_medium=1.33,
        lmax=1,
        compute_dtype=dtype,
        accum_dtype="complex128",
        verbose=False,
    )
    expected = pcl.compute_dipole_source_work(_run_no_scatterers(cfg, source))
    actual = pcl.compute_dipole_source_work(
        _run_no_scatterers(replace(cfg, postprocessing_backend="cupy"), source)
    )
    tolerance = 3e-6 if dtype == "complex64" else 2e-13
    assert actual.E_reaction_at_dipoles.dtype == np.complex128
    np.testing.assert_allclose(
        actual.E_reaction_at_dipoles, expected.E_reaction_at_dipoles, rtol=tolerance
    )
    np.testing.assert_allclose(actual.power_total, expected.power_total, rtol=tolerance)
