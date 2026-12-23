from typing import Any, Literal, cast

import numpy as np
import pytest

import pyceles as pcl
from pyceles.core.fields import PlaneWave
from pyceles.core.particles import LayeredSphere, Sphere
from pyceles.core.periodic import plane_wave_k_parallel
from pyceles.core.radial import sph_hankel1
from pyceles.postprocessing.nearfield import NearFieldRadialLUT, compute_near_field_components


def _required_float(value: float | None) -> float:
    assert value is not None
    return value


def test_compute_near_field_components_without_internal_returns_consistent_total():
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=float)
    particles = [Sphere(position=(0.0, 0.0, 100.0), radius=50.0, refractive_index=1.4 + 0.0j)]
    coeffs = np.zeros((1, 6), dtype=np.complex128)
    beam = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    out = compute_near_field_components(
        pts,
        coeffs=coeffs,
        k=2.0 * np.pi / 550.0,
        lmax=1,
        beam=beam,
        polar_angles=np.linspace(0.0, np.pi, 21),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 13, endpoint=False),
        particles=particles,
        n_medium=1.0 + 0j,
        show_progress=False,
    )

    np.testing.assert_allclose(out.E_total, out.E_initial + out.E_scattered)
    np.testing.assert_allclose(out.H_total, out.H_initial + out.H_scattered)
    assert not np.any(out.inside_mask)


def test_high_order_float32_nearfield_lut_guards_unrepresentable_origin_samples():
    """Complex64 near-field tables stay finite at high order."""
    lut = NearFieldRadialLUT(
        lmax=12,
        k=2.0 * np.pi / 700.0,
        r_max=100.0,
        dr=0.5,
        dtype=np.complex64,
    )

    assert all(np.isfinite(table).all() for table in lut.h)
    assert all(np.isfinite(table).all() for table in lut.dxxz)

    expected = np.asarray(sph_hankel1(1, np.asarray(lut.k * lut.ri[1])), dtype=np.complex64)
    np.testing.assert_allclose(lut.h[1][1], expected, rtol=1e-6, atol=0.0)
    assert lut.h[1][1] != lut.h[1][2]


def test_compute_near_field_components_zeroes_scattered_inside_particles():
    """Inside points must not carry exterior scattered-field values."""
    pts = np.array([[0.0, 0.0, 0.0], [220.0, 0.0, 0.0]], dtype=float)
    lmax = 1
    particles = [Sphere(position=(0.0, 0.0, 0.0), radius=120.0, refractive_index=1.5 + 0.1j)]
    # Coefficients are synthetic but non-zero to exercise scattered-field path.
    coeffs = (1.0 + 0.3j) * np.ones((1, 6), dtype=np.complex128)
    beam = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    out = compute_near_field_components(
        pts,
        coeffs=coeffs,
        k=2.0 * np.pi / 550.0,
        lmax=lmax,
        beam=beam,
        polar_angles=np.linspace(0.0, np.pi, 21),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 13, endpoint=False),
        particles=particles,
        n_medium=1.0 + 0j,
        show_progress=False,
    )

    assert out.inside_mask.tolist() == [True, False]
    np.testing.assert_allclose(out.E_scattered[0], np.zeros((3,), dtype=out.E_scattered.dtype))
    np.testing.assert_allclose(out.H_scattered[0], np.zeros((3,), dtype=out.H_scattered.dtype))


def test_compute_near_field_components_supports_particle_dispatch_for_internal_fields():
    pts = np.array([[10.0, 0.0, 0.0], [140.0, 0.0, 0.0]], dtype=float)
    particles = [
        LayeredSphere(
            position=(0.0, 0.0, 0.0),
            layer_radii=(50.0, 100.0),
            layer_refractive_indices=(1.8 + 0j, 1.3 + 0.01j),
        )
    ]
    coeffs = np.ones((1, 6), dtype=np.complex128) * (0.8 + 0.2j)
    beam = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    out = compute_near_field_components(
        pts,
        coeffs=coeffs,
        k=2.0 * np.pi / 550.0,
        lmax=1,
        beam=beam,
        polar_angles=np.linspace(0.0, np.pi, 21),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 13, endpoint=False),
        particles=particles,
        n_medium=1.0 + 0j,
        show_progress=False,
    )
    assert out.inside_mask.tolist() == [True, False]
    np.testing.assert_allclose(out.E_scattered[0], 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out.H_scattered[0], 0.0, rtol=0.0, atol=0.0)


def test_compute_near_field_components_rejects_legacy_positions_kwarg():
    pts = np.array([[0.0, 0.0, 0.0]], dtype=float)
    particles = [Sphere(position=(0.0, 0.0, 0.0), radius=120.0, refractive_index=1.5 + 0.0j)]
    coeffs = np.zeros((1, 6), dtype=np.complex128)
    beam = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    with np.testing.assert_raises(TypeError):
        fn = cast(Any, compute_near_field_components)
        fn(
            pts,
            positions=np.array([[10.0, 0.0, 0.0]], dtype=float),
            coeffs=coeffs,
            k=2.0 * np.pi / 550.0,
            lmax=1,
            beam=beam,
            polar_angles=np.linspace(0.0, np.pi, 21),
            azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 13, endpoint=False),
            particles=particles,
            n_medium=1.0 + 0j,
            show_progress=False,
        )


def test_compute_near_field_components_supports_source_only_empty_particles():
    pts = np.array([[10.0, 0.0, 0.0], [180.0, 0.0, 0.0]], dtype=float)
    particles: list[Sphere] = []
    coeffs = np.zeros((0, 6), dtype=np.complex128)
    beam = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    out = compute_near_field_components(
        pts,
        coeffs=coeffs,
        k=2.0 * np.pi / 550.0,
        lmax=1,
        beam=beam,
        polar_angles=np.linspace(0.0, np.pi, 21),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 13, endpoint=False),
        particles=particles,
        n_medium=1.0 + 0j,
        show_progress=False,
    )
    assert not np.any(out.inside_mask)


@pytest.mark.parametrize("n_medium", [1.0, 1.33])
def test_index_matched_sphere_total_field_matches_incident_plane_wave(n_medium: float):
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [6.0, -8.0, 5.0],
            [0.0, 0.0, 80.0],
            [20.0, -15.0, 70.0],
        ],
        dtype=float,
    )
    source = PlaneWave(
        wavelength=550.0,
        medium_n=n_medium + 0j,
        polarization="TM",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    run = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=550.0,
            n_medium=n_medium + 0j,
            lmax=4,
            solver_method="direct",
            verbose=False,
        ),
        particles=[Sphere(position=(0.0, 0.0, 0.0), radius=40.0, refractive_index=n_medium + 0j)],
    ).run(source, include_farfield=False)

    nf = pcl.compute_near_field(run, points=points, show_progress=False)

    phase = np.exp(1j * (2.0 * np.pi / 550.0 * n_medium) * points[:, 2])
    e_expected = np.stack([phase, np.zeros_like(phase), np.zeros_like(phase)], axis=1)
    h_expected = np.stack(
        [np.zeros_like(phase), n_medium * phase, np.zeros_like(phase)],
        axis=1,
    )

    assert not np.any(nf.inside_mask)
    np.testing.assert_allclose(nf.E_total, e_expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(nf.H_total, h_expected, rtol=1e-12, atol=1e-12)


def _make_periodic_run(*, polar_angle: float = 0.0, azimuthal_angle: float = 0.0):
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=float(polar_angle),
        azimuthal_angle=float(azimuthal_angle),
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=2,
        periodic=pcl.PeriodicSpec(lattice=pcl.RectangularLattice2D(ax=700.0, ay=700.0)),
        solver_method="direct",
        verbose=False,
    )
    sim = pcl.Simulation(
        cfg,
        particles=[
            Sphere(position=(220.0, 180.0, 140.0), radius=90.0, refractive_index=1.5 + 0.0j)
        ],
    )
    return sim.run(source, include_farfield=False)


def test_compute_near_field_rejects_periodic_run():
    run = _make_periodic_run()

    with pytest.raises(ValueError, match="requires a finite-cluster channel"):
        pcl.compute_near_field(
            run,
            points=np.array([[0.0, 0.0, 200.0]]),
            show_progress=False,
        )


def test_compute_periodic_near_field_rejects_nonperiodic_run():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=1,
        solver_method="direct",
        verbose=False,
    )
    run = pcl.Simulation(
        cfg,
        particles=[Sphere(position=(0.0, 0.0, 0.0), radius=80.0, refractive_index=1.5 + 0.0j)],
    ).run(source, include_farfield=False)

    with pytest.raises(ValueError, match="requires a periodic simulation result"):
        pcl.compute_periodic_near_field(run, points=np.array([[0.0, 0.0, 200.0]]))


def test_compute_periodic_near_field_exterior_returns_finite_components():
    run = _make_periodic_run()
    points = np.array(
        [
            [120.0, 180.0, -250.0],
            [320.0, 250.0, 860.0],
            [610.0, 410.0, 900.0],
        ],
        dtype=float,
    )

    nf_periodic = pcl.compute_periodic_near_field(
        run,
        points=points,
        field_bmax=0.05,
    )

    assert not np.any(nf_periodic.inside_mask)
    assert np.all(np.isfinite(nf_periodic.E_total))
    assert np.all(np.isfinite(nf_periodic.H_total))


def test_compute_periodic_near_field_requires_explicit_output_basis():
    run = _make_periodic_run()
    with pytest.raises(ValueError, match="requires an explicit reciprocal output basis"):
        pcl.compute_periodic_near_field(
            run,
            points=np.array([[120.0, 180.0, 900.0]], dtype=float),
        )


def test_compute_periodic_near_field_accepts_configured_output_bmax():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.2,
        azimuthal_angle=0.3,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=2,
        periodic=pcl.PeriodicSpec(
            lattice=pcl.RectangularLattice2D(ax=700.0, ay=700.0),
            options=pcl.PeriodicOptions(output_bmax=0.05),
        ),
        solver_method="direct",
        verbose=False,
    )
    run = pcl.Simulation(
        cfg,
        particles=[
            Sphere(position=(220.0, 180.0, 140.0), radius=90.0, refractive_index=1.5 + 0.0j)
        ],
    ).run(source, include_farfield=False)
    nf = pcl.compute_periodic_near_field(
        run,
        points=np.array([[120.0, 180.0, 900.0]], dtype=float),
    )
    assert np.all(np.isfinite(nf.E_total))
    assert np.all(np.isfinite(nf.H_total))


def test_compute_periodic_near_field_interior_returns_finite_outside_circumspheres():
    run = _make_periodic_run(polar_angle=0.4, azimuthal_angle=0.7)
    nf = pcl.compute_periodic_near_field(
        run,
        points=np.array([[0.0, 0.0, 120.0]], dtype=float),
    )
    assert nf.inside_mask.tolist() == [False]
    assert np.all(np.isfinite(nf.E_total))
    assert np.all(np.isfinite(nf.H_total))


def test_compute_periodic_near_field_returns_internal_fields_inside_particles():
    run = _make_periodic_run(polar_angle=0.4, azimuthal_angle=0.7)
    nf = pcl.compute_periodic_near_field(
        run,
        points=np.array([[220.0, 180.0, 140.0]], dtype=float),
    )
    assert nf.inside_mask.tolist() == [True]
    assert np.all(np.isfinite(nf.E_internal))
    assert np.all(np.isfinite(nf.H_internal))
    assert np.all(np.isfinite(nf.E_total))
    assert np.all(np.isfinite(nf.H_total))
    assert np.allclose(nf.E_scattered, 0.0)
    assert np.allclose(nf.H_scattered, 0.0)
    assert np.allclose(nf.E_total, nf.E_internal)
    assert np.allclose(nf.H_total, nf.H_internal)


def test_compute_periodic_near_field_returns_internal_fields_inside_layered_spheres():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.3,
        azimuthal_angle=0.2,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=2,
        periodic=pcl.PeriodicSpec(
            lattice=pcl.RectangularLattice2D(ax=700.0, ay=700.0),
            options=pcl.PeriodicOptions(output_bmax=0.05),
        ),
        solver_method="direct",
        verbose=False,
    )
    particle = LayeredSphere(
        position=(220.0, 180.0, 140.0),
        layer_radii=(45.0, 90.0),
        layer_refractive_indices=(1.8 + 0j, 1.4 + 0j),
    )
    run = pcl.Simulation(cfg, particles=[particle]).run(source, include_farfield=False)
    nf = pcl.compute_periodic_near_field(
        run,
        points=np.array([[220.0, 180.0, 140.0]], dtype=float),
    )
    assert nf.inside_mask.tolist() == [True]
    assert np.all(np.isfinite(nf.E_internal))
    assert np.all(np.isfinite(nf.H_internal))
    assert np.allclose(nf.E_total, nf.E_internal)
    assert np.allclose(nf.H_total, nf.H_internal)


def test_compute_periodic_near_field_internal_fields_respect_bloch_image_phase():
    run = _make_periodic_run(polar_angle=0.4, azimuthal_angle=0.7)
    point_ref = np.array([[240.0, 180.0, 140.0]], dtype=float)
    ax = float(run.config.periodic.lattice.ax)
    point_img = point_ref + np.array([[ax, 0.0, 0.0]], dtype=float)

    nf_ref = pcl.compute_periodic_near_field(run, points=point_ref)
    nf_img = pcl.compute_periodic_near_field(run, points=point_img)

    assert nf_ref.inside_mask.tolist() == [True]
    assert nf_img.inside_mask.tolist() == [True]

    kpar = plane_wave_k_parallel(run.source)
    phase = np.exp(1j * float(kpar[0]) * ax)
    assert np.allclose(nf_img.E_internal, phase * nf_ref.E_internal, atol=1e-10, rtol=1e-10)
    assert np.allclose(nf_img.H_internal, phase * nf_ref.H_internal, atol=1e-10, rtol=1e-10)
    assert np.allclose(nf_img.E_total, phase * nf_ref.E_total, atol=1e-10, rtol=1e-10)
    assert np.allclose(nf_img.H_total, phase * nf_ref.H_total, atol=1e-10, rtol=1e-10)


def test_compute_periodic_near_field_ignores_index_matched_particle_interiors():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.35,
        azimuthal_angle=0.5,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=2,
        periodic=pcl.PeriodicSpec(
            lattice=pcl.RectangularLattice2D(ax=700.0, ay=700.0),
            options=pcl.PeriodicOptions(output_bmax=0.05),
        ),
        solver_method="direct",
        verbose=False,
    )
    particles = [Sphere(position=(220.0, 180.0, 140.0), radius=90.0, refractive_index=1.0 + 0.0j)]
    run = pcl.Simulation(cfg, particles=particles).run(source, include_farfield=False)
    finite_cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=2,
        solver_method="direct",
        verbose=False,
    )
    finite_run = pcl.Simulation(finite_cfg, particles=particles).run(source, include_farfield=False)

    point = np.array([[221.0, 180.0, 140.0]], dtype=float)
    nf_periodic = pcl.compute_periodic_near_field(run, points=point)
    nf_finite = pcl.compute_near_field(finite_run, points=point, show_progress=False)

    assert nf_periodic.inside_mask.tolist() == [False]
    assert nf_finite.inside_mask.tolist() == [False]
    assert np.all(np.isfinite(nf_periodic.E_total))
    assert np.all(np.isfinite(nf_periodic.H_total))


@pytest.mark.parametrize("host", [1.0, 1.33 + 0.1j])
def test_periodic_zero_image_fields_match_outgoing_spherical_fields(host):
    from pyceles.postprocessing.nearfield.scattered import compute_scattered_field

    source = PlaneWave(
        wavelength=550.0,
        medium_n=host,
        polarization="TE",
        polar_angle=0.0 if complex(host).imag else 0.4,
        azimuthal_angle=0.7,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = pcl.SimulationConfig(
        wavelength=550.0,
        n_medium=host,
        lmax=2,
        periodic=pcl.PeriodicSpec(
            lattice=pcl.RectangularLattice2D(ax=700.0, ay=700.0),
            options=pcl.PeriodicOptions(method="directsum", directsum_window=0),
        ),
        solver_method="direct",
        radial_lut_dr=550.0 / 8192,
        verbose=False,
    )
    run = pcl.Simulation(
        cfg,
        particles=[
            Sphere(position=(220.0, 180.0, 140.0), radius=90.0, refractive_index=1.5 + 0.0j)
        ],
    ).run(source, include_farfield=False)
    # Cover a point within the particle slab and one in its exterior. A zero
    # image window is exactly the ordinary outgoing spherical-wave expansion.
    points = np.array([[0.0, 0.0, 120.0], [0.0, 0.0, 600.0]])
    actual = pcl.compute_periodic_near_field(run, points=points)
    electric, magnetic = compute_scattered_field(
        points,
        run.positions,
        run.coeffs,
        k=run.k,
        lmax=2,
        n_medium=host,
        particle_distance_resolution=run.config.radial_lut_dr,
        show_progress=False,
    )
    np.testing.assert_allclose(actual.E_scattered, electric, rtol=2e-7, atol=1e-10)
    np.testing.assert_allclose(actual.H_scattered, magnetic, rtol=2e-7, atol=1e-10)


def test_compute_periodic_near_field_interior_accepts_rayleigh_method():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.3,
        azimuthal_angle=0.2,
    )
    particles = [
        Sphere(position=(0.0, 0.0, 0.0), radius=40.0, refractive_index=1.5 + 0.0j),
        Sphere(position=(150.0, -100.0, 800.0), radius=40.0, refractive_index=1.4 + 0.0j),
    ]
    lattice = pcl.RectangularLattice2D(ax=900.0, ay=850.0)
    shared: dict[str, Any] = dict(
        eta=0.002,
        real_shells=5,
        reciprocal_shells=8,
        output_bmax=0.05,
    )

    def run(method: Literal["ewald", "rayleigh"]):
        options = pcl.PeriodicOptions(
            method=method,
            rayleigh_z_cut=300.0 if method == "rayleigh" else None,
            rayleigh_reciprocal_shells=16 if method == "rayleigh" else None,
            **shared,
        )
        config = pcl.SimulationConfig(
            wavelength=550.0,
            n_medium=1.0 + 0j,
            lmax=1,
            periodic=pcl.PeriodicSpec(lattice=lattice, options=options),
            solver_method="direct",
            verbose=False,
        )
        return pcl.Simulation(config, particles=particles).run(source, include_farfield=False)

    point = np.asarray([[10.0, 20.0, 100.0]])
    exact = pcl.compute_periodic_near_field(run("ewald"), points=point)
    hybrid = pcl.compute_periodic_near_field(run("rayleigh"), points=point)

    np.testing.assert_allclose(hybrid.E_total, exact.E_total, rtol=2e-8, atol=2e-9)
    np.testing.assert_allclose(hybrid.H_total, exact.H_total, rtol=2e-8, atol=2e-9)


@pytest.mark.reference
@pytest.mark.parametrize("polar_angle", (0.0, np.pi))
def test_complex_host_rayleigh_solve_and_finite_fields_match_ewald(polar_angle: float):
    host = 1.33 + 0.15j
    wavelength = 550.0
    lattice = pcl.RectangularLattice2D(1100.0, 1050.0)
    particles = [
        Sphere(position=(0.0, 0.0, -300.0), radius=25.0, refractive_index=1.5 + 0.01j),
        Sphere(position=(90.0, -60.0, 300.0), radius=25.0, refractive_index=1.4 + 0.02j),
    ]
    source = PlaneWave(
        wavelength=wavelength,
        medium_n=host,
        polarization="TE",
        polar_angle=polar_angle,
        amplitude=1.0,
    )
    configs = {
        "ewald": pcl.PeriodicOptions(
            method="ewald",
            eta=np.sqrt(np.pi / lattice.area),
            real_shells=8,
            reciprocal_shells=8,
            output_bmax=0.14,
            shell_tolerance=1.0e-10,
            max_shells=32,
        ),
        "rayleigh": pcl.PeriodicOptions(
            method="rayleigh",
            eta=np.sqrt(np.pi / lattice.area),
            real_shells=8,
            reciprocal_shells=8,
            rayleigh_z_cut=300.0,
            output_bmax=0.14,
            shell_tolerance=1.0e-10,
            max_shells=32,
        ),
    }
    runs = {}
    for method, options in configs.items():
        config = pcl.SimulationConfig(
            wavelength=wavelength,
            n_medium=host,
            lmax=1,
            periodic=pcl.PeriodicSpec(lattice, options),
            solver_method="direct",
            verbose=False,
        )
        runs[method] = pcl.Simulation(config, particles=particles).run(
            source,
            include_farfield=False,
        )

    np.testing.assert_allclose(
        runs["rayleigh"].coeffs,
        runs["ewald"].coeffs,
        rtol=2.0e-8,
        atol=2.0e-11,
    )
    points = np.asarray([[20.0, 30.0, 50.0], [25.0, 15.0, 520.0], [-30.0, 20.0, -520.0]])
    ewald = pcl.compute_periodic_near_field(runs["ewald"], points=points, field_bmax=0.14)
    rayleigh = pcl.compute_periodic_near_field(runs["rayleigh"], points=points, field_bmax=0.14)
    np.testing.assert_allclose(rayleigh.E_total, ewald.E_total, rtol=3.0e-7, atol=2.0e-9)
    np.testing.assert_allclose(rayleigh.H_total, ewald.H_total, rtol=3.0e-7, atol=2.0e-9)
    assert runs["rayleigh"].periodic is None
    assert runs["rayleigh"].power is None

    mixed = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=wavelength,
            n_medium=host,
            lmax=1,
            periodic=pcl.PeriodicSpec(lattice, configs["rayleigh"]),
            solver_method="direct",
            verbose=False,
        ),
        particles=particles,
    ).run_polarizations(source)
    assert mixed.mixed.periodic is None
    assert mixed.mixed.power is None
    np.testing.assert_allclose(mixed.mixed.coeffs, runs["rayleigh"].coeffs, rtol=2e-12, atol=2e-12)
    mixed_fields = pcl.compute_periodic_near_field(
        mixed.mixed,
        points=points,
        field_bmax=0.14,
    )
    np.testing.assert_allclose(mixed_fields.E_total, rayleigh.E_total, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(mixed_fields.H_total, rayleigh.H_total, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("axis", [0, 1], ids=["x", "y"])
def test_periodic_supercell_replication_matches_fundamental_cell_observables(axis: int):
    wavelength = 550.0
    n_medium = 1.0 + 0j
    ax = 680.0
    ay = 620.0
    beta = 0.35
    alpha = 0.6

    source_fund = PlaneWave(
        wavelength=wavelength,
        medium_n=n_medium,
        polarization="TE",
        polar_angle=beta,
        azimuthal_angle=alpha,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    run_fund = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=wavelength,
            n_medium=n_medium,
            lmax=2,
            periodic=pcl.PeriodicSpec(lattice=pcl.RectangularLattice2D(ax=ax, ay=ay)),
            solver_method="direct",
            verbose=False,
        ),
        particles=[
            Sphere(position=(210.0, 190.0, 160.0), radius=70.0, refractive_index=1.5 + 0.0j)
        ],
    ).run(source_fund, include_farfield=False)

    shift = np.zeros(3)
    shift[axis] = (ax, ay)[axis]
    source_super = PlaneWave(
        wavelength=wavelength,
        medium_n=n_medium,
        polarization="TE",
        polar_angle=beta,
        azimuthal_angle=alpha,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    run_super = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=wavelength,
            n_medium=n_medium,
            lmax=2,
            periodic=pcl.PeriodicSpec(
                lattice=pcl.RectangularLattice2D(
                    ax=ax * (2 if axis == 0 else 1), ay=ay * (2 if axis == 1 else 1)
                )
            ),
            solver_method="direct",
            verbose=False,
        ),
        particles=[
            Sphere(position=(210.0, 190.0, 160.0), radius=70.0, refractive_index=1.5 + 0.0j),
            Sphere(
                position=tuple(np.array([210.0, 190.0, 160.0]) + shift),
                radius=70.0,
                refractive_index=1.5 + 0.0j,
            ),
        ],
    ).run(source_super, include_farfield=False)

    coeff_super = np.asarray(run_super.coeffs, dtype=np.complex128)
    k_parallel = plane_wave_k_parallel(source_super)
    phase = np.exp(1j * float(k_parallel @ shift[:2]))
    np.testing.assert_allclose(coeff_super[0], run_fund.coeffs[0], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(coeff_super[1], phase * coeff_super[0], rtol=1e-11, atol=1e-11)

    if run_fund.periodic is None or run_super.periodic is None:
        raise RuntimeError("Periodic runs must populate SimulationResult.periodic.")
    super_power = run_super.periodic.power
    fund_power = run_fund.periodic.power
    super_values = [
        _required_float(super_power.reflectance),
        _required_float(super_power.transmittance),
        _required_float(super_power.flux_defect_fraction),
    ]
    fund_values = [
        _required_float(fund_power.reflectance),
        _required_float(fund_power.transmittance),
        _required_float(fund_power.flux_defect_fraction),
    ]
    np.testing.assert_allclose(
        super_values,
        fund_values,
        rtol=1e-10,
        atol=1e-10,
    )


def test_compute_electric_field_matches_full_near_field():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.2,
        azimuthal_angle=0.4,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    run = pcl.Simulation(
        pcl.SimulationConfig(
            wavelength=550.0,
            n_medium=1.0 + 0j,
            lmax=2,
            solver_method="direct",
            verbose=False,
        ),
        particles=[
            Sphere(position=(0.0, 0.0, 0.0), radius=80.0, refractive_index=1.6 + 0.0j),
            Sphere(position=(250.0, 30.0, 120.0), radius=70.0, refractive_index=1.5 + 0.0j),
        ],
    ).run(source, include_farfield=False)
    points = np.asarray(
        [[0.0, 0.0, 0.0], [120.0, -40.0, 180.0], [300.0, 20.0, 500.0]],
        dtype=float,
    )

    # Postprocessing must not mutate solved or incident data, including
    # the solver-owned view of the coefficients.
    assert run.initial_coeffs is not None and run.rhs is not None
    retained = (run.coeffs, run.initial_coeffs, run.rhs, run.solver_result.x)
    before = tuple(array.copy() for array in retained)
    full = pcl.compute_near_field(run, points=points, show_progress=False)
    electric = pcl.compute_electric_field(run, points=points, show_progress=False)

    for array, expected in zip(retained, before, strict=True):
        np.testing.assert_array_equal(array, expected)
    np.testing.assert_allclose(electric.E_initial, full.E_initial)
    np.testing.assert_allclose(electric.E_scattered, full.E_scattered)
    np.testing.assert_allclose(electric.E_internal, full.E_internal)
    np.testing.assert_allclose(electric.E_total, full.E_total)
    np.testing.assert_array_equal(electric.inside_mask, full.inside_mask)
