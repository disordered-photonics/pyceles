from typing import Any, cast

import numpy as np
import pytest

from pyceles.core.fields import BlochPlaneWave, GaussianBeam, PlaneWave
from pyceles.core.lattice import RectangularLattice2D
from pyceles.core.particles import ParticleCollection, Sphere, spheres_from_arrays
from pyceles.core.periodic import PeriodicOptions, PeriodicSpec
from pyceles.io.workflows import load_simulation_h5, save_simulation_h5
from pyceles.postprocessing.nearfield import NearFieldSlice, compute_near_field_slice
from pyceles.simulation import (
    ResultRetention,
    Simulation,
    SimulationConfig,
)

pytestmark = [pytest.mark.filesystem, pytest.mark.hdf5]


def test_save_simulation_h5_serializes_one_explicit_polarization_channel(tmp_path):
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0j, 1.0j),
        polar_angle=0.2,
        azimuthal_angle=0.3,
    )
    sim = Simulation(
        SimulationConfig(
            wavelength=550.0,
            n_medium=1.0 + 0j,
            lmax=1,
            solver_method="direct",
            verbose=False,
        ),
        particles=[
            Sphere(
                position=(0.0, 0.0, 0.0),
                radius=100.0,
                refractive_index=1.5 + 0.0j,
            )
        ],
    )
    polarized = sim.run_polarizations(source)

    X, Z = np.meshgrid(np.linspace(-1.0, 1.0, 4), np.linspace(-1.0, 1.0, 3), indexing="xy")
    zero = np.zeros((*X.shape, 3), dtype=np.complex128)
    near = NearFieldSlice(
        axis_0=X,
        axis_1=Z,
        inside=np.zeros_like(X, dtype=bool),
        field_maps={"total": (zero, zero)},
        plane="y",
        plane_value=0.0,
        axis_0_label="x",
        axis_1_label="z",
    )

    te_path = save_simulation_h5(polarized.te, near, tmp_path / "te.h5")
    mixed_path = save_simulation_h5(polarized.mixed, near, tmp_path / "mixed.h5")

    import h5py

    with h5py.File(te_path, "r") as h5:
        assert "solution/coeffs" in h5
        assert "far_field" in h5
        assert "diagnostics/cross_sections" in h5
        assert "solver" not in h5["solution"].attrs
        assert "solution_basis" not in h5
        assert "far_field_basis" not in h5
        assert "power_basis" not in h5["diagnostics"]
        assert "unpolarized" not in h5["diagnostics"]

    with h5py.File(mixed_path, "r") as h5:
        assert "solution/coeffs" in h5
        assert "far_field" in h5
        assert "solver" not in h5["solution"].attrs

    loaded = load_simulation_h5(te_path)
    assert set(loaded) >= {"geometry", "solution", "far_field", "diagnostics"}


@pytest.mark.parametrize("theta", [None, np.pi / 2, np.pi])
def test_no_scatterer_run_roundtrip_io_workflow(tmp_path, theta):
    source: PlaneWave | GaussianBeam = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.2,
        azimuthal_angle=0.3,
    )
    if theta is not None:
        source = GaussianBeam(wavelength=550.0, beam_width=900.0, polar_angle=theta)
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="gmres",
        verbose=False,
        polar_angles=np.linspace(0, np.pi, 37),
        azimuthal_angles=np.linspace(0, 2 * np.pi, 36, endpoint=False),
    )
    sim = Simulation(
        cfg,
        particles=[],
    )
    run = sim.run(source)

    X, Z = np.meshgrid(np.linspace(-1.0, 1.0, 4), np.linspace(-1.0, 1.0, 3), indexing="xy")
    zero = np.zeros((*X.shape, 3), dtype=np.complex128)
    near = NearFieldSlice(
        axis_0=X,
        axis_1=Z,
        inside=np.zeros_like(X, dtype=bool),
        field_maps={"initial": (zero, zero), "scattered": (zero, zero), "total": (zero, zero)},
        plane="y",
        plane_value=0.0,
        axis_0_label="x",
        axis_1_label="z",
    )

    out = save_simulation_h5(run, near, tmp_path / "no_scatter.h5")
    loaded = cast(dict[str, Any], load_simulation_h5(out))
    geometry = cast(dict[str, Any], loaded["geometry"])
    solution = cast(dict[str, Any], loaded["solution"])

    geometry_particles = geometry["particles"]
    assert isinstance(geometry_particles, ParticleCollection)
    assert len(geometry_particles) == 0
    assert "positions" not in geometry
    assert np.asarray(solution["coeffs"]).shape[0] == 0
    assert "far_field" in loaded
    assert "diagnostics" in loaded
    if theta is not None:
        diagnostics = loaded["diagnostics"]
        assert run.power is not None
        power = diagnostics["power"]
        assert run.power.forward is not None and run.power.backward is not None
        assert power["forward"] == run.power.forward.to_mapping()
        assert power["backward"] == run.power.backward.to_mapping()
        assert power["outgoing_power"] == run.power.outgoing_power
        if theta == np.pi:
            assert power["transmission_direction"] == "backward"
            assert power["transmittance"] == run.power.transmittance
        else:
            assert "transmission_direction" not in power
            assert "reflectance" not in power and "transmittance" not in power


@pytest.mark.parametrize("host", [1.0, 1.33 + 0.1j])
def test_save_simulation_h5_geometry_loads_particles(tmp_path, host):
    source = PlaneWave(
        wavelength=550.0,
        medium_n=host,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=host,
        lmax=2,
        solver_method="direct",
        verbose=False,
    )
    particles = spheres_from_arrays(
        positions=np.array([[0.0, 0.0, 0.0]], dtype=float),
        radii=np.array([120.0], dtype=float),
        refractive_indices=np.array([1.5 + 0.01j], dtype=np.complex128),
    )
    sim = Simulation(cfg, particles=particles)
    run = sim.run(source, include_farfield=False)

    near = compute_near_field_slice(
        run,
        axis_0_min=-150,
        axis_0_max=150,
        axis_1_min=-150,
        axis_1_max=150,
        dx=150,
        show_progress=False,
    )
    out = save_simulation_h5(run, near, tmp_path / "particle_roundtrip.h5")
    loaded = cast(dict[str, Any], load_simulation_h5(out))
    geometry = cast(dict[str, Any], loaded["geometry"])
    geometry_particles = cast(ParticleCollection, geometry["particles"])

    assert isinstance(geometry_particles, ParticleCollection)
    assert len(geometry_particles) == 1
    assert geometry_particles[0] == particles[0]
    assert geometry["attrs"]["n_medium"] == host
    import h5py

    with h5py.File(out, "r") as h5:
        assert h5["far_field"].attrs["k_medium"] == run.k == 2 * np.pi / 550 * host
    if complex(host).imag:
        assert "power" not in loaded["diagnostics"]
        assert "cross_sections" not in loaded["diagnostics"]
    saved = cast(dict[str, Any], loaded["near_field_components"])
    np.testing.assert_array_equal(saved["inside"], near.inside)
    assert np.any(near.inside) and not np.all(near.inside)
    for key, values, internal in zip(
        ("E", "H"), near.field_maps["total"], near.field_maps["internal"], strict=True
    ):
        np.testing.assert_array_equal(saved["fields"]["total"][key], values)
        np.testing.assert_array_equal(values[near.inside], internal[near.inside])


def test_save_simulation_h5_accepts_minimal_result_retention(tmp_path):
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
    )
    sim = Simulation(
        SimulationConfig(
            wavelength=550.0,
            n_medium=1.0 + 0j,
            lmax=1,
            solver_method="direct",
            verbose=False,
        ),
        particles=[
            Sphere(
                position=(0.0, 0.0, 0.0),
                radius=50.0,
                refractive_index=1.5 + 0.0j,
            )
        ],
    )
    run = sim.run(
        source,
        include_farfield=False,
        retention=ResultRetention.minimal(),
    )
    axis_0, axis_1 = np.meshgrid(
        np.linspace(-1.0, 1.0, 2),
        np.linspace(-1.0, 1.0, 2),
        indexing="xy",
    )
    zero = np.zeros((*axis_0.shape, 3), dtype=np.complex128)
    near = NearFieldSlice(
        axis_0=axis_0,
        axis_1=axis_1,
        inside=np.zeros_like(axis_0, dtype=bool),
        field_maps={"total": (zero, zero)},
        plane="y",
        plane_value=0.0,
        axis_0_label="x",
        axis_1_label="z",
    )

    out = save_simulation_h5(run, near, tmp_path / "minimal.h5")

    import h5py

    with h5py.File(out, "r") as h5:
        assert "solution/coeffs" in h5
        assert "solution/rhs" not in h5
        assert "solution/initial_coeffs" not in h5
        assert "solution/residual_history" not in h5


def test_save_complex_periodic_run_preserves_configuration_without_power_payload(tmp_path):
    host = 1.33 + 0.1j
    lattice = RectangularLattice2D(900.0, 950.0)
    source = BlochPlaneWave(
        wavelength=550.0,
        medium_n=host,
        polarization="TE",
        k_parallel=(0.001, -0.0005),
        direction="down",
        reference_point=(20.0, -10.0, 200.0),
    )
    config = SimulationConfig(
        wavelength=550.0,
        n_medium=host,
        lmax=1,
        periodic=PeriodicSpec(lattice, PeriodicOptions(method="rayleigh")),
        solver_method="direct",
        verbose=False,
    )
    run = Simulation(
        config,
        particles=[Sphere(position=(0.0, 0.0, 0.0), radius=30.0, refractive_index=1.5)],
    ).run(source, include_farfield=False)
    assert run.periodic is None

    x, z = np.meshgrid(np.asarray([-1.0, 1.0]), np.asarray([-1.0, 1.0]), indexing="xy")
    zero = np.zeros((*x.shape, 3), dtype=np.complex128)
    near = NearFieldSlice(
        axis_0=x,
        axis_1=z,
        inside=np.zeros_like(x, dtype=bool),
        field_maps={"total": (zero, zero)},
        plane="y",
        plane_value=0.0,
        axis_0_label="x",
        axis_1_label="z",
    )

    path = save_simulation_h5(run, near, tmp_path / "complex_periodic.h5")
    loaded = cast(dict[str, Any], load_simulation_h5(path))
    periodic = cast(dict[str, Any], loaded["periodic_configuration"])

    assert periodic["method"] == "rayleigh"
    assert periodic["unit_cell_area"] == lattice.area
    assert complex(periodic["k_medium"]) == run.k
    np.testing.assert_array_equal(periodic["k_parallel"], source.k_parallel)
    assert periodic["incident_source_type"] == "BlochPlaneWave"
    assert periodic["incident_direction"] == source.direction
    np.testing.assert_array_equal(periodic["incident_reference_point"], source.reference_point)
    assert not bool(periodic["power_diagnostics_available"])
    assert "far_field" not in loaded
    assert "periodic" not in loaded
    diagnostics = cast(dict[str, Any], loaded["diagnostics"])
    assert "power" not in diagnostics


def test_periodic_plane_wave_hdf5_retains_incident_reference_and_axes(tmp_path):
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0,
        polar_angle=0.0,
        azimuthal_angle=0.4,
        focal_point=(15.0, -10.0, 70.0),
        amplitude=0.7 + 0.2j,
        polarization=(0.5 + 0.1j, -0.3j),
    )
    lattice = RectangularLattice2D(900.0, 950.0)
    config = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0,
        lmax=1,
        periodic=PeriodicSpec(lattice, PeriodicOptions(method="directsum", directsum_window=0)),
        solver_method="direct",
        verbose=False,
    )
    run = Simulation(
        config,
        particles=[Sphere(position=(0.0, 0.0, 0.0), radius=20.0, refractive_index=1.5)],
    ).run(source, include_farfield=False)
    x, z = np.meshgrid([-1.0, 1.0], [-1.0, 1.0], indexing="xy")
    zero = np.zeros((*x.shape, 3), dtype=np.complex128)
    near = NearFieldSlice(
        axis_0=x,
        axis_1=z,
        inside=np.zeros_like(x, dtype=bool),
        field_maps={"total": (zero, zero)},
        plane="y",
        plane_value=0.0,
        axis_0_label="x",
        axis_1_label="z",
    )
    path = save_simulation_h5(run, near, tmp_path / "plane_wave_periodic.h5")
    data = cast(dict[str, Any], load_simulation_h5(path))
    meta = cast(dict[str, Any], data["periodic_configuration"])
    assert "power" not in data["periodic"]
    assert "forward" in data["diagnostics"]["power"]
    assert meta["incident_source_type"] == "PlaneWave"
    assert meta["incident_direction"] == "up"
    np.testing.assert_array_equal(meta["incident_reference_point"], source.focal_point)
    np.testing.assert_allclose(meta["incident_amplitude"], source.amplitude)
    np.testing.assert_allclose(meta["incident_jones_coefficients"], source.jones_coefficients())
    assert meta["incident_polar_angle"] == source.polar_angle
    assert meta["incident_azimuthal_angle"] == source.azimuthal_angle
