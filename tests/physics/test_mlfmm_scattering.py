"""Plane-wave power closure for sampled MLFMM scattering."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

import pyceles as pcl
from pyceles._optional import asnumpy
from pyceles.core.operators import CuPyMLFMMCouplingOperator, MLFMMCouplingOperator, MLFMMOptions
from pyceles.core.particles import spheres_from_arrays
from pyceles.core.plane_wave_spectrum import PlaneWaveSpectrum
from pyceles.postprocessing.farfield import scattered_field_plane_wave_pattern
from pyceles.postprocessing.farfield.cross_sections import (
    extinction_cross_section,
    local_absorption_cross_section_from_exciting,
)


def _sampled_power_geometry(sites_per_axis: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12857)
    axis = 6.0 * (np.arange(sites_per_axis) - (sites_per_axis - 1) / 2)
    sites = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    sites += rng.uniform(-0.15, 0.15, size=sites.shape)
    offsets = np.array([[-0.95, 0.0, 0.0], [0.95, 0.0, 0.0]])
    positions = (sites[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    radii = rng.uniform(0.68, 0.78, size=len(positions))
    return positions, radii


def _gauss_scattered_cross_section(
    spectrum: PlaneWaveSpectrum, weights: np.ndarray, k: float, intensity: float
) -> float:
    coeff_te = np.asarray(spectrum.coeff_te, dtype=np.complex128)
    coeff_tm = np.asarray(spectrum.coeff_tm, dtype=np.complex128)
    power = np.abs(coeff_te) ** 2 + np.abs(coeff_tm) ** 2
    azimuthal_step = 2 * np.pi / len(spectrum.alpha)
    return float(4 * np.pi**2 / (k**2 * intensity) * azimuthal_step * np.sum(power @ weights))


@pytest.mark.parametrize(
    ("backend", "sites", "depth"),
    [
        pytest.param("numpy", 3, 2, marks=pytest.mark.slow),
        pytest.param("cupy", 5, 3, marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_sampled_mlfmm_plane_wave_closes_scattered_power_balance(
    backend: Literal["numpy", "cupy"],
    sites: int,
    depth: int,
    dtype: Literal["complex64", "complex128"],
) -> None:
    positions, radii = _sampled_power_geometry(sites)
    k, lmax = 1.33, 3
    assert np.min(k * radii) > 0.85 and np.max(k * radii) > 1.0
    indices = np.where(np.arange(len(radii)) % 2, 1.95, 1.65)
    particles = spheres_from_arrays(
        positions=positions,
        radii=radii,
        refractive_indices=indices,
    )
    source = pcl.PlaneWave(
        2 * np.pi,
        medium_n=k,
        polarization=(0.6, 0.8j),
        polar_angle=0.71,
        azimuthal_angle=0.37,
        focal_point=(0.5, 0.2, -0.3),
        amplitude=1.3 - 0.4j,
    )
    single = dtype == "complex64"
    solver_tolerance = 2e-6 if single else 1e-10
    config = pcl.SimulationConfig(
        wavelength=source.wavelength,
        n_medium=k,
        lmax=lmax,
        solver_method="gmres",
        solver_rtol=solver_tolerance,
        solver_maxiter=100,
        coupling_backend="mlfmm",
        operator_backend=backend,
        compute_dtype=dtype,
        accum_dtype="complex128",
        radial_lut_dr=2 * np.pi / 8192,
        mlfmm_options=MLFMMOptions(
            max_leaf_particles=2,
            max_depth=depth,
            accuracy_level=3,
            order_additive=2,
        ),
        polar_angles=np.linspace(0, np.pi, 9),
        azimuthal_angles=np.arange(8) * np.pi / 4,
        verbose=False,
    )
    simulation = pcl.Simulation(config, particles=particles)
    run = simulation.run(source, include_farfield=False)
    prepared = simulation._prepared_operator_cache
    assert prepared is not None and run.initial_coeffs is not None
    assert isinstance(prepared.coupling, (MLFMMCouplingOperator, CuPyMLFMMCouplingOperator))
    diagnostic = prepared.coupling.hierarchy_diagnostics()
    assert diagnostic["leaf_level"] == depth
    assert diagnostic["stage"] != "direct"
    levels = diagnostic["levels"]
    assert isinstance(levels, dict)
    rows = levels["levels"]
    assert isinstance(rows, list)
    assert any(row["far_offset_count"] for row in rows)
    if depth > 2:
        assert diagnostic["transfer_edges"]
    assert run.solver_result.relative_residual <= 2 * solver_tolerance

    incident = run.initial_coeffs
    coeffs = run.coeffs
    intensity = abs(source.amplitude) ** 2 * sum(
        abs(value) ** 2 for value in source.jones_coefficients()
    )
    extinction = extinction_cross_section(source, incident, coeffs, k0=run.k0, n_medium=k)
    assert extinction > 0
    exciting = incident.astype(np.complex128).reshape(-1) + asnumpy(
        prepared.apply_W(coeffs.reshape(-1))
    ).reshape(-1)
    absorption = local_absorption_cross_section_from_exciting(
        source, exciting, coeffs, k0=run.k0, n_medium=k
    )
    local_absorption_tolerance = 2e-6 if single else 1e-10
    assert abs(absorption) / extinction < local_absorption_tolerance

    integrals = []
    for count in (64, 96):
        mu, weights = np.polynomial.legendre.leggauss(count)
        spectrum = scattered_field_plane_wave_pattern(
            positions,
            coeffs,
            k,
            lmax,
            np.arccos(mu[::-1]),
            np.arange(2 * count) * np.pi / count,
            backend=backend,
            dtype=dtype,
        )
        integrals.append(_gauss_scattered_cross_section(spectrum, weights[::-1], k, intensity))
    scattering = integrals[-1]
    assert scattering > 0
    quadrature_tolerance = 1e-6 if single else 1e-12
    np.testing.assert_allclose(integrals[0], scattering, rtol=quadrature_tolerance, atol=0)
    assert abs(extinction - scattering - absorption) / extinction < 1e-6

    if backend == "numpy":
        reference_config = replace(
            config,
            coupling_backend="pairwise",
            compute_dtype="complex128",
            solver_rtol=1e-11,
        )
        reference = pcl.Simulation(reference_config, particles=particles).run(
            source, include_farfield=False
        )
        assert reference.solver_result.relative_residual <= 2e-11
        relative_error = np.linalg.norm(coeffs - reference.coeffs) / np.linalg.norm(
            reference.coeffs
        )
        assert relative_error < 1e-5
