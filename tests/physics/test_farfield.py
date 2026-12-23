from typing import Any

import numpy as np
import pytest
from _flux_oracle import circumsphere_absorbed_power_quadrature

from pyceles.core.fields import BesselBeam, GaussianBeam, PlaneWave, SLMSource
from pyceles.core.indexing import index_vswf, n_modes
from pyceles.core.particles import (
    LayeredSphere,
    ParticleCollection,
    Spheroid,
    spheres_from_arrays,
)
from pyceles.core.plane_wave_spectrum import PlaneWaveSpectrum
from pyceles.core.tmatrix import mie_cross_sections
from pyceles.postprocessing.farfield import (
    CrossSectionBalance,
    PowerBalance,
    PowerFluxDecomposition,
    extinction_cross_section,
    finite_beam_power_balance,
    incident_power_from_pwp,
    local_absorbed_power_from_exciting,
    local_power_balance_from_exciting,
    plane_wave_cross_section_balance,
    pwp_power_decomposition,
    pwp_power_flux,
    scattered_field_plane_wave_pattern,
    scattering_cross_section,
    total_field_plane_wave_pattern,
    total_scattering_cross_section,
)
from pyceles.simulation import Simulation, SimulationConfig


def _required_float(value: float | None) -> float:
    assert value is not None
    return value


def _single_sphere_particles(
    radius: float,
    n_particle: complex,
    *,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> ParticleCollection:
    return spheres_from_arrays(
        positions=np.array([position], dtype=float),
        radii=np.array([radius], dtype=float),
        refractive_indices=np.array([n_particle], dtype=np.complex128),
    )


def _dummy_spectrum(
    alpha: np.ndarray,
    beta: np.ndarray,
    coeff_te: np.ndarray,
    coeff_tm: np.ndarray | None = None,
) -> PlaneWaveSpectrum:
    agrid = alpha[:, None]
    bgrid = beta[None, :]
    if coeff_tm is None:
        coeff_tm = np.zeros_like(coeff_te)
    return PlaneWaveSpectrum(
        alpha,
        beta,
        np.sin(bgrid) * np.cos(agrid),
        np.sin(bgrid) * np.sin(agrid),
        np.cos(bgrid) * np.ones_like(agrid),
        coeff_te,
        coeff_tm,
    )


def test_power_decomposition_identity_forward():
    alpha = np.linspace(0.0, 2 * np.pi, 21)
    beta = np.linspace(0.0, np.pi, 41)
    rng = np.random.default_rng(3)

    gi_te = rng.standard_normal((alpha.size, beta.size)) + 1j * rng.standard_normal(
        (alpha.size, beta.size)
    )
    gi_tm = rng.standard_normal((alpha.size, beta.size)) + 1j * rng.standard_normal(
        (alpha.size, beta.size)
    )
    gs_te = 0.1 * (
        rng.standard_normal((alpha.size, beta.size))
        + 1j * rng.standard_normal((alpha.size, beta.size))
    )
    gs_tm = 0.1 * (
        rng.standard_normal((alpha.size, beta.size))
        + 1j * rng.standard_normal((alpha.size, beta.size))
    )

    initial = _dummy_spectrum(alpha, beta, gi_te, gi_tm)
    scattered = _dummy_spectrum(alpha, beta, gs_te, gs_tm)

    d = pwp_power_decomposition(
        initial,
        scattered,
        k0=1.3,
        k_medium=2.1,
        direction="forward",
    )
    assert np.isclose(
        d.total_power,
        d.initial_power + d.scattered_power + d.interference_power,
    )

    total = total_field_plane_wave_pattern(initial, scattered)
    direct = pwp_power_flux(total, k0=1.3, k_medium=2.1, direction="forward")
    assert d.direction == "forward"
    assert np.isclose(d.total_power, direct)
    assert d.to_mapping() == {
        "direction": "forward",
        "initial_power": d.initial_power,
        "scattered_power": d.scattered_power,
        "interference_power": d.interference_power,
        "total_power": d.total_power,
    }


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_weak_interference_survives_power_decomposition(direction, dtype):
    alpha = np.array([0.1, 0.5, 2.3, 5.2])
    beta = np.array([0.0, 0.7, 1.2, 1.9, 2.7, np.pi])
    te = np.full((alpha.size, beta.size), 1 + 2j, dtype=dtype)
    tm = np.full_like(te, 2 - 3j)
    scale = 2.0**-60
    initial = _dummy_spectrum(alpha, beta, te, tm)
    scattered = _dummy_spectrum(alpha, beta, scale * te, -scale * tm)
    result = pwp_power_decomposition(initial, scattered, k0=1, k_medium=1, direction=direction)
    # TE and TM contribute with opposite signs and squared amplitudes 5 and 13.
    expected = 2 * scale * (5 - 13) / (5 + 13)
    np.testing.assert_allclose(
        result.interference_power / result.initial_power, expected, rtol=2e-15
    )


@pytest.mark.parametrize("gap", [0.0, 1e-6, 1.2])
def test_periodic_flux_includes_the_closing_azimuth_interval(gap: float) -> None:
    alpha = np.array([0.0, 0.3, 1.7, 2 * np.pi - gap])
    beta = np.array([0.0, np.pi / 2])
    intensity = np.array([1.0, 2.0, 0.5, 1.0])
    spectrum = _dummy_spectrum(alpha, beta, np.sqrt(intensity[:, None]) * np.ones(2))
    expected = np.trapezoid(intensity, alpha) + gap * intensity[0]
    flux = pwp_power_flux(spectrum, k0=1, k_medium=1, direction="forward")
    np.testing.assert_allclose(flux, 2 * np.pi**2 * (np.pi / 4) * expected, rtol=2e-15)


def test_incident_power_from_pwp_matches_forward_plus_backward_flux():
    alpha = np.linspace(0.0, 2 * np.pi, 21, endpoint=False)
    beta = np.linspace(0.0, np.pi, 31)
    rng = np.random.default_rng(9)
    initial = _dummy_spectrum(
        alpha,
        beta,
        rng.standard_normal((alpha.size, beta.size))
        + 1j * rng.standard_normal((alpha.size, beta.size)),
        rng.standard_normal((alpha.size, beta.size))
        + 1j * rng.standard_normal((alpha.size, beta.size)),
    )
    k0 = 2.0 * np.pi / 550.0
    k_medium = 2.0 * np.pi / 550.0

    p_ref = pwp_power_flux(initial, k0=k0, k_medium=k_medium, direction="forward") + pwp_power_flux(
        initial, k0=k0, k_medium=k_medium, direction="backward"
    )
    p_inc = incident_power_from_pwp(initial, k0=k0, k_medium=k_medium)
    np.testing.assert_allclose(p_inc, p_ref, rtol=1e-13, atol=1e-13)


def test_power_decomposition_rejects_plane_wave_source():
    alpha = np.linspace(0.0, 2 * np.pi, 9)
    beta = np.linspace(0.0, np.pi, 17)
    coeff = np.zeros((alpha.size, beta.size), dtype=np.complex128)
    p = _dummy_spectrum(alpha, beta, coeff)
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )

    with pytest.raises(ValueError, match="undefined"):
        pwp_power_decomposition(
            p,
            p,
            k0=2.0 * np.pi / 550.0,
            k_medium=2.0 * np.pi / 550.0,
            direction="forward",
            source=source,
        )


def test_finite_beam_power_balance_rejects_plane_wave_source():
    alpha = np.linspace(0.0, 2 * np.pi, 9)
    beta = np.linspace(0.0, np.pi, 17)
    coeff = np.zeros((alpha.size, beta.size), dtype=np.complex128)
    p = _dummy_spectrum(alpha, beta, coeff)
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )

    with pytest.raises(ValueError, match="undefined"):
        finite_beam_power_balance(
            source,
            p,
            p,
            k0=2.0 * np.pi / 550.0,
            k_medium=2.0 * np.pi / 550.0,
        )


def test_finite_beam_power_balance_returns_finite_diagnostics():
    alpha = np.linspace(0.0, 2 * np.pi, 9)
    beta = np.linspace(0.0, np.pi, 17)
    coeff_initial = np.ones((alpha.size, beta.size), dtype=np.complex128)
    coeff_initial[:, beta >= np.pi / 2] = 0
    coeff_scattered = np.zeros((alpha.size, beta.size), dtype=np.complex128)
    p_initial = _dummy_spectrum(alpha, beta, coeff_initial)
    p_scattered = _dummy_spectrum(alpha, beta, coeff_scattered)
    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        beam_width=1000.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )

    out = finite_beam_power_balance(
        source,
        p_initial,
        p_scattered,
        k0=2.0 * np.pi / 550.0,
        k_medium=2.0 * np.pi / 550.0,
    )
    incident = _required_float(out.incident_power)
    transmittance = _required_float(out.transmittance)
    reflectance = _required_float(out.reflectance)
    flux_defect = _required_float(out.flux_defect)
    flux_defect_fraction = _required_float(out.flux_defect_fraction)
    assert np.isfinite(incident)
    assert np.isfinite(transmittance)
    assert np.isfinite(reflectance)
    assert np.isfinite(flux_defect)
    assert np.isfinite(flux_defect_fraction)


def test_local_absorbed_power_from_exciting_matches_manual_prefactor():
    rng = np.random.default_rng(20260412)
    e = rng.standard_normal(64) + 1j * rng.standard_normal(64)
    x = rng.standard_normal(64) + 1j * rng.standard_normal(64)
    k0 = 2.0 * np.pi / 550.0
    n_medium = 1.33 + 0j
    n_real = float(np.real(n_medium))
    k_medium = k0 * n_real
    pref = (np.pi * n_real) / (2.0 * (k_medium**2))
    term_ex = float(np.real(np.vdot(e, x)))
    term_xx = float(np.real(np.vdot(x, x)))
    ref = float(pref * (-term_ex - term_xx))
    got = local_absorbed_power_from_exciting(
        e,
        x,
        k0=k0,
        n_medium=n_medium,
    )
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_local_absorbed_power_from_exciting_scales_inverse_with_n_medium():
    # Hold (e, x) fixed: the finite-power prefactor scales as 1 / n_medium.
    e = np.asarray([1.0 + 2.0j, -0.5 + 0.75j, 0.25 - 1.5j], dtype=np.complex128)
    x = np.asarray([-0.3 + 0.2j, 0.8 - 1.1j, -0.4 + 0.6j], dtype=np.complex128)
    k0 = 2.0 * np.pi / 550.0
    p_n1 = local_absorbed_power_from_exciting(
        e,
        x,
        k0=k0,
        n_medium=1.0 + 0j,
    )
    p_n12 = local_absorbed_power_from_exciting(
        e,
        x,
        k0=k0,
        n_medium=1.2 + 0j,
    )
    np.testing.assert_allclose(p_n12 / p_n1, 1.0 / 1.2, rtol=1e-13, atol=1e-13)


def test_power_balance_mapping_avoids_duplicate_normalized_particle_vector():
    power = PowerBalance(
        forward=PowerFluxDecomposition("forward", 2, 1, -2, 1),
        backward=PowerFluxDecomposition("backward", 0, 0.5, 0, 0.5),
        local_absorbed_power=0.5,
        local_absorbed_power_per_particle=np.array([0.2, 0.3]),
    )

    mapping = power.to_mapping()

    raw = mapping["local_absorbed_power_per_particle"]
    assert isinstance(raw, np.ndarray)
    np.testing.assert_allclose(raw, [0.2, 0.3])
    assert mapping["transmission_direction"] == "forward"
    assert mapping["outgoing_power"] == 1.5
    flat = power.to_mapping(flat=True)
    assert flat["forward_total_power"] == 1
    assert flat["backward_initial_power"] == 0
    assert all(not np.asarray(v).dtype.hasobject for v in flat.values() if v is not None)
    assert "local_absorptance_per_particle" not in mapping
    normalized = power.local_absorptance_per_particle
    assert normalized is not None
    np.testing.assert_allclose(normalized, [0.1, 0.15])


def test_power_balance_replacement_derives_channels_without_stale_totals():
    from dataclasses import replace

    balance = PowerBalance(
        forward=PowerFluxDecomposition("forward", 4, 2, -4, 2),
        backward=PowerFluxDecomposition("backward", 0, 1, 0, 1),
    )
    swapped = replace(
        balance,
        forward=PowerFluxDecomposition("forward", 0, 0.5, 0, 0.5),
        backward=PowerFluxDecomposition("backward", 4, 1, -4, 1),
    )
    assert swapped.transmission_direction == "backward"
    assert swapped.transmitted_power == 1
    assert swapped.reflected_power == 0.5
    assert swapped.outgoing_power == 1.5
    assert swapped.flux_defect == 2.5
    with pytest.raises(ValueError, match="together"):
        replace(balance, backward=None)
    with pytest.raises(ValueError, match="directions"):
        replace(balance, forward=balance.backward)
    with pytest.raises(ValueError, match="nonnegative"):
        PowerFluxDecomposition("forward", 1, 0, 0, -1)


def test_local_power_balance_includes_per_particle_contributions():
    rng = np.random.default_rng(20260413)
    n_particles = 3
    nmodes = 7
    e = rng.standard_normal((n_particles, nmodes)) + 1j * rng.standard_normal((n_particles, nmodes))
    x = rng.standard_normal((n_particles, nmodes)) + 1j * rng.standard_normal((n_particles, nmodes))
    out = local_power_balance_from_exciting(
        e,
        x,
        k0=2.0 * np.pi / 550.0,
        n_medium=1.0 + 0j,
        n_particles=n_particles,
        nmodes_per_particle=nmodes,
    )
    assert out.local_absorbed_power is not None
    assert out.local_absorbed_power_per_particle is not None
    pvec = np.asarray(out.local_absorbed_power_per_particle, dtype=float)
    assert pvec.shape == (n_particles,)
    np.testing.assert_allclose(np.sum(pvec), out.local_absorbed_power, rtol=1e-13, atol=1e-13)


def test_finite_beam_power_balance_exposes_local_and_closure_terms():
    alpha = np.linspace(0.0, 2 * np.pi, 13, endpoint=False)
    beta = np.linspace(0.0, np.pi, 17)
    initial_coeff = np.ones((alpha.size, beta.size), dtype=np.complex128)
    initial_coeff[:, beta >= np.pi / 2] = 0
    scattered_coeff = 0.03 * np.ones_like(initial_coeff)
    initial = _dummy_spectrum(alpha, beta, initial_coeff)
    scattered = _dummy_spectrum(alpha, beta, scattered_coeff)
    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        beam_width=1000.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    out = finite_beam_power_balance(
        source,
        initial,
        scattered,
        k0=2.0 * np.pi / 550.0,
        k_medium=2.0 * np.pi / 550.0,
        local_absorbed_power=0.123,
    )
    flux_defect = _required_float(out.flux_defect)
    incident = _required_float(out.incident_power)
    transmitted = _required_float(out.transmitted_power)
    reflected = _required_float(out.reflected_power)
    flux_fraction = _required_float(out.flux_defect_fraction)
    transmittance = _required_float(out.transmittance)
    reflectance = _required_float(out.reflectance)
    closure_error = _required_float(out.closure_error)
    local_power = _required_float(out.local_absorbed_power)
    local_fraction = _required_float(out.local_absorptance)
    np.testing.assert_allclose(
        flux_defect,
        incident - transmitted - reflected,
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        flux_fraction,
        1.0 - transmittance - reflectance,
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        closure_error,
        flux_defect - local_power,
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        local_fraction,
        local_power / incident,
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.reference
def test_finite_beam_power_balance_uses_initial_pwp_for_tilted_sources():
    alpha = np.linspace(0.0, 2 * np.pi, 25, endpoint=False)
    beta = np.linspace(0.0, np.pi, 37)
    k0 = 2.0 * np.pi / 550.0
    k_medium = 2.0 * np.pi / 550.0

    # Deliberately synthetic initial spectrum so the reference is fully defined
    # by the provided PWP (not by beam-width/tilt analytic shortcuts).
    initial_coeff = np.ones((alpha.size, beta.size), dtype=np.complex128)
    zero_coeff = np.zeros_like(initial_coeff)
    initial = _dummy_spectrum(alpha, beta, initial_coeff)
    scattered = _dummy_spectrum(alpha, beta, zero_coeff)

    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.7,
        azimuthal_angle=0.4,
        beam_width=1300.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    out = finite_beam_power_balance(
        source,
        initial,
        scattered,
        k0=k0,
        k_medium=k_medium,
    )
    p_initial = incident_power_from_pwp(initial, k0=k0, k_medium=k_medium)
    np.testing.assert_allclose(
        _required_float(out.incident_power), p_initial, rtol=1e-13, atol=1e-13
    )
    assert out.has_flux_balance
    assert out.transmittance is None and out.reflectance is None
    assert out.transmitted_power is None and out.reflected_power is None
    np.testing.assert_allclose(_required_float(out.outgoing_power), p_initial, rtol=1e-14)
    np.testing.assert_allclose(_required_float(out.flux_defect_fraction), 0, atol=1e-14)


@pytest.mark.parametrize("theta", [0.0, np.pi / 2, np.pi])
def test_source_only_gaussian_conserves_power_for_both_sides(theta):
    source = GaussianBeam(wavelength=2 * np.pi, polar_angle=theta, beam_width=4)
    cfg = SimulationConfig(
        wavelength=2 * np.pi,
        polar_angles=np.linspace(0, np.pi, 181),
        azimuthal_angles=np.linspace(0, 2 * np.pi, 180, endpoint=False),
        verbose=False,
    )
    run = Simulation(cfg, particles=[]).run(source)
    power = run.power
    assert power is not None and power.has_flux_balance
    np.testing.assert_allclose(_required_float(power.flux_defect_fraction), 0, atol=1e-14)
    assert power.forward is not None and power.backward is not None
    for side in (power.forward, power.backward):
        assert side.total_power == side.initial_power
        assert side.interference_power == side.scattered_power == 0
    if theta == np.pi / 2:
        assert power.transmission_direction is None
        assert power.reflectance is None and power.transmittance is None
    else:
        assert power.transmission_direction == ("forward" if theta == 0 else "backward")
        assert _required_float(power.reflectance) <= np.finfo(float).eps ** 2
        np.testing.assert_allclose(_required_float(power.transmittance), 1, rtol=1e-14)


@pytest.mark.parametrize("reverse", [False, True])
def test_finite_beam_channels_follow_the_sampled_incident_side(reverse):
    alpha = np.arange(4) * np.pi / 2
    beta = np.linspace(0, np.pi, 5)
    incident = np.zeros((4, 5), complex)
    incident[:, 3 if reverse else 1] = 1
    scattered = -0.5 * incident + 0.25j * incident[:, ::-1]
    # Keep the source descriptor fixed. Only the sampled ray direction changes.
    balance = finite_beam_power_balance(
        GaussianBeam(wavelength=2 * np.pi, beam_width=4),
        _dummy_spectrum(alpha, beta, incident),
        _dummy_spectrum(alpha, beta, scattered),
        k0=1,
        k_medium=1,
    )
    assert balance.transmission_direction == ("backward" if reverse else "forward")
    np.testing.assert_allclose(_required_float(balance.transmittance), 0.25, rtol=1e-14)
    np.testing.assert_allclose(_required_float(balance.reflectance), 0.0625, rtol=1e-14)


def test_two_sided_flux_retains_coherent_cancellation_and_unpolarized_average():
    from pyceles.simulation.results import average_power_balances

    alpha = np.arange(4) * np.pi / 2
    beta = np.linspace(0, np.pi, 5)
    incident = np.ones((4, 5), complex)
    delta = 2.0**-30
    balance = finite_beam_power_balance(
        GaussianBeam(wavelength=2 * np.pi, beam_width=4),
        _dummy_spectrum(alpha, beta, incident),
        _dummy_spectrum(alpha, beta, (delta - 1) * incident),
        k0=1,
        k_medium=1,
        local_absorbed_power=None,
        local_absorbed_power_per_particle=None,
    )
    forward, backward = balance.forward, balance.backward
    assert forward is not None and backward is not None
    for decomposition in (forward, backward):
        np.testing.assert_allclose(
            decomposition.total_power / decomposition.initial_power, delta**2, rtol=1e-14
        )
    assert balance.outgoing_power == forward.total_power + backward.total_power
    assert balance.reflectance is None and balance.transmittance is None
    p0 = _required_float(balance.incident_power)
    np.testing.assert_allclose(_required_float(balance.outgoing_power) / p0, delta**2, rtol=1e-14)
    other = PowerBalance(
        forward=PowerFluxDecomposition("forward", p0, 0, 0, p0),
        backward=PowerFluxDecomposition("backward", 0, 0, 0, 0),
    )
    mixed = average_power_balances(balance, other)
    assert mixed.has_flux_balance and mixed.reflectance is None and mixed.transmittance is None
    assert mixed.to_mapping()["outgoing_power"] == mixed.outgoing_power
    np.testing.assert_allclose(_required_float(mixed.flux_defect_fraction), 0.5, rtol=1e-14)


@pytest.mark.parametrize("reverse", [False, True])
def test_roundoff_sized_counterpropagating_incidence_retains_coherent_flux(reverse):
    alpha = np.arange(4) * np.pi / 2
    beta = np.linspace(0, np.pi, 5)
    incident = np.zeros((4, 5), complex)
    incident[:, 3 if reverse else 1] = 1
    incident[:, 1 if reverse else 3] = np.finfo(float).eps / 2
    balance = finite_beam_power_balance(
        GaussianBeam(wavelength=2 * np.pi, beam_width=4),
        _dummy_spectrum(alpha, beta, incident),
        _dummy_spectrum(alpha, beta, -incident),
        k0=1,
        k_medium=1,
    )
    assert balance.transmittance == 0
    assert balance.reflectance == 0
    assert balance.outgoing_power == 0


def test_average_power_balances_preserves_lab_channels_without_a_common_incident_side():
    from pyceles.simulation.results import average_power_balances

    forward = PowerBalance(
        forward=PowerFluxDecomposition("forward", 4, 2, -4, 2),
        backward=PowerFluxDecomposition("backward", 0, 1, 0, 1),
    )
    backward = PowerBalance(
        forward=PowerFluxDecomposition("forward", 0, 0.5, 0, 0.5),
        backward=PowerFluxDecomposition("backward", 2, 0.5, -1, 1.5),
    )
    mixed = average_power_balances(forward, backward)
    assert mixed.transmission_direction is None
    assert mixed.reflected_power is None and mixed.transmitted_power is None
    assert mixed.incident_power == 3
    assert mixed.forward == PowerFluxDecomposition("forward", 2, 1.25, -2, 1.25)
    assert mixed.backward == PowerFluxDecomposition("backward", 1, 0.75, -0.5, 1.25)
    assert mixed.outgoing_power == 2.5
    assert mixed.flux_defect == 0.5
    same_side = average_power_balances(forward, forward)
    assert same_side == forward


def test_finite_beam_power_balance_rejects_plane_wave():
    alpha = np.linspace(0.0, 2 * np.pi, 9, endpoint=False)
    beta = np.linspace(0.0, np.pi, 17)
    coeff = np.zeros((alpha.size, beta.size), dtype=np.complex128)
    p = _dummy_spectrum(alpha, beta, coeff)
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )

    with pytest.raises(ValueError, match="PlaneWave"):
        finite_beam_power_balance(
            source,
            p,
            p,
            k0=2.0 * np.pi / 550.0,
            k_medium=2.0 * np.pi / 550.0,
        )


def test_finite_beam_simulation_reports_local_absorption_and_closure():
    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.1,
        azimuthal_angle=0.2,
        beam_width=1200.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    run = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.02j),
    ).run(source)
    assert run.power is not None
    flux_defect = _required_float(run.power.flux_defect)
    incident = _required_float(run.power.incident_power)
    transmitted = _required_float(run.power.transmitted_power)
    reflected = _required_float(run.power.reflected_power)
    closure_error = _required_float(run.power.closure_error)
    local_power = _required_float(run.power.local_absorbed_power)
    local_fraction = _required_float(run.power.local_absorptance)
    np.testing.assert_allclose(
        flux_defect,
        incident - transmitted - reflected,
        rtol=1e-12,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        closure_error,
        flux_defect - local_power,
        rtol=1e-13,
        atol=1e-13,
    )
    pvec = np.asarray(run.power.local_absorbed_power_per_particle, dtype=float)
    avec = np.asarray(run.power.local_absorptance_per_particle, dtype=float)
    assert pvec.shape == (1,)
    assert avec.shape == (1,)
    np.testing.assert_allclose(np.sum(pvec), local_power, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.sum(avec), local_fraction, rtol=1e-13, atol=1e-13)
    assert local_power > 0.0


def test_finite_beam_lossless_cluster_reports_numerical_local_defect():
    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.1,
        azimuthal_angle=0.2,
        beam_width=1200.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    run = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.0j),
    ).run(source)
    assert run.power is not None
    assert run.power.local_absorbed_power is not None
    assert run.power.local_absorbed_power_per_particle is not None
    assert run.power.local_absorptance_per_particle is not None
    np.testing.assert_allclose(
        np.sum(run.power.local_absorbed_power_per_particle),
        run.power.local_absorbed_power,
        rtol=1e-12,
        atol=1e-12,
    )
    flux_defect = _required_float(run.power.flux_defect)
    closure_error = _required_float(run.power.closure_error)
    local_power = _required_float(run.power.local_absorbed_power)
    np.testing.assert_allclose(
        closure_error,
        flux_defect - local_power,
        rtol=1e-13,
        atol=1e-13,
    )


def test_pwp_power_flux_periodic_alpha_endpoint_handling():
    beta = np.linspace(0.0, np.pi, 401)
    alpha_open = np.linspace(0.0, 2 * np.pi, 401, endpoint=False)
    alpha_closed = np.linspace(0.0, 2 * np.pi, 402, endpoint=True)

    coeff_open = np.exp(1j * alpha_open[:, None]) * np.cos(beta)[None, :]
    coeff_closed = np.exp(1j * alpha_closed[:, None]) * np.cos(beta)[None, :]

    p_open = _dummy_spectrum(alpha_open, beta, coeff_open)
    p_closed = _dummy_spectrum(alpha_closed, beta, coeff_closed)

    f_open = pwp_power_flux(p_open, k0=1.7, k_medium=2.3, direction="forward")
    f_closed = pwp_power_flux(p_closed, k0=1.7, k_medium=2.3, direction="forward")
    assert np.isclose(f_open, f_closed, rtol=1e-10, atol=1e-12)


def test_total_scattering_cross_section_requires_plane_wave_source():
    alpha = np.linspace(0.0, 2 * np.pi, 9)
    beta = np.linspace(0.0, np.pi, 17)
    coeff = np.zeros((alpha.size, beta.size), dtype=np.complex128)
    p = _dummy_spectrum(alpha, beta, coeff)
    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        beam_width=1000.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    with pytest.raises(ValueError, match="PlaneWave"):
        total_scattering_cross_section(
            source,
            p,
            k0=2.0 * np.pi / 550.0,
            n_medium=1.0 + 0j,
        )


def test_total_scattering_cross_section_plane_wave_zero_scatter_is_zero():
    alpha = np.linspace(0.0, 2 * np.pi, 9)
    beta = np.linspace(0.0, np.pi, 17)
    coeff = np.zeros((alpha.size, beta.size), dtype=np.complex128)
    p = _dummy_spectrum(alpha, beta, coeff)
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cs = total_scattering_cross_section(
        source,
        p,
        k0=2.0 * np.pi / 550.0,
        n_medium=1.0 + 0j,
    )
    assert np.isclose(cs, 0.0)


def test_scattering_cross_section_density_integrates_to_total():
    alpha = np.linspace(0.0, 2 * np.pi, 81, endpoint=False)
    beta = np.linspace(0.0, np.pi, 121)
    rng = np.random.default_rng(11)
    gte = 0.1 * (
        rng.standard_normal((alpha.size, beta.size))
        + 1j * rng.standard_normal((alpha.size, beta.size))
    )
    gtm = 0.1 * (
        rng.standard_normal((alpha.size, beta.size))
        + 1j * rng.standard_normal((alpha.size, beta.size))
    )

    scattered = _dummy_spectrum(alpha, beta, gte, gtm)
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TM",
        polar_angle=0.4,
        azimuthal_angle=0.9,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.2,
    )
    k0 = 2.0 * np.pi / 550.0
    dcs = scattering_cross_section(
        source,
        scattered,
        k0=k0,
        n_medium=1.0 + 0j,
    )
    assert dcs["te"].shape == gte.shape
    assert dcs["tm"].shape == gtm.shape
    assert dcs["total"].shape == gte.shape
    assert np.all(dcs["te"] >= 0.0)
    assert np.all(dcs["tm"] >= 0.0)

    c_sca = total_scattering_cross_section(
        source,
        scattered,
        k0=k0,
        n_medium=1.0 + 0j,
    )
    sinb = np.sin(beta)[None, :]
    alpha_ext = np.concatenate([alpha, [alpha[0] + 2.0 * np.pi]])
    values_ext = np.concatenate([dcs["total"] * sinb, (dcs["total"] * sinb)[0:1, :]], axis=0)
    int_alpha = np.trapezoid(values_ext, alpha_ext, axis=0)
    c_ref = np.trapezoid(int_alpha, beta)
    np.testing.assert_allclose(c_sca, c_ref, rtol=1e-12, atol=1e-12)


def test_cross_section_balance_mapping_uses_explicit_names():
    balance = CrossSectionBalance(extinction=2.0, scattering=1.25, local_absorption=0.5)
    assert balance.to_mapping() == {
        "extinction": 2.0,
        "scattering": 1.25,
        "local_absorption": 0.5,
        "absorption_by_difference": 0.75,
        "closure_error": 0.25,
    }


@pytest.mark.parametrize("field", ["extinction", "scattering", "local_absorption"])
def test_cross_section_balance_rejects_nonfinite_components(field):
    values = {"extinction": 2.0, "scattering": 1.25, "local_absorption": 0.5}
    values[field] = np.nan
    with pytest.raises(ValueError, match=field):
        CrossSectionBalance(**values)


def test_plane_wave_cross_section_balance_is_invariant_to_global_incident_scale():
    alpha = np.linspace(0.0, 2 * np.pi, 31, endpoint=False)
    beta = np.linspace(0.0, np.pi, 25)
    k0 = 2.0 * np.pi / 550.0
    n_medium = 1.0 + 0j
    rng = np.random.default_rng(23)

    b_ref = rng.standard_normal((3, 7)) + 1j * rng.standard_normal((3, 7))
    x_ref = rng.standard_normal((3, 7)) + 1j * rng.standard_normal((3, 7))
    gte_ref = rng.standard_normal((alpha.size, beta.size)) + 1j * rng.standard_normal(
        (alpha.size, beta.size)
    )
    gtm_ref = rng.standard_normal((alpha.size, beta.size)) + 1j * rng.standard_normal(
        (alpha.size, beta.size)
    )

    scattered_ref = _dummy_spectrum(alpha, beta, gte_ref, gtm_ref)

    source_ref = PlaneWave(
        wavelength=550.0,
        medium_n=n_medium,
        polarization=(1.0 + 0.0j, 1.0j),
        polar_angle=0.4,
        azimuthal_angle=0.9,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    source_scaled = PlaneWave(
        wavelength=550.0,
        medium_n=n_medium,
        polarization=(3.0 + 0.0j, 3.0j),
        polar_angle=0.4,
        azimuthal_angle=0.9,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=2.0,
    )
    scale = 6.0

    cs_ref = plane_wave_cross_section_balance(
        source_ref,
        b_ref,
        x_ref,
        scattered_ref,
        k0=k0,
        n_medium=n_medium,
        local_absorption=0.0,
    )
    cs_scaled = plane_wave_cross_section_balance(
        source_scaled,
        scale * b_ref,
        scale * x_ref,
        _dummy_spectrum(alpha, beta, scale * gte_ref, scale * gtm_ref),
        k0=k0,
        n_medium=n_medium,
        local_absorption=0.0,
    )

    for attribute in ("extinction", "scattering", "local_absorption"):
        np.testing.assert_allclose(
            getattr(cs_scaled, attribute), getattr(cs_ref, attribute), rtol=1e-12, atol=1e-12
        )


def test_plane_wave_cross_section_balance_exposes_local_and_closure():
    alpha = np.linspace(0.0, 2 * np.pi, 31, endpoint=False)
    beta = np.linspace(0.0, np.pi, 25)
    k0 = 2.0 * np.pi / 550.0
    n_medium = 1.0 + 0j
    rng = np.random.default_rng(71)

    b = rng.standard_normal((2, 5)) + 1j * rng.standard_normal((2, 5))
    x = rng.standard_normal((2, 5)) + 1j * rng.standard_normal((2, 5))
    gte = rng.standard_normal((alpha.size, beta.size)) + 1j * rng.standard_normal(
        (alpha.size, beta.size)
    )
    gtm = rng.standard_normal((alpha.size, beta.size)) + 1j * rng.standard_normal(
        (alpha.size, beta.size)
    )

    source = PlaneWave(
        wavelength=550.0,
        medium_n=n_medium,
        polarization=(1.0 + 0.0j, 0.5j),
        polar_angle=0.4,
        azimuthal_angle=0.9,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    scattered = _dummy_spectrum(alpha, beta, gte, gtm)

    base = plane_wave_cross_section_balance(
        source,
        b,
        x,
        scattered,
        k0=k0,
        n_medium=n_medium,
        local_absorption=0.0,
    )
    np.testing.assert_allclose(base.local_absorption, 0.0)
    np.testing.assert_allclose(base.closure_error, base.absorption_by_difference)

    override_val = float(base.absorption_by_difference + 0.123)
    overridden = plane_wave_cross_section_balance(
        source,
        b,
        x,
        scattered,
        k0=k0,
        n_medium=n_medium,
        local_absorption=override_val,
    )
    np.testing.assert_allclose(overridden.local_absorption, override_val, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        overridden.closure_error,
        overridden.absorption_by_difference - override_val,
        rtol=0.0,
        atol=0.0,
    )


def test_translated_axial_dipoles_integrate_to_analytic_interference():
    # Translation adds cos(k*d*mu) to the intensity of the pair, so the
    # single-center polynomial quadrature order no longer suffices.
    kd = 20.0
    positions = np.array([[0, 0, 0], [0, 0, kd]])
    coeffs = np.zeros((2, n_modes(1)), dtype=np.complex128)
    coeffs[:, index_vswf(1, 0, 2, 1)] = 1
    mu, weights = np.polynomial.legendre.leggauss(32)
    alpha = np.linspace(0, 2 * np.pi, 5, endpoint=False)

    def power(count: int) -> float:
        spectrum = scattered_field_plane_wave_pattern(
            positions[:count], coeffs[:count], 1.0, 1, np.arccos(mu[::-1]), alpha
        )
        intensity = np.abs(spectrum.coeff_te) ** 2 + np.abs(spectrum.coeff_tm) ** 2
        return float(2 * np.pi * np.mean(intensity @ weights[::-1]))

    # Average cos(k*d*mu) against the axial dipole pattern (1 - mu**2).
    overlap = 3 * (np.sin(kd) - kd * np.cos(kd)) / kd**3
    np.testing.assert_allclose(power(2) / power(1), 2 * (1 + overlap), rtol=2e-13)


@pytest.mark.reference
@pytest.mark.slow
def test_plane_wave_cross_section_balance_matches_single_sphere_mie():
    wavelength = 550.0
    n_medium = 1.0 + 0j
    radius = 80.0
    n_particle = 1.5 + 0.02j

    source = PlaneWave(
        wavelength=wavelength,
        medium_n=n_medium,
        polarization="TE",
        polar_angle=0.7,
        azimuthal_angle=1.1,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=wavelength,
        n_medium=n_medium,
        lmax=8,
        # Tighten cross-section regression tolerance by using a finer
        # integration grid for the scattered-power estimate.
        polar_angles=np.linspace(0.0, np.pi, 121),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False),
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    sim = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=radius, n_particle=n_particle),
    )
    run = sim.run(source)
    assert run.cross_sections is not None
    assert run.initial_coeffs is not None

    cs = plane_wave_cross_section_balance(
        source,
        run.initial_coeffs,
        run.coeffs,
        run.farfield.scattered,
        k0=run.k0,
        n_medium=n_medium,
        local_absorption=run.cross_sections.local_absorption,
    )
    mie = mie_cross_sections(
        lmax=cfg.lmax,
        k_medium=run.k0 * complex(n_medium),
        radius=radius,
        n_particle=n_particle,
        n_medium=n_medium,
    )

    np.testing.assert_allclose(cs.extinction, mie["C_ext"], rtol=2e-11, atol=1e-11)
    np.testing.assert_allclose(cs.scattering, mie["C_sca"], rtol=1e-4, atol=1e-4)
    # Independently integrate the outgoing angular density with explicit
    # Gaussian weights in cos(theta). This isolates amplitude errors from
    # the production sampled-angle trapezoidal integration error.
    mu, weights = np.polynomial.legendre.leggauss(cfg.lmax + 1)
    alpha = np.linspace(0, 2 * np.pi, 4 * cfg.lmax + 1, endpoint=False)
    spectrum = scattered_field_plane_wave_pattern(
        run.positions, run.coeffs, run.k, cfg.lmax, np.arccos(mu[::-1]), alpha
    )
    density = scattering_cross_section(source, spectrum, k0=run.k0, n_medium=n_medium)["total"]
    integrated = np.sum(density * weights[::-1][None, :]) * (2 * np.pi / alpha.size)
    np.testing.assert_allclose(integrated, mie["C_sca"], rtol=2e-11, atol=1e-10)
    np.testing.assert_allclose(cs.local_absorption, mie["C_abs"], rtol=1e-4, atol=1e-4)

    c_ext = extinction_cross_section(
        source,
        run.initial_coeffs,
        run.coeffs,
        k0=run.k0,
        n_medium=n_medium,
    )
    np.testing.assert_allclose(c_ext, cs.extinction, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(run.cross_sections.extinction, cs.extinction, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(run.cross_sections.scattering, cs.scattering, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        run.cross_sections.local_absorption, cs.local_absorption, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        run.cross_sections.closure_error,
        run.cross_sections.absorption_by_difference - run.cross_sections.local_absorption,
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        run.cross_sections.local_absorption,
        mie["C_abs"],
        rtol=1e-10,
        atol=1e-10,
    )


def test_plane_wave_local_absorption_lossless_single_sphere_is_nearly_zero():
    wavelength = 550.0
    n_medium = 1.0 + 0j
    radius = 80.0
    n_particle = 1.5 + 0.0j

    source = PlaneWave(
        wavelength=wavelength,
        medium_n=n_medium,
        polarization="TE",
        polar_angle=0.7,
        azimuthal_angle=1.1,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=wavelength,
        n_medium=n_medium,
        lmax=8,
        polar_angles=np.linspace(0.0, np.pi, 121),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False),
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    run = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=radius, n_particle=n_particle),
    ).run(source)
    assert run.cross_sections is not None

    np.testing.assert_allclose(run.cross_sections.local_absorption, 0.0, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(
        run.cross_sections.closure_error,
        run.cross_sections.absorption_by_difference,
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.parametrize("n_medium", [1.0 + 0j, 1.2 + 0j])
def test_plane_wave_circumsphere_flux_matches_local_absorption_single_sphere(
    n_medium: complex,
):
    wavelength = 550.0
    radius = 80.0
    n_particle = 1.5 + 0.02j

    source = PlaneWave(
        wavelength=wavelength,
        medium_n=n_medium,
        polarization="TE",
        polar_angle=0.7,
        azimuthal_angle=1.1,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=wavelength,
        n_medium=n_medium,
        lmax=8,
        polar_angles=np.linspace(0.0, np.pi, 121),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False),
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    sim = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=radius, n_particle=n_particle),
    )
    run = sim.run(source)
    assert run.cross_sections is not None

    flux_diag = circumsphere_absorbed_power_quadrature(
        coeffs=run.coeffs,
        k=run.k.real,
        lmax=cfg.lmax,
        beam=source,
        polar_angles=cfg.polar_angles,
        azimuthal_angles=cfg.azimuthal_angles,
        particles=sim.particles,
        n_medium=n_medium,
        n_polar=20,
        n_azimuth=40,
        radius_scale=1.05,
        show_progress=False,
        backend="numpy",
        compute_dtype=np.complex128,
        accum_dtype=np.complex128,
    )
    p_abs_particles = np.asarray(flux_diag["P_abs_surface_particles"], dtype=float)
    assert p_abs_particles.shape == (1,)
    assert p_abs_particles[0] == flux_diag["P_abs_surface_total"]

    a_te, a_tm = source.jones_coefficients()
    incident_scale = (
        float(abs(complex(source.amplitude)) ** 2)
        * float(abs(a_te) ** 2 + abs(a_tm) ** 2)
        * float(np.real(n_medium))
        / 2.0
    )
    c_abs_surface = float(flux_diag["P_abs_surface_total"]) / incident_scale
    # This absorbing sphere has nonzero absorption. Use a relative error
    # budget for the cancellation in the signed surface-flux integral.
    np.testing.assert_allclose(
        c_abs_surface,
        float(run.cross_sections.local_absorption),
        rtol=1e-12,
        atol=0,
    )


def test_plane_wave_lossless_cluster_skips_expensive_local_absorption_route(monkeypatch):
    import pyceles.simulation.postprocess as simulation_postprocess_module

    def _should_not_be_called(*args, **kwargs):
        raise AssertionError("Lossless cluster should bypass local-absorption W·x route.")

    monkeypatch.setattr(
        simulation_postprocess_module,
        "_plane_wave_local_absorption_generic_route",
        _should_not_be_called,
    )
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.4,
        azimuthal_angle=0.3,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    particles = spheres_from_arrays(
        positions=np.array([[0.0, 0.0, 0.0], [260.0, 0.0, 0.0]], dtype=float),
        radii=np.array([60.0, 55.0], dtype=float),
        refractive_indices=np.array([1.50 + 0.0j, 1.45 + 0.0j], dtype=np.complex128),
    )
    run = Simulation(cfg, particles=particles).run(source)
    assert run.cross_sections is not None
    np.testing.assert_allclose(run.cross_sections.local_absorption, 0.0, rtol=0.0, atol=0.0)


def test_plane_wave_local_absorption_varies_smoothly_with_weak_absorber():
    wavelength = 550.0
    n_medium = 1.0 + 0j
    source = PlaneWave(
        wavelength=wavelength,
        medium_n=n_medium,
        polarization="TE",
        polar_angle=0.4,
        azimuthal_angle=0.3,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=wavelength,
        n_medium=n_medium,
        lmax=3,
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [260.0, 0.0, 0.0],
            [0.0, 260.0, 0.0],
        ],
        dtype=float,
    )
    radii = np.array([60.0, 55.0, 50.0], dtype=float)
    imag_parts = [0.0, 1e-5, 2e-5, 5e-5]
    c_abs_local: list[float] = []
    delta_closure: list[float] = []

    for imag_part in imag_parts:
        particles = spheres_from_arrays(
            positions=positions,
            radii=radii,
            refractive_indices=np.array(
                [
                    1.50 + 0.0j,
                    1.45 + 1j * imag_part,
                    1.55 + 0.0j,
                ],
                dtype=np.complex128,
            ),
        )
        run = Simulation(cfg, particles=particles).run(source)
        assert run.cross_sections is not None
        c_abs_local.append(float(run.cross_sections.local_absorption))
        delta_closure.append(float(run.cross_sections.closure_error))

    c_abs_local_arr = np.asarray(c_abs_local, dtype=float)
    delta_closure_arr = np.asarray(delta_closure, dtype=float)
    # Local absorption should move continuously and monotonically as one sphere
    # is made weakly lossy from a lossless baseline.
    assert np.all(np.diff(c_abs_local_arr) > 0.0)
    np.testing.assert_allclose(c_abs_local_arr[0], 0.0, rtol=0.0, atol=1e-8)
    # Closure defect is primarily driven by the independent raw estimators and
    # should remain smooth while loss is perturbed.
    np.testing.assert_allclose(
        delta_closure_arr,
        np.full_like(delta_closure_arr, delta_closure_arr[0]),
        rtol=5e-4,
        atol=5e-6,
    )


def test_plane_wave_local_absorption_lossless_layered_sphere_is_nearly_zero():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=4,
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    particle = LayeredSphere(
        position=(0.0, 0.0, 0.0),
        layer_radii=(55.0, 90.0),
        layer_refractive_indices=(1.35 + 0.0j, 1.68 + 0.0j),
    )
    run = Simulation(cfg, particles=[particle]).run(source)
    assert run.cross_sections is not None

    np.testing.assert_allclose(run.cross_sections.local_absorption, 0.0, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(
        run.cross_sections.closure_error,
        run.cross_sections.absorption_by_difference,
        rtol=1e-11,
        atol=1e-11,
    )


def test_plane_wave_local_absorption_lossless_spheroid_is_small():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    # lmax>=6 materially stabilizes the lossless spheroid local-dissipation
    # estimate for this reference geometry.
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=6,
        solver_method="direct",
        verbose=False,
        compute_dtype="complex128",
        accum_dtype="complex128",
    )
    particle = Spheroid(
        position=(0.0, 0.0, 0.0),
        equatorial_radius=60.0,
        polar_radius=95.0,
        refractive_index=1.47 + 0.0j,
        euler_angles=(0.1, 0.35, -0.2),
    )
    run = Simulation(cfg, particles=[particle]).run(source)
    assert run.cross_sections is not None

    np.testing.assert_allclose(run.cross_sections.local_absorption, 0.0, rtol=0.0, atol=1e-8)


def test_plane_wave_cross_section_balance_requires_scattered_pwps():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.3,
        azimuthal_angle=0.2,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    b = np.zeros((1, 8), dtype=np.complex128)
    x = np.zeros((1, 8), dtype=np.complex128)
    with pytest.raises(TypeError):
        plane_wave_cross_section_balance(
            source,
            b,
            x,
            k0=2.0 * np.pi / 550.0,
            n_medium=1.0 + 0j,
        )  # type: ignore[call-arg]


def test_plane_wave_cross_section_balance_requires_local_absorption():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.3,
        azimuthal_angle=0.2,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    alpha = np.linspace(0.0, 2 * np.pi, 13, endpoint=False)
    beta = np.linspace(0.0, np.pi, 11)
    p = _dummy_spectrum(alpha, beta, np.zeros((alpha.size, beta.size), dtype=np.complex128))
    b = np.zeros((1, 8), dtype=np.complex128)
    x = np.zeros((1, 8), dtype=np.complex128)

    with pytest.raises(TypeError):
        plane_wave_cross_section_balance(
            source,
            b,
            x,
            p,
            k0=2.0 * np.pi / 550.0,
            n_medium=1.0 + 0j,
        )  # type: ignore[call-arg]

    cs = plane_wave_cross_section_balance(
        source,
        b,
        x,
        p,
        k0=2.0 * np.pi / 550.0,
        n_medium=1.0 + 0j,
        local_absorption=0.125,
    )
    np.testing.assert_allclose(cs.local_absorption, 0.125, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cs.closure_error, -0.125, rtol=0.0, atol=0.0)

    b_empty = np.zeros((0, 8), dtype=np.complex128)
    x_empty = np.zeros((0, 8), dtype=np.complex128)
    cs_empty = plane_wave_cross_section_balance(
        source,
        b_empty,
        x_empty,
        p,
        k0=2.0 * np.pi / 550.0,
        n_medium=1.0 + 0j,
        local_absorption=0.0,
    )
    np.testing.assert_allclose(cs_empty.extinction, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cs_empty.scattering, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cs_empty.local_absorption, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cs_empty.absorption_by_difference, 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(cs_empty.closure_error, 0.0, rtol=0.0, atol=0.0)


def test_run_polarizations_jones_mixing_consistency():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 1.0j),
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
    )
    sim = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j),
    )
    result = sim.run_polarizations(source)
    mixed = result.mixed
    np.testing.assert_allclose(
        mixed.coeffs,
        result.te.coeffs + 1.0j * result.tm.coeffs,
        rtol=1e-12,
        atol=1e-12,
    )
    assert result.te.cross_sections is not None
    assert result.tm.cross_sections is not None
    assert mixed.cross_sections is not None
    assert np.isfinite(mixed.cross_sections.scattering)
    assert result.unpolarized.cross_sections is not None
    assert int(result.solver_result.rhs_count) == 2


def test_run_polarizations_supports_slm_wrapped_gaussian_source():
    base = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 0.5j),
        polar_angle=0.2,
        azimuthal_angle=0.4,
        beam_width=1400.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )

    def phase_ramp(alpha_grid: np.ndarray, beta_grid: np.ndarray) -> np.ndarray:
        k = 2.0 * np.pi / base.wavelength * np.real(base.medium_n)
        return np.asarray(np.exp(-1j * k * np.sin(beta_grid) * np.cos(alpha_grid) * 50.0))

    source = SLMSource(base_source=base, modulation=phase_ramp)
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
    )
    sim = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j),
    )
    result = sim.run_polarizations(source, include_farfield=False)
    np.testing.assert_allclose(
        result.mixed.coeffs,
        result.jones[0] * result.te.coeffs + result.jones[1] * result.tm.coeffs,
        rtol=1e-10,
        atol=1e-10,
    )


def test_two_sided_finite_beam_polarization_diagnostics_match_direct_channel():
    source = GaussianBeam(
        wavelength=550,
        beam_width=900,
        polar_angle=np.pi / 2,
        polarization=(0.6 + 0.2j, -0.3 + 0.7j),
    )
    cfg = SimulationConfig(
        wavelength=550,
        lmax=2,
        solver_method="direct",
        verbose=False,
        polar_angles=np.linspace(0, np.pi, 37),
        azimuthal_angles=np.linspace(0, 2 * np.pi, 36, endpoint=False),
    )
    sim = Simulation(cfg, particles=_single_sphere_particles(60, 1.5 + 0.01j))
    direct = sim.run(source)
    polarized = sim.run_polarizations(source)
    mixed = polarized.mixed
    for run in (direct, mixed, polarized.te, polarized.tm):
        assert run.power is not None and run.power.transmission_direction is None
        assert run.power.forward is not None and run.power.backward is not None
    assert mixed.power is not None and direct.power is not None
    average = polarized.unpolarized.power
    assert average is not None and average.transmission_direction is None
    assert polarized.te.power is not None and polarized.tm.power is not None
    for side in ("forward", "backward"):
        for key in ("initial_power", "scattered_power", "interference_power", "total_power"):
            np.testing.assert_allclose(
                getattr(getattr(mixed.power, side), key),
                getattr(getattr(direct.power, side), key),
                rtol=2e-12,
            )
            expected = 0.5 * (
                getattr(getattr(polarized.te.power, side), key)
                + getattr(getattr(polarized.tm.power, side), key)
            )
            assert getattr(getattr(average, side), key) == expected


def test_run_polarizations_supports_bessel_beam_source():
    source = BesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=1,
        cone_angle=0.5,
        polar_angle=0.37,
        azimuthal_angle=0.62,
        polarization=(1.0 + 0.0j, -0.7j),
        amplitude=1.0,
        azimuthal_phase=0.2,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        polar_angles=np.linspace(0.0, np.pi, 361),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False),
        verbose=False,
    )
    sim = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j),
    )
    result = sim.run_polarizations(source)
    mixed = result.mixed
    np.testing.assert_allclose(
        mixed.coeffs,
        result.jones[0] * result.te.coeffs + result.jones[1] * result.tm.coeffs,
        rtol=1e-10,
        atol=1e-10,
    )
    assert mixed.power is None
    assert mixed.cross_sections is None


def test_run_polarizations_mixed_precision_runs_without_numpy2_copy_errors():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 1.0j),
        polar_angle=0.3,
        azimuthal_angle=0.2,
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=2,
        solver_method="direct",
        compute_dtype="complex64",
        accum_dtype="complex128",
        verbose=False,
    )
    sim = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=50.0, n_particle=1.45 + 0.01j),
    )
    result = sim.run_polarizations(source)
    np.testing.assert_allclose(
        result.mixed.coeffs,
        result.jones[0] * result.te.coeffs + result.jones[1] * result.tm.coeffs,
        rtol=1e-11,
        atol=1e-11,
    )


def test_run_polarizations_farfield_matches_single_channel_run():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 1.0j),
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    common: dict[str, Any] = dict(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        compute_dtype="complex64",
        accum_dtype="complex128",
        verbose=False,
    )
    particles = _single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j)

    run_single = Simulation(SimulationConfig(**common), particles=particles).run(source)
    result = Simulation(SimulationConfig(**common), particles=particles).run_polarizations(source)
    mixed = result.mixed

    np.testing.assert_allclose(
        mixed.farfield.scattered.coeff_te,
        run_single.farfield.scattered.coeff_te,
        rtol=1e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        mixed.farfield.scattered.coeff_tm,
        run_single.farfield.scattered.coeff_tm,
        rtol=1e-6,
        atol=1e-7,
    )


def test_run_polarizations_uses_one_block_solve_and_two_farfields(monkeypatch):
    import pyceles.simulation.postprocess as simulation_postprocess_module
    import pyceles.simulation.solve as simulation_solve_module

    solve_rhs_shapes = []
    farfield_calls = 0

    solve_linear_system_real = simulation_solve_module.solve_linear_system
    compute_far_field_patterns_real = simulation_postprocess_module.compute_far_field_patterns

    def _solve_linear_system_wrapped(A_mv, b, **kwargs):
        solve_rhs_shapes.append(np.asarray(b).shape)
        return solve_linear_system_real(A_mv, b, **kwargs)

    def _compute_far_field_patterns_wrapped(*args, **kwargs):
        nonlocal farfield_calls
        farfield_calls += 1
        return compute_far_field_patterns_real(*args, **kwargs)

    monkeypatch.setattr(
        simulation_solve_module, "solve_linear_system", _solve_linear_system_wrapped
    )
    monkeypatch.setattr(
        simulation_postprocess_module,
        "compute_far_field_patterns",
        _compute_far_field_patterns_wrapped,
    )

    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 1.0j),
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
    )
    result = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j),
    ).run_polarizations(source)

    assert len(solve_rhs_shapes) == 1
    assert solve_rhs_shapes[0][1] == 2
    assert farfield_calls == 2
    assert int(result.solver_result.rhs_count) == 2
    assert not hasattr(result.te, "solver_result")
    assert not hasattr(result.tm, "solver_result")


def test_solve_sources_reuses_dense_lu_factorization(monkeypatch):
    import pyceles.simulation.solve as simulation_solve_module

    lu_factor_calls = 0
    factorize_dense_matrix_real = simulation_solve_module.factorize_dense_matrix

    def _factorize_wrapped(A_dense, **kwargs):
        nonlocal lu_factor_calls
        lu_factor_calls += 1
        return factorize_dense_matrix_real(A_dense, **kwargs)

    monkeypatch.setattr(
        simulation_solve_module,
        "factorize_dense_matrix",
        _factorize_wrapped,
    )

    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 1.0j),
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        verbose=False,
    )
    sim = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j),
    )

    solved0 = sim.solve_sources({"te": source.with_polarization("TE")})
    solved1 = sim.solve_sources({"tm": source.with_polarization("TM")})

    assert lu_factor_calls == 1
    assert solved0.coeffs["te"].shape == solved1.coeffs["tm"].shape


def test_solve_sources_te_tm_matches_single_runs():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 1.0j),
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="direct",
        compute_dtype="complex64",
        accum_dtype="complex128",
        verbose=False,
    )
    sim = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j),
    )
    solved = sim.solve_sources(
        {
            "te": source.with_polarization("TE"),
            "tm": source.with_polarization("TM"),
        }
    )
    multi = sim.postprocess_sources(solved)
    run_te_single = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j),
    ).run(source.with_polarization("TE"))
    run_tm_single = Simulation(
        cfg,
        particles=_single_sphere_particles(radius=60.0, n_particle=1.5 + 0.01j),
    ).run(source.with_polarization("TM"))

    assert int(multi.solver_result.rhs_count) == 2
    np.testing.assert_allclose(multi["te"].coeffs, run_te_single.coeffs, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(multi["tm"].coeffs, run_tm_single.coeffs, rtol=1e-6, atol=1e-7)


def test_solve_sources_requires_mapping():
    src0 = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    src1 = src0.with_polarization("TM")
    sim = Simulation(
        SimulationConfig(
            wavelength=550.0,
            n_medium=1.0 + 0j,
            lmax=2,
            solver_method="direct",
            verbose=False,
        ),
        particles=_single_sphere_particles(radius=40.0, n_particle=1.45 + 0.01j),
    )
    with pytest.raises(TypeError, match="mapping"):
        sim.solve_sources([src0, src1])  # type: ignore[arg-type]


def test_solve_sources_mapping_labels():
    src0 = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    src1 = src0.with_polarization("TM")
    sim = Simulation(
        SimulationConfig(
            wavelength=550.0,
            n_medium=1.0 + 0j,
            lmax=2,
            solver_method="direct",
            verbose=False,
        ),
        particles=_single_sphere_particles(radius=40.0, n_particle=1.45 + 0.01j),
    )
    solved = sim.solve_sources({"first": src0, "second": src1})
    multi = sim.postprocess_sources(solved)
    assert tuple(multi.labels) == ("first", "second")
    assert set(multi.channels) == {"first", "second"}


def test_postprocess_sources_include_farfield_false_keeps_solve_outputs():
    src0 = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.4,
        azimuthal_angle=0.3,
        amplitude=1.0,
    )
    src1 = src0.with_polarization("TM")
    sim = Simulation(
        SimulationConfig(
            wavelength=550.0,
            n_medium=1.0 + 0j,
            lmax=2,
            solver_method="direct",
            verbose=False,
        ),
        particles=_single_sphere_particles(radius=40.0, n_particle=1.45 + 0.01j),
    )

    solved = sim.solve_sources({"first": src0, "second": src1})
    multi_solve_only = sim.postprocess_sources(solved, include_farfield=False)
    multi_full = sim.postprocess_sources(solved)

    for label in ("first", "second"):
        run0 = multi_solve_only[label]
        run1 = multi_full[label]
        np.testing.assert_allclose(run0.coeffs, run1.coeffs, rtol=1e-7, atol=1e-9)
        assert run0.rhs is not None
        assert run1.rhs is not None
        np.testing.assert_allclose(run0.rhs, run1.rhs, rtol=1e-7, atol=1e-9)
        assert run0.power is None
        assert run0.cross_sections is None
        assert run0.farfield.initial is None
        assert run0.farfield.total is None
        assert int(run0.farfield.scattered.coeff_te.size) == 0
        assert int(run0.farfield.scattered.coeff_tm.size) == 0


def test_simulation_supports_no_particle_source_only_run():
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.3,
        azimuthal_angle=0.2,
        amplitude=1.0,
    )
    cfg = SimulationConfig(
        wavelength=550.0,
        n_medium=1.0 + 0j,
        lmax=3,
        solver_method="gmres",
        solver_rtol=1e-6,
        compute_dtype="complex64",
        accum_dtype="complex128",
        verbose=False,
    )
    run = Simulation(
        cfg,
        particles=[],
    ).run(source)

    assert run.coeffs.shape[0] == 0
    assert run.solver_result.info == 0
    assert int(run.solver_result.iterations) == 0
    np.testing.assert_allclose(run.farfield.scattered.coeff_te, 0.0, atol=0.0)
    np.testing.assert_allclose(run.farfield.scattered.coeff_tm, 0.0, atol=0.0)
    assert run.cross_sections is not None
    np.testing.assert_allclose(run.cross_sections.scattering, 0.0, atol=0.0)
    np.testing.assert_allclose(run.cross_sections.extinction, 0.0, atol=0.0)
    np.testing.assert_allclose(run.cross_sections.local_absorption, 0.0, atol=0.0)


@pytest.mark.parametrize(
    "beta",
    [
        np.linspace(0, np.pi, 10),
        np.linspace(0, np.pi, 11),
        np.array([0.0, 0.2, 0.9, 1.4, 1.8, 2.8, np.pi]),
        np.array([0.1, 0.4, 1.2]),
        np.array([1.8, 2.2, 3.0]),
        np.array([0.4, np.pi / 2]),
        np.array([np.pi / 2, 2.1]),
    ],
)
def test_hemispherical_flux_partitions_sampled_density(beta: np.ndarray) -> None:
    # An affine intensity on the interior of the sphere, with integrand
    # vanishing at the poles. Compute the reference from independent interval
    # integrals, including the fraction on either side of the equator.
    alpha = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    coeff = np.broadcast_to(np.sqrt(1 + 0.3 * beta), (alpha.size, beta.size))
    spectrum = _dummy_spectrum(alpha, beta, coeff)
    density = np.sin(beta) * (1 + 0.3 * beta)
    expected = np.zeros(2)
    for a, b, fa, fb in zip(beta[:-1], beta[1:], density[:-1], density[1:], strict=True):
        t = np.clip((np.pi / 2 - a) / (b - a), 0.0, 1.0)
        fc = fa + t * (fb - fa)
        expected[0] += (b - a) * t * (fa + fc) / 2
        expected[1] += (b - a) * (1 - t) * (fc + fb) / 2
    norm = 4 * np.pi**3  # k0=k_medium=1, azimuth integral 2*pi
    actual = (
        np.array(
            [
                pwp_power_flux(spectrum, k0=1, k_medium=1, direction="forward"),
                pwp_power_flux(spectrum, k0=1, k_medium=1, direction="backward"),
            ]
        )
        / norm
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=1e-15)
    np.testing.assert_allclose(actual.sum(), np.trapezoid(density, beta), rtol=2e-15)
