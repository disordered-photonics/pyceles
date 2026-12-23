from __future__ import annotations

import numpy as np
import pytest

from pyceles.core.angular import trapezoidal_weights
from pyceles.core.conversions import pwp_to_svwf_regular
from pyceles.core.fields import (
    BesselBeam,
    CartesianPolarizedBesselBeam,
    CartesianPolarizedFocusedLaguerreGaussianBeam,
    FocusedLaguerreGaussianBeam,
    GaussianBeam,
    LaguerreGaussianBeam,
    PlaneWave,
    SLMSource,
    incident_coeffs_planewave,
    incident_coeffs_wavebundle_normal_incidence,
    project_source_basis_to_svwf,
    project_source_to_svwf,
)
from pyceles.core.plane_wave_spectrum import PlaneWaveSpectrum
from pyceles.core.sources.beam_kernels import (
    _bessel_add_beta_spike,
    _bessel_ring_beta_kernel,
    _bessel_tilted_ring_kernel,
)
from pyceles.postprocessing.nearfield.initial import compute_initial_field


def test_project_source_to_svwf_matches_planewave_formula():
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [100.0, -20.0, 40.0],
            [-80.0, 35.0, 15.0],
        ],
        dtype=float,
    )
    source = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.21,
        azimuthal_angle=0.7,
        focal_point=(3.0, -5.0, 2.0),
        amplitude=1.2,
    )
    lmax = 3
    polar = np.linspace(0.0, np.pi, 121)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 61, endpoint=False)

    got = project_source_to_svwf(
        positions,
        lmax,
        source,
        polar_angles=polar,
        azimuthal_angles=azimuthal,
    )
    ref = incident_coeffs_planewave(positions, lmax, source)
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)


def test_project_source_to_svwf_matches_gaussian_formula():
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [100.0, -20.0, 40.0],
            [-80.0, 35.0, 15.0],
        ],
        dtype=float,
    )
    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.4,
        beam_width=2000.0,
        focal_point=(3.0, -5.0, 2.0),
        amplitude=1.2,
    )
    lmax = 3
    polar = np.linspace(0.0, np.pi, 301)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 61, endpoint=False)

    got = project_source_to_svwf(
        positions,
        lmax,
        source,
        polar_angles=polar,
        azimuthal_angles=azimuthal,
    )
    ref = incident_coeffs_wavebundle_normal_incidence(positions, lmax, source, polar)
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("polar_angle", [0.0, np.pi])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_gaussian_projection_nonuniform_grid(monkeypatch, polar_angle, dtype):
    # Force multiple batches and include the beam axis, where only J0 survives.
    monkeypatch.setattr("pyceles.core.projection._GAUSSIAN_WORKSPACE_BYTES", 1)
    positions = np.array([[3, -5, 2], [105, -70, 38], [-230, 110, -57]])
    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.3,
        polarization=(0.7 - 0.3j, 0.4j),
        polar_angle=polar_angle,
        azimuthal_angle=0.63,
        beam_width=130.0,
        focal_point=(3.0, -5.0, 2.0),
        amplitude=1.2,
    )
    polar = np.array([0, 0.14, 0.47, 0.8, 1.36, 1.72, 2.1, 2.77, 3.04, np.pi])
    azimuthal = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    k = 2 * np.pi * complex(source.medium_n).real / source.wavelength
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)
    ref = pwp_to_svwf_regular(positions, 10, k=k, spectrum=spectrum)
    got = project_source_to_svwf(positions, 10, source, polar_angles=polar, dtype=dtype)
    assert got.dtype == dtype
    np.testing.assert_allclose(got, ref, rtol=2 * np.finfo(dtype).eps, atol=2e-14)


def test_gaussian_projection_single_active_ring_with_override():
    source = GaussianBeam(
        wavelength=2 * np.pi,
        medium_n=1.0,
        polarization="TE",
        polar_angle=np.pi,
        azimuthal_angle=0.73,
        beam_width=2.0,
    )
    polar = np.array([0.3, 0.9, 2.4])
    positions = np.array([[0, 0, 0], [1, -2, 0.5]])
    spectrum = source.with_polarization("TM").angular_spectrum(
        k=1.0, polar_angles=polar, azimuthal_angles=np.arange(48) * np.pi / 24
    )
    expected = pwp_to_svwf_regular(positions, 1, k=1.0, spectrum=spectrum)
    actual = incident_coeffs_wavebundle_normal_incidence(
        positions, 1, source, polar, polarization_override="TM"
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)


@pytest.mark.parametrize("polar_angle", [0.0, 5e-13, np.pi])
def test_gaussian_angular_spectrum_projection_parity_normal(polar_angle):
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [100.0, -20.0, 40.0],
            [-80.0, 35.0, 15.0],
        ],
        dtype=float,
    )
    source_ref = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=polar_angle,
        azimuthal_angle=0.4,
        beam_width=2000.0,
        focal_point=(3.0, -5.0, 2.0),
        amplitude=1.2,
    )
    lmax = 3
    polar = np.linspace(0.0, np.pi, 1001)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 121, endpoint=False)

    ref = incident_coeffs_wavebundle_normal_incidence(positions, lmax, source_ref, polar)
    k = 2 * np.pi / source_ref.wavelength
    got = pwp_to_svwf_regular(
        positions,
        lmax,
        k=k,
        spectrum=source_ref.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal),
    )
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)

    # An unmodulated wrapper uses the general spectrum field evaluator;
    # compare it with the Gaussian's independent analytic azimuth integral.
    analytic_fields = compute_initial_field(
        positions,
        beam=source_ref,
        k=k,
        n_medium=1.0,
        polar_angles=polar,
        azimuthal_angles=azimuthal,
        show_progress=False,
    )
    spectrum_fields = compute_initial_field(
        positions,
        beam=SLMSource(base_source=source_ref),
        k=k,
        n_medium=1.0,
        polar_angles=polar,
        azimuthal_angles=azimuthal,
        show_progress=False,
    )
    for analytic, spectrum in zip(analytic_fields, spectrum_fields, strict=True):
        np.testing.assert_allclose(spectrum, analytic, rtol=1e-12, atol=1e-14)


def test_pwp_to_svwf_regular_rejects_wavevector_k_inconsistency():
    alpha = np.linspace(0.0, 2.0 * np.pi, 17, endpoint=False)
    beta = np.linspace(0.0, np.pi, 21)
    agrid = alpha[:, None]
    bgrid = beta[None, :]
    k = 2.0 * np.pi / 550.0
    shape = (alpha.size, beta.size)
    spectrum = PlaneWaveSpectrum(
        alpha,
        beta,
        k * np.sin(bgrid) * np.cos(agrid),
        k * np.sin(bgrid) * np.sin(agrid),
        np.broadcast_to(k * np.cos(bgrid), shape) + 0.05 * k,
        np.ones(shape, dtype=np.complex128),
        np.ones(shape, dtype=np.complex128),
    )
    with np.testing.assert_raises_regex(ValueError, "inconsistent with `k`"):
        pwp_to_svwf_regular(
            np.array([[0.0, 0.0, 0.0]], dtype=float),
            1,
            k=k,
            spectrum=spectrum,
        )


def test_gaussian_angular_spectrum_tilted_runs():
    source = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization="TE",
        polar_angle=0.35,
        azimuthal_angle=0.9,
        beam_width=1500.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 101)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 61, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)
    assert spectrum.coeff_te.shape == (azimuthal.size, polar.size)
    assert spectrum.coeff_tm.shape == (azimuthal.size, polar.size)


def test_planewave_jones_mixes_basis_linearly():
    positions = np.array([[0.0, 0.0, 0.0], [15.0, -7.0, 4.0]], dtype=float)
    src = PlaneWave(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 1.0j),
        polar_angle=0.2,
        azimuthal_angle=0.7,
        amplitude=0.9,
    )
    basis = project_source_basis_to_svwf(
        positions,
        3,
        src,
        polar_angles=np.linspace(0.0, np.pi, 41),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 21, endpoint=False),
    )
    got = project_source_to_svwf(
        positions,
        3,
        src,
        polar_angles=np.linspace(0.0, np.pi, 41),
        azimuthal_angles=np.linspace(0.0, 2.0 * np.pi, 21, endpoint=False),
    )
    ref = basis["te"] + 1.0j * basis["tm"]
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_slm_source_identity_modulation_matches_base_projection():
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [100.0, -20.0, 40.0],
            [-80.0, 35.0, 15.0],
        ],
        dtype=float,
    )
    base = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, -0.5j),
        polar_angle=0.33,
        azimuthal_angle=0.5,
        beam_width=1600.0,
        focal_point=(5.0, -3.0, 12.0),
        amplitude=1.1,
    )
    source = SLMSource(base_source=base, modulation=1.0 + 0.0j)
    lmax = 3
    polar = np.linspace(0.0, np.pi, 201)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 121, endpoint=False)

    got = project_source_to_svwf(
        positions,
        lmax,
        source,
        polar_angles=polar,
        azimuthal_angles=azimuthal,
    )
    ref = project_source_to_svwf(
        positions,
        lmax,
        base,
        polar_angles=polar,
        azimuthal_angles=azimuthal,
    )
    np.testing.assert_allclose(got, ref, rtol=5e-12, atol=5e-12)


def test_slm_source_phase_ramp_matches_focal_shift_in_angular_spectrum():
    base = GaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        polarization=(1.0 + 0.0j, 0.7 - 0.2j),
        polar_angle=0.2,
        azimuthal_angle=0.7,
        beam_width=1800.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    k = 2.0 * np.pi / base.wavelength * np.real(base.medium_n)
    dx = 120.0

    def modulation(alpha_grid: np.ndarray, beta_grid: np.ndarray) -> np.ndarray:
        return np.asarray(np.exp(-1j * k * np.sin(beta_grid) * np.cos(alpha_grid) * dx))

    slm = SLMSource(base_source=base, modulation=modulation)
    shifted = GaussianBeam(
        wavelength=base.wavelength,
        medium_n=base.medium_n,
        polarization=base.polarization,
        polar_angle=base.polar_angle,
        azimuthal_angle=base.azimuthal_angle,
        beam_width=base.beam_width,
        focal_point=(dx, 0.0, 0.0),
        amplitude=base.amplitude,
    )

    polar = np.linspace(0.0, np.pi, 181)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 161, endpoint=False)
    spectrum_slm = slm.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)
    spectrum_shift = shifted.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    np.testing.assert_allclose(
        spectrum_slm.coeff_te, spectrum_shift.coeff_te, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        spectrum_slm.coeff_tm, spectrum_shift.coeff_tm, rtol=1e-11, atol=1e-11
    )


@pytest.mark.parametrize("kind", ["gaussian", "laguerre", "focused"])
def test_tilted_beam_retains_transverse_sine_near_axis(kind: str) -> None:
    # In the meridian of a tilted axis the transverse direction is exactly
    # sin(beta - tilt). The cosine cannot resolve its square at this offset.
    tilt = 0.7
    beta = np.array([tilt, tilt + 1e-8])
    alpha = np.array([0.37])
    sb = np.sin(beta - tilt)
    cb = np.cos(beta - tilt)
    source: GaussianBeam | LaguerreGaussianBeam | FocusedLaguerreGaussianBeam
    if kind == "gaussian":
        width = 2e8
        source = GaussianBeam(
            wavelength=2 * np.pi, polar_angle=tilt, azimuthal_angle=alpha[0], beam_width=width
        )
        expected = width**2 / (4 * np.pi) * cb * np.exp(-((width * sb / 2) ** 2))
    elif kind == "laguerre":
        source = LaguerreGaussianBeam(
            wavelength=2 * np.pi,
            polar_angle=tilt,
            azimuthal_angle=alpha[0],
            beam_width=2,
            azimuthal_order_l=1,
        )
        expected = cb * np.sqrt(2) * sb * np.exp(-(sb**2)) / np.pi
    else:
        source = FocusedLaguerreGaussianBeam(
            wavelength=2 * np.pi,
            polar_angle=tilt,
            azimuthal_angle=alpha[0],
            beam_width=2,
            focal_length=2,
            azimuthal_order_l=1,
            sine_condition_apodization=False,
        )
        expected = np.sqrt(2) * sb * np.exp(-(sb**2))
    spectrum = source.angular_spectrum(k=1, polar_angles=beta, azimuthal_angles=alpha)
    np.testing.assert_allclose(spectrum.coeff_te[0], expected, rtol=1e-14, atol=0)
    np.testing.assert_allclose(spectrum.coeff_tm[0], 0, atol=1e-14 * np.max(abs(expected)))


@pytest.mark.parametrize("cone", [0.2, 1e-10])
def test_tilted_bessel_meridian_retains_both_roots(cone):
    # In the axial meridian the roots are tilt +/- cone with unit weights,
    # even when the cosine of the cone is indistinguishable from one.
    tilt = 0.7
    beta = np.linspace(0.1, 3.0, 51)
    alpha = np.array([0.0, np.pi / 2, np.pi])
    ring = _bessel_tilted_ring_kernel(
        alpha=alpha,
        beta=beta,
        polar_angle=tilt,
        azimuthal_angle=0.0,
        cone_angle=cone,
        forward_only=False,
    )
    measure = ring * (np.sin(beta) * trapezoidal_weights(beta))
    # Each moment combines at most four nonnegative interpolation terms.
    # Allow a few rounding steps for deposition and summation.
    np.testing.assert_array_max_ulp(measure.sum(axis=1), [2.0, 0.0, 2.0], maxulp=8)
    np.testing.assert_array_max_ulp(measure @ beta, [2 * tilt, 0, 2 * (np.pi - tilt)], maxulp=8)


@pytest.mark.parametrize("node", [0.2, 0.4, 0.5, 0.9, 1.2])
def test_bessel_spike_preserves_polar_quadrature_moments(node):
    beta = np.array([0, 0.2, 0.4, 0.8, 1.2])
    weights = trapezoidal_weights(beta) * np.sin(beta)
    kernel = _bessel_ring_beta_kernel(beta, node)
    np.testing.assert_allclose(np.sum(kernel * weights), 1, rtol=2e-16)
    np.testing.assert_allclose(np.sum(beta * kernel * weights), node, rtol=2e-16)
    tilted_row = np.zeros_like(beta)
    _bessel_add_beta_spike(kernel=tilted_row, beta=beta, wb=weights, beta_star=node, scale=2.5)
    np.testing.assert_allclose(np.sum(tilted_row * weights), 2.5, rtol=2e-16)
    with pytest.raises(ValueError, match="zero quadrature weight"):
        _bessel_ring_beta_kernel(beta, 0.1)


@pytest.mark.parametrize("source_type", [BesselBeam, CartesianPolarizedBesselBeam])
def test_bessel_first_usable_polar_node_supports_projection_and_fields(source_type):
    beta = np.array([0, 0.2, 0.4, 0.8, 1.2])
    alpha = np.arange(8) * np.pi / 4
    source = source_type(wavelength=550, cone_angle=beta[1])
    positions = np.array([[0, 0, 0], [20, 40, 60]])
    coefficients = source.incident_coeffs(positions, 2, polar_angles=beta, azimuthal_angles=alpha)
    assert np.isfinite(coefficients).all() and np.linalg.norm(coefficients) > 0
    fields = compute_initial_field(
        positions,
        k=2 * np.pi / 550,
        n_medium=1,
        beam=source,
        polar_angles=beta,
        azimuthal_angles=alpha,
        show_progress=False,
    )
    for field in fields:
        assert np.isfinite(field).all() and np.linalg.norm(field) > 0


def test_bessel_beam_angular_spectrum_support_concentrates_on_cone():
    source = BesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=2,
        cone_angle=0.63,
        polarization="TE",
        amplitude=1.0,
        azimuthal_phase=0.2,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 361)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    amp = np.sqrt(np.abs(spectrum.coeff_te) ** 2 + np.abs(spectrum.coeff_tm) ** 2)
    beta_activity = np.sum(amp, axis=0)
    active = np.where(beta_activity > (1e-10 * np.max(beta_activity)))[0]
    assert active.size <= 2
    beta_mean = float(np.sum(polar[active] * beta_activity[active]) / np.sum(beta_activity[active]))
    assert abs(beta_mean - source.cone_angle) <= float(np.max(np.diff(polar)))


def test_bessel_beam_tilted_ring_support_matches_local_cone():
    source = BesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=1,
        cone_angle=0.58,
        polar_angle=0.41,
        azimuthal_angle=0.73,
        polarization="TE",
        amplitude=1.0,
        azimuthal_phase=0.1,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 361)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    amp = np.sqrt(np.abs(spectrum.coeff_te) ** 2 + np.abs(spectrum.coeff_tm) ** 2)
    thresh = 1e-12 * np.max(amp)
    active = amp > thresh
    # Sparse cone discretization: only few active beta bins per alpha.
    active_per_alpha = np.sum(active, axis=1)
    assert float(np.median(active_per_alpha)) <= 6.0

    sx = spectrum.kx / float(k)
    sy = spectrum.ky / float(k)
    sz = spectrum.kz / float(k)
    n0 = np.array(
        [
            np.sin(source.polar_angle) * np.cos(source.azimuthal_angle),
            np.sin(source.polar_angle) * np.sin(source.azimuthal_angle),
            np.cos(source.polar_angle),
        ],
        dtype=float,
    )
    mu = sx * n0[0] + sy * n0[1] + sz * n0[2]
    mu_w = float(np.sum(mu[active] * amp[active]) / np.sum(amp[active]))
    beta_local_w = float(np.arccos(np.clip(mu_w, -1.0, 1.0)))
    assert abs(beta_local_w - source.cone_angle) <= 2.5 * float(np.max(np.diff(polar)))


def test_bessel_beam_oam_phase_advances_with_order_m():
    source = BesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=3,
        cone_angle=0.52,
        polarization="TE",
        amplitude=1.0,
        azimuthal_phase=0.0,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 401)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    beta_activity = np.sum(np.abs(spectrum.coeff_te), axis=0)
    j = int(np.argmax(beta_activity))
    c = np.asarray(spectrum.coeff_te[:, j], dtype=np.complex128)
    da = float(azimuthal[1] - azimuthal[0])
    expected = np.exp(1j * source.order_m * da)
    ratio = c[1:] / c[:-1]
    np.testing.assert_allclose(ratio, expected, rtol=1e-10, atol=1e-10)


def test_bessel_beam_m0_is_cylindrically_symmetric_in_alpha():
    source = BesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=0,
        cone_angle=0.44,
        polarization=(1.0 + 0.0j, 0.6 - 0.3j),
        amplitude=1.0,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 321)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    amp = np.sqrt(np.abs(spectrum.coeff_te) ** 2 + np.abs(spectrum.coeff_tm) ** 2)
    beta_activity = np.sum(amp, axis=0)
    active = np.where(beta_activity > (1e-10 * np.max(beta_activity)))[0]
    profile = np.sum(amp[:, active], axis=1)
    assert float(np.std(profile)) <= 1e-10 * float(np.max(np.abs(profile)))


def test_cartesian_bessel_beam_angular_spectrum_support_concentrates_on_cone():
    source = CartesianPolarizedBesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=2,
        cone_angle=0.63,
        global_polarization=(1.0 + 0.0j, 0.4j, 0.0 + 0.0j),
        amplitude=1.0,
        azimuthal_phase=0.2,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 361)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    amp = np.sqrt(np.abs(spectrum.coeff_te) ** 2 + np.abs(spectrum.coeff_tm) ** 2)
    beta_activity = np.sum(amp, axis=0)
    active = np.where(beta_activity > (1e-10 * np.max(beta_activity)))[0]
    assert active.size <= 2
    beta_mean = float(np.sum(polar[active] * beta_activity[active]) / np.sum(beta_activity[active]))
    assert abs(beta_mean - source.cone_angle) <= float(np.max(np.diff(polar)))


def test_cartesian_bessel_beam_transverse_projection_enforces_maxwell_constraint():
    source = CartesianPolarizedBesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=1,
        cone_angle=0.58,
        polar_angle=0.37,
        azimuthal_angle=0.61,
        global_polarization=(1.0 + 0.0j, 0.2 + 0.1j, 0.3j),
        amplitude=1.0,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 321)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    agrid, bgrid = np.meshgrid(azimuthal, polar, indexing="ij")
    sb = np.sin(bgrid)
    cb = np.cos(bgrid)
    ca = np.cos(agrid)
    sa = np.sin(agrid)
    sx = sb * ca
    sy = sb * sa
    sz = cb

    ephi = np.stack([-sa, ca, np.zeros_like(agrid)], axis=2)
    etheta = np.stack([cb * ca, cb * sa, -sb], axis=2)
    ex = spectrum.coeff_te * ephi[..., 0] + spectrum.coeff_tm * etheta[..., 0]
    ey = spectrum.coeff_te * ephi[..., 1] + spectrum.coeff_tm * etheta[..., 1]
    ez = spectrum.coeff_te * ephi[..., 2] + spectrum.coeff_tm * etheta[..., 2]
    dot = ex * sx + ey * sy + ez * sz
    amp = np.sqrt(np.abs(ex) ** 2 + np.abs(ey) ** 2 + np.abs(ez) ** 2)
    active = amp > (1e-12 * float(np.max(amp)))
    assert np.any(active)
    err = float(np.max(np.abs(dot[active])))
    scale = float(np.max(amp[active]))
    assert err <= 1e-10 * scale


def test_cartesian_bessel_beam_polarization_vector_is_directional_not_amplitude_scaling():
    src_ref = CartesianPolarizedBesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=0,
        cone_angle=0.44,
        global_polarization=(1.0 + 0.0j, 0.5j, 0.0 + 0.0j),
        amplitude=1.0,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    src_scaled = CartesianPolarizedBesselBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        order_m=0,
        cone_angle=0.44,
        global_polarization=(3.0 + 0.0j, 1.5j, 0.0 + 0.0j),
        amplitude=1.0,
        center=(0.0, 0.0, 0.0),
        forward_only=True,
    )
    k = 2.0 * np.pi / src_ref.wavelength * np.real(src_ref.medium_n)
    polar = np.linspace(0.0, np.pi, 241)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False)
    spectrum_ref = src_ref.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)
    spectrum_scaled = src_scaled.angular_spectrum(
        k=k, polar_angles=polar, azimuthal_angles=azimuthal
    )
    np.testing.assert_allclose(
        spectrum_ref.coeff_te, spectrum_scaled.coeff_te, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        spectrum_ref.coeff_tm, spectrum_scaled.coeff_tm, rtol=1e-12, atol=1e-12
    )


def test_cartesian_focused_laguerre_transverse_projection_enforces_maxwell_constraint():
    source = CartesianPolarizedFocusedLaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=0,
        azimuthal_order_l=1,
        polar_angle=0.2,
        azimuthal_angle=0.7,
        global_polarization=(1.0 + 0.0j, 0.3 + 0.1j, 0.2j),
        beam_width=1000.0,
        focal_length=900.0,
        numerical_aperture=0.72,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
        azimuthal_phase=0.0,
        sine_condition_apodization=True,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 321)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    agrid, bgrid = np.meshgrid(azimuthal, polar, indexing="ij")
    sb = np.sin(bgrid)
    cb = np.cos(bgrid)
    ca = np.cos(agrid)
    sa = np.sin(agrid)
    sx = sb * ca
    sy = sb * sa
    sz = cb

    ephi = np.stack([-sa, ca, np.zeros_like(agrid)], axis=2)
    etheta = np.stack([cb * ca, cb * sa, -sb], axis=2)
    ex = spectrum.coeff_te * ephi[..., 0] + spectrum.coeff_tm * etheta[..., 0]
    ey = spectrum.coeff_te * ephi[..., 1] + spectrum.coeff_tm * etheta[..., 1]
    ez = spectrum.coeff_te * ephi[..., 2] + spectrum.coeff_tm * etheta[..., 2]
    dot = ex * sx + ey * sy + ez * sz
    amp = np.sqrt(np.abs(ex) ** 2 + np.abs(ey) ** 2 + np.abs(ez) ** 2)
    active = amp > (1e-12 * float(np.max(amp)))
    assert np.any(active)
    err = float(np.max(np.abs(dot[active])))
    scale = float(np.max(amp[active]))
    assert err <= 1e-10 * scale


def test_cartesian_focused_laguerre_spectrum_respects_numerical_aperture_cutoff():
    source = CartesianPolarizedFocusedLaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=0,
        azimuthal_order_l=0,
        polar_angle=0.0,
        azimuthal_angle=0.0,
        global_polarization=(1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j),
        beam_width=1200.0,
        focal_length=1000.0,
        numerical_aperture=0.45,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
        azimuthal_phase=0.0,
        sine_condition_apodization=True,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 501)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    amp_beta = np.sum(
        np.sqrt(np.abs(spectrum.coeff_te) ** 2 + np.abs(spectrum.coeff_tm) ** 2),
        axis=0,
    )
    active = np.where(amp_beta > (1e-12 * np.max(amp_beta)))[0]
    beta_max = float(np.max(polar[active]))
    beta_cut = float(np.arcsin(source.numerical_aperture / np.real(source.medium_n)))
    assert beta_max <= beta_cut + 2.0 * float(np.max(np.diff(polar)))


def test_cartesian_focused_laguerre_polarization_vector_is_directional_not_amplitude_scaling():
    src_ref = CartesianPolarizedFocusedLaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=0,
        azimuthal_order_l=1,
        polar_angle=0.0,
        azimuthal_angle=0.0,
        global_polarization=(1.0 + 0.0j, 0.2j, 0.0 + 0.0j),
        beam_width=1200.0,
        focal_length=1000.0,
        numerical_aperture=0.7,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
        azimuthal_phase=0.0,
        sine_condition_apodization=True,
    )
    src_scaled = CartesianPolarizedFocusedLaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=0,
        azimuthal_order_l=1,
        polar_angle=0.0,
        azimuthal_angle=0.0,
        global_polarization=(3.0 + 0.0j, 0.6j, 0.0 + 0.0j),
        beam_width=1200.0,
        focal_length=1000.0,
        numerical_aperture=0.7,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
        azimuthal_phase=0.0,
        sine_condition_apodization=True,
    )
    k = 2.0 * np.pi / src_ref.wavelength * np.real(src_ref.medium_n)
    polar = np.linspace(0.0, np.pi, 301)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False)
    spectrum_ref = src_ref.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)
    spectrum_scaled = src_scaled.angular_spectrum(
        k=k, polar_angles=polar, azimuthal_angles=azimuthal
    )
    np.testing.assert_allclose(
        spectrum_ref.coeff_te, spectrum_scaled.coeff_te, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        spectrum_ref.coeff_tm, spectrum_scaled.coeff_tm, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("polar_angle,azimuthal_angle", [(0, 0.4), (0.3, 0.7), (np.pi, 0.4)])
def test_laguerre_gaussian_l0_p0_matches_gaussian_angular_spectrum(polar_angle, azimuthal_angle):
    lg = LaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=0,
        azimuthal_order_l=0,
        polarization=(1.0 + 0.0j, -0.4j),
        polar_angle=polar_angle,
        azimuthal_angle=azimuthal_angle,
        beam_width=1800.0,
        focal_point=(4.0, -3.0, 2.0),
        amplitude=1.2,
        azimuthal_phase=0.0,
    )
    g = GaussianBeam(
        wavelength=lg.wavelength,
        medium_n=lg.medium_n,
        polarization=lg.polarization,
        polar_angle=lg.polar_angle,
        azimuthal_angle=lg.azimuthal_angle,
        beam_width=lg.beam_width,
        focal_point=lg.focal_point,
        amplitude=lg.amplitude,
    )
    k = 2.0 * np.pi / lg.wavelength * np.real(lg.medium_n)
    polar = np.linspace(0.0, np.pi, 301)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 161, endpoint=False)

    spectrum_lg = lg.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)
    spectrum_g = g.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    np.testing.assert_allclose(spectrum_lg.coeff_te, spectrum_g.coeff_te, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(spectrum_lg.coeff_tm, spectrum_g.coeff_tm, rtol=1e-12, atol=1e-12)


def test_laguerre_gaussian_oam_phase_winding_tracks_azimuthal_order():
    source = LaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=0,
        azimuthal_order_l=3,
        polarization="TE",
        polar_angle=0.0,
        azimuthal_angle=0.0,
        beam_width=1500.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
        azimuthal_phase=0.2,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 401)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 241, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    amp = np.sqrt(np.abs(spectrum.coeff_te) ** 2 + np.abs(spectrum.coeff_tm) ** 2)
    beta_activity = np.sum(amp, axis=0)
    j = int(np.argmax(beta_activity))
    # For normal incidence and TE basis, (te - i tm) removes polarization-driven +/-1 azimuth term.
    c = np.asarray(
        spectrum.coeff_te[:, j] - 1j * spectrum.coeff_tm[:, j],
        dtype=np.complex128,
    )
    demod = c * np.exp(1j * azimuthal)
    da = float(azimuthal[1] - azimuthal[0])
    expected = np.exp(1j * source.azimuthal_order_l * da)
    ratio = demod[1:] / demod[:-1]
    np.testing.assert_allclose(ratio, expected, rtol=5e-10, atol=5e-10)


def test_laguerre_gaussian_m0_is_cylindrically_symmetric_in_alpha():
    source = LaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=1,
        azimuthal_order_l=0,
        polarization=(1.0 + 0.0j, 0.5 - 0.2j),
        polar_angle=0.0,
        azimuthal_angle=0.0,
        beam_width=1400.0,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
    )
    k = 2.0 * np.pi / source.wavelength * np.real(source.medium_n)
    polar = np.linspace(0.0, np.pi, 321)
    azimuthal = np.linspace(0.0, 2.0 * np.pi, 181, endpoint=False)
    spectrum = source.angular_spectrum(k=k, polar_angles=polar, azimuthal_angles=azimuthal)

    amp = np.sqrt(np.abs(spectrum.coeff_te) ** 2 + np.abs(spectrum.coeff_tm) ** 2)
    profile = np.sum(amp, axis=1)
    assert float(np.std(profile)) <= 1e-10 * float(np.max(np.abs(profile)))


@pytest.mark.reference
def test_laguerre_gaussian_projection_matches_high_resolution_reference():
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [80.0, -20.0, 30.0],
            [-65.0, 45.0, 10.0],
        ],
        dtype=float,
    )
    source = LaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=1,
        azimuthal_order_l=2,
        polarization=(1.0 + 0.0j, -0.3 + 0.4j),
        polar_angle=0.25,
        azimuthal_angle=0.55,
        beam_width=1700.0,
        focal_point=(10.0, -5.0, 2.0),
        amplitude=1.1,
        azimuthal_phase=0.15,
    )
    lmax = 3
    # This forward beam is negligible outside the upper hemisphere.
    coarse_polar = np.linspace(0.0, np.pi / 2, 801)
    coarse_az = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    fine_polar = np.linspace(0.0, np.pi / 2, 1601)
    fine_az = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)

    got = project_source_to_svwf(
        positions,
        lmax,
        source,
        polar_angles=coarse_polar,
        azimuthal_angles=coarse_az,
    )
    ref = project_source_to_svwf(
        positions,
        lmax,
        source,
        polar_angles=fine_polar,
        azimuthal_angles=fine_az,
    )
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 2e-4


@pytest.mark.reference
def test_focused_laguerre_projection_matches_high_resolution_reference():
    positions = np.array([[0.0, 0.0, 0.0], [45.0, -30.0, 15.0]], dtype=float)
    source = FocusedLaguerreGaussianBeam(
        wavelength=550.0,
        medium_n=1.0 + 0j,
        radial_order_p=0,
        azimuthal_order_l=1,
        polarization=(1.0 + 0.0j, 0.2j),
        polar_angle=0.0,
        azimuthal_angle=0.0,
        beam_width=1200.0,
        focal_length=1000.0,
        numerical_aperture=0.25,
        focal_point=(0.0, 0.0, 0.0),
        amplitude=1.0,
        azimuthal_phase=0.0,
        sine_condition_apodization=True,
    )
    lmax = 3
    # Include the pupil edge exactly instead of discretizing an aperture step.
    pupil_angle = np.arcsin(source.numerical_aperture / source.medium_n.real)
    coarse_polar = np.linspace(0.0, pupil_angle, 257)
    coarse_az = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    fine_polar = np.linspace(0.0, pupil_angle, 513)
    fine_az = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)

    got = project_source_to_svwf(
        positions,
        lmax,
        source,
        polar_angles=coarse_polar,
        azimuthal_angles=coarse_az,
    )
    ref = project_source_to_svwf(
        positions,
        lmax,
        source,
        polar_angles=fine_polar,
        azimuthal_angles=fine_az,
    )
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 2e-5
