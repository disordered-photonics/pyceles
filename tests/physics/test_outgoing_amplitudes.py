"""Outgoing angular amplitudes and their finite reference origin."""

import numpy as np
import pytest

from pyceles.core.indexing import n_modes
from pyceles.core.sources import DipoleCollection, PlaneWave
from pyceles.postprocessing.farfield import (
    compute_far_field_patterns,
    pwp_power_flux,
    scattered_field_plane_wave_pattern,
)


@pytest.mark.parametrize("host", [1.33, 1.33 + 0.01j, 1.33 + 0.5j])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_outgoing_amplitudes_match_transverse_green_tensor_and_origin_shift(host, dtype, backend):
    source = DipoleCollection(
        600,
        medium_n=host,
        positions=np.array([[20, -30, 10], [-40, 20, 60]]),
        dipole_moments=np.array([[1, 0.3j, -0.2], [-0.1j, 0.5, 0.2j]]),
        amplitude=0.7 - 0.2j,
    )
    k0 = 2 * np.pi / source.wavelength
    k = k0 * host
    alpha = np.array([0.1, 0.7, 3.1, 5.2])
    beta = np.array([0, 0.4, 1.2, 2.9, np.pi])
    aa, bb = np.meshgrid(alpha, beta, indexing="ij")
    directions = np.stack((np.sin(bb) * np.cos(aa), np.sin(bb) * np.sin(aa), np.cos(bb)), axis=-1)
    e_phi = np.stack((-np.sin(aa), np.cos(aa), np.zeros_like(aa)), axis=-1)
    e_theta = np.stack((np.cos(bb) * np.cos(aa), np.cos(bb) * np.sin(aa), -np.sin(bb)), axis=-1)
    expected = np.zeros_like(directions, dtype=complex)
    for position, moment in zip(source.positions, source.dipole_moments_array(), strict=True):
        transverse = moment - directions * (directions @ moment)[..., None]
        expected += (
            k
            * k0**2
            / (4 * np.pi)
            * transverse
            * np.exp(-1j * k * (directions @ position))[..., None]
        )

    patterns = compute_far_field_patterns(
        np.zeros((1, 3)),
        np.zeros((1, 6)),
        k=k,
        lmax=1,
        polar_angles=beta,
        azimuthal_angles=alpha,
        source=source,
        backend=backend,
        dtype=dtype,
        show_progress=False,
    )
    initial = patterns.initial
    assert initial is not None and patterns.total is not None
    initial.require_homogeneous_wavevectors(k)
    np.testing.assert_array_equal(initial.coeff_te, patterns.total.coeff_te)
    np.testing.assert_array_equal(initial.coeff_tm, patterns.total.coeff_tm)
    actual = (
        -2
        * np.pi
        * 1j
        * (initial.coeff_te[..., None] * e_phi + initial.coeff_tm[..., None] * e_theta)
    )
    tolerance = 2e-6 if dtype == np.complex64 else 3e-14
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < tolerance

    shift = np.array([45, -20, 30])
    shifted = scattered_field_plane_wave_pattern(
        source.positions - shift,
        source.outgoing_coeffs(),
        k,
        source.outgoing_lmax,
        beta,
        alpha,
        backend=backend,
        dtype=dtype,
    )
    factor = np.exp(1j * k * (directions @ shift))
    for value, reference in (
        (shifted.coeff_te, initial.coeff_te),
        (shifted.coeff_tm, initial.coeff_tm),
    ):
        assert (
            np.linalg.norm(value - reference * factor) / np.linalg.norm(reference * factor)
            < tolerance
        )
    if complex(host).imag:
        # Neither an absorbing spectrum nor a complex normalization wavenumber
        # can be used in the lossless hemispheric power formula.
        for normalization in (k.real, k):
            with pytest.raises(ValueError, match="nonabsorbing host"):
                pwp_power_flux(initial, k0=k0, k_medium=normalization, direction="forward")


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("active", [1, 7])
@pytest.mark.parametrize("absorbing", [False, True])
def test_outgoing_direction_tiles_cross_polar_rows(monkeypatch, dtype, active, absorbing):
    from pyceles.postprocessing.farfield import patterns

    rng = np.random.default_rng(42)
    lmax = 3
    nm = n_modes(lmax)
    # Six directions per tile, five polar samples per row, one final direction.
    rows = active if active == 1 else active + nm
    monkeypatch.setattr(patterns, "_OUTGOING_TILE_BYTES", 6 * rows * np.dtype(dtype).itemsize)
    positions = rng.normal(size=(active + 1, 3)) * 100
    coeffs = (rng.normal(size=(active + 1, nm)) + 1j * rng.normal(size=(active + 1, nm))).astype(
        dtype
    )
    coeffs[1] = 0
    if dtype == np.complex64 and not absorbing:
        # Rounding positions before evaluating the phase loses oscillations.
        positions += 1e9
    k = 0.02 + 0.001j if absorbing else 0.02
    args = (positions, coeffs, k, lmax, np.linspace(0, np.pi, 5), np.arange(5) * 1.1)
    expected = scattered_field_plane_wave_pattern(*args)
    actual = scattered_field_plane_wave_pattern(*args, backend="cupy", dtype=dtype)
    tolerance = 2e-6 if dtype == np.complex64 else 2e-13
    actual.require_same_grid(expected)
    for field in ("coeff_te", "coeff_tm"):
        observed, reference = getattr(actual, field), getattr(expected, field)
        assert observed.dtype == dtype
        np.testing.assert_allclose(observed, reference, rtol=tolerance, atol=tolerance)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_outgoing_coherent_cancellation_with_one_direction_tiles(monkeypatch, dtype):
    from pyceles.postprocessing.farfield import patterns

    rng = np.random.default_rng(103)
    lmax, count = 3, 257
    nm = n_modes(lmax)
    half = (rng.normal(size=(count, nm)) + 1j * rng.normal(size=(count, nm))).astype(dtype)
    coeffs = np.concatenate((half, -half, half[:1] * 2.0**-10))
    # All sources have identical phase at the north pole despite their distinct
    # lateral locations. The exact combined outgoing vector is known without
    # repeating the candidate's source summation or its angular contraction.
    positions = np.column_stack((np.arange(len(coeffs)), np.zeros((len(coeffs), 2))))
    beta, alpha = np.array([0.0]), np.array([0.17, 1.2, 4.9])
    monkeypatch.setattr(
        patterns, "_OUTGOING_TILE_BYTES", (len(coeffs) + nm) * np.dtype(dtype).itemsize
    )
    expected = scattered_field_plane_wave_pattern(
        np.zeros((1, 3)), coeffs[-1:].astype(np.complex128), 1.33, lmax, beta, alpha
    )
    uncancelled = scattered_field_plane_wave_pattern(
        np.zeros((1, 3)),
        half.astype(np.complex128).sum(axis=0, keepdims=True),
        1.33,
        lmax,
        beta,
        alpha,
    )
    actual = scattered_field_plane_wave_pattern(
        positions, coeffs, 1.33, lmax, beta, alpha, backend="cupy", dtype=dtype
    )
    # Near a physical null, use the amplitude before cancellation as the error
    # scale rather than imposing a relative error against a vanishing field.
    tolerance = 3e-6 if dtype == np.complex64 else 2e-13
    for field in ("coeff_te", "coeff_tm"):
        scale = np.linalg.norm(getattr(uncancelled, field))
        reference = getattr(expected, field)
        assert 0 < np.linalg.norm(reference) < 1e-3 * scale
        assert np.linalg.norm(getattr(actual, field) - reference) < tolerance * scale


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_zero_outgoing_rows_do_not_overflow_the_angular_phase(backend):
    spectrum = scattered_field_plane_wave_pattern(
        np.array([[1e9, 1e9, 1e9]]),
        np.zeros((1, 6)),
        1.33 + 0.5j,
        1,
        np.array([0, np.pi / 2, np.pi]),
        np.array([0, np.pi]),
        backend=backend,
    )
    np.testing.assert_array_equal(spectrum.coeff_te, 0)
    np.testing.assert_array_equal(spectrum.coeff_tm, 0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize(
    ("theta", "polarization"),
    [(0.0, "TE"), (0.71, "TM"), (2.43, (0.6, 0.8j)), (np.pi, (0.6, 0.8j))],
    ids=["north-te", "oblique-tm", "backward-jones", "south-jones"],
)
def test_plane_wave_coefficient_and_forward_spectrum_projections_are_dual(
    backend, dtype, theta, polarization
):
    """Check basis normalization and phase for arbitrary outgoing coefficients.

    This is a transform-duality check, not a physical scattering or solver test.
    """
    source = PlaneWave(
        wavelength=2 * np.pi,
        medium_n=1.33,
        polarization=polarization,
        polar_angle=theta,
        azimuthal_angle=0.37,
        focal_point=(0.8, -0.5, 0.3),
        amplitude=1.3 - 0.4j,
    )
    k = 1.33
    lmax = 4
    positions = np.array([[-2.1, 0.3, -0.8], [1.4, -0.7, 0.5], [0.2, 1.7, 2.3]])
    rng = np.random.default_rng(31241)
    shape = (len(positions), n_modes(lmax))
    coeffs = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    incident_coeffs = source.incident_coeffs(positions, lmax, dtype=dtype)
    spectrum = scattered_field_plane_wave_pattern(
        positions,
        coeffs,
        k,
        lmax,
        np.array([source.polar_angle]),
        np.array([source.azimuthal_angle]),
        backend=backend,
        dtype=dtype,
    )
    # The outgoing spectrum is referred to the origin, not the source focus.
    phi = source.azimuthal_angle
    direction = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    origin_jones = (
        source.amplitude
        * np.exp(-1j * k * np.dot(direction, source.focal_point))
        * np.asarray(source.jones_coefficients())
    )
    outgoing = np.array([spectrum.coeff_te[0, 0], spectrum.coeff_tm[0, 0]])
    overlap = np.vdot(origin_jones, outgoing)
    expected = np.vdot(incident_coeffs.astype(np.complex128), coeffs.astype(np.complex128))
    scale = np.linalg.norm(incident_coeffs) * np.linalg.norm(coeffs)
    tolerance = 2e-7 if dtype == "complex64" else 2e-13
    assert abs(expected) > 1e-3 * scale
    np.testing.assert_allclose(
        8 * np.pi * overlap,
        expected,
        rtol=tolerance,
        atol=tolerance * scale,
    )
