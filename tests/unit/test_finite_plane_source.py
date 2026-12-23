import numpy as np
import pytest
from _source_contract_helper import assert_source_compliance

from pyceles.core.conversions import fourier_plane_to_svwf_regular, transformation_coefficients
from pyceles.core.fourier_plane import FourierPlaneSpectrum
from pyceles.core.indexing import iter_modes, n_modes
from pyceles.core.sources import FinitePlaneSource, FinitePlaneSpectrumSource
from pyceles.core.spherical import spherical_functions_trigon
from pyceles.core.svwf_rotation import svwf_rotation_matrix


def test_plane_source_owns_its_boundary():
    q, alpha = np.array([0, 0.01]), np.array([0, np.pi])
    te, tm = np.ones((2, 2), dtype=complex), np.zeros((2, 2), dtype=complex)
    source = FinitePlaneSource(600, q, alpha, te, tm, medium_n=1.33 + 0.5j)
    assert_source_compliance(
        source,
        expect_angular_spectrum=False,
        expect_finite_incident_power=True,
        expect_jones_polarization=False,
        expect_local_expansion=False,
    )
    assert isinstance(source, FinitePlaneSpectrumSource)
    expected = source.incident_coeffs(np.zeros((1, 3)), 2)
    q[:] = 0
    alpha[:] = 0
    te[:] = 0
    tm[:] = 1
    np.testing.assert_array_equal(source.incident_coeffs(np.zeros((1, 3)), 2), expected)
    for values in (
        source.transverse_wavenumbers,
        source.spectrum_azimuths,
        source.coeff_te,
        source.coeff_tm,
    ):
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.setflags(write=True)


@pytest.mark.parametrize(
    "alpha",
    [
        np.arange(8) * np.pi / 4,
        np.linspace(0, 2 * np.pi, 9),
        np.array([0.2, 0.6, 2.4, 4.1]),
        np.array([0.2, 0.6, 2.4, 0.2 + 2 * np.pi]),
    ],
)
def test_plane_measure_spans_full_period_on_open_closed_and_nonuniform_grids(alpha):
    q = np.array([0, 0.3, 0.8])
    spectrum = FourierPlaneSpectrum(
        alpha, q, 1.33 + 0.5j, np.ones((len(alpha), len(q))), np.ones((len(alpha), len(q)))
    )
    np.testing.assert_allclose(np.sum(spectrum.weights), np.pi * q[-1] ** 2, rtol=2e-16)
    # A constant only checks the total measure, not the distribution of
    # the closing interval between the first and last sample.
    density = 2 + np.cos(alpha) + 0.4 * np.sin(2 * alpha)
    integral = np.trapezoid(np.append(density, density[0]), np.append(alpha, alpha[0] + 2 * np.pi))
    np.testing.assert_allclose(
        np.sum(density[:, None] * spectrum.weights), integral * q[-1] ** 2 / 2, rtol=2e-15
    )
    vectors = spectrum.wavevectors()
    np.testing.assert_allclose(np.sum(vectors**2, axis=-1), spectrum.k**2, rtol=3e-16)
    np.testing.assert_allclose(
        np.sum(vectors * spectrum.electric_vectors(), axis=-1), 0, atol=3e-16
    )


def test_batched_plane_projection_with_evanescent_waves_and_rotation(monkeypatch):
    alpha = np.arange(6) * np.pi / 3
    q = np.array([0.0, 0.6, 1.2, 1.7])
    te = np.exp(1j * alpha[:, None] * q)
    te[1] = 0
    spectrum = FourierPlaneSpectrum(alpha, q, 1.0, te, 0.3j * te)
    positions = np.random.default_rng(42).normal(size=(7, 3))

    def project():
        return fourier_plane_to_svwf_regular(
            positions, 3, spectrum=spectrum, polar_angle=0.4, azimuthal_angle=0.3
        )

    # Direct quadrature over both spectral axes, with no row contraction,
    # active-node filtering or particle tiling. Use the analytic complex-angle
    # transform (not a conjugated outgoing transform) for evanescent modes.
    pi, tau = spherical_functions_trigon(spectrum.kz / spectrum.k, q / spectrum.k, 3, xp=np)
    phase = np.exp(1j * np.einsum("pc,abc->pab", positions, spectrum.wavevectors()))
    gtm = spectrum.coeff_tm * spectrum.k / spectrum.kz
    local = np.empty((len(positions), n_modes(3)), dtype=np.complex128)
    for mode, degree, order, idx in iter_modes(3):
        bte = transformation_coefficients(pi, tau, mode, degree, order, 1, dagger=True)
        btm = transformation_coefficients(pi, tau, mode, degree, order, 2, dagger=True)
        density = (spectrum.coeff_te * bte + gtm * btm) * spectrum.weights
        density *= np.exp(-1j * order * alpha[:, None])
        local[:, idx] = 4 * np.sum(phase * density, axis=(1, 2))
    expected = local @ svwf_rotation_matrix(3, 0.0, -0.4, -0.3)
    np.testing.assert_allclose(project(), expected, rtol=2e-13, atol=2e-13)
    monkeypatch.setattr("pyceles.core.conversions._PROJECTION_WORKSPACE_BYTES", 1200)
    np.testing.assert_allclose(project(), expected, rtol=2e-13, atol=2e-13)


def test_plane_boundary_rejects_underdetermined_grazing_mode():
    with pytest.raises(ValueError, match="grazing"):
        FinitePlaneSource(
            2 * np.pi, np.array([0, 1]), np.array([0, np.pi]), np.ones((2, 2)), np.ones((2, 2))
        )


@pytest.mark.parametrize(
    "q,alpha",
    [
        ([0, 0], [0, 1]),
        ([-1, 1], [0, 1]),
        ([0, np.inf], [0, 1]),
        ([0, 0.1], [0]),
        ([0, 0.1], [1, 0]),
        ([0, 0.1], [0, 7]),
        ([0, 0.1], [0, np.nan]),
    ],
)
def test_plane_boundary_rejects_invalid_sampling(q, alpha):
    with pytest.raises(ValueError):
        FourierPlaneSpectrum(np.array(alpha), np.array(q), 1.33, np.ones((2, 2)), np.ones((2, 2)))
