import numpy as np
import pytest
from scipy.special import spherical_jn, spherical_yn

from pyceles.core.indexing import index_vswf
from pyceles.core.particles import Sphere
from pyceles.core.spheroid_ebcm import (
    SpheroidShapeProfile,
    _parity_sectors,
    _solve_response_sector,
    _write_m_response,
    assemble_axisymmetric_block,
    axisymmetric_angular_functions,
    modified_bessel_products,
    spheroid_geometry_quadrature,
    spheroid_internal_block,
    spheroid_tmatrix_block,
)
from pyceles.core.tmatrix import particle_T_matrix_block, sphere_internal_ratios


def test_spheroid_geometry_quadrature_reduces_to_sphere():
    profile = SpheroidShapeProfile(equatorial_radius=120.0, polar_radius=120.0)
    geom = spheroid_geometry_quadrature(
        n_theta=8,
        equatorial_radius=120.0,
        polar_radius=120.0,
    )

    np.testing.assert_allclose(geom.radius, 120.0, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(geom.dr_dtheta, 0.0, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(geom.sin_theta**2 + geom.mu**2, 1.0, atol=1e-13)
    assert profile.aspect_ratio == 1.0


def test_spheroid_geometry_quadrature_half_space_weights_cover_full_polar_range():
    geom = spheroid_geometry_quadrature(
        n_theta=12,
        equatorial_radius=90.0,
        polar_radius=150.0,
    )

    assert np.all(geom.mu >= 0.0)
    assert np.all(geom.mu <= 1.0)
    assert np.all(geom.sin_theta > 0.0)
    np.testing.assert_allclose(np.sum(geom.weights), 2.0, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("size", [1e-8, 1e-10])
def test_small_spheroid_sphere_limit_matches_mie(dtype, size):
    sphere = Sphere(position=(0, 0, 0), radius=size, refractive_index=1.5 + 0.02j)
    actual = spheroid_tmatrix_block(3, 1, size, size, sphere.refractive_index, n_theta=48)
    expected = particle_T_matrix_block(3, 1, sphere)
    actual = actual.astype(dtype).astype(np.complex128)
    expected = expected.astype(dtype).astype(np.complex128)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6


@pytest.mark.parametrize("aspect", [0.5, 2.0])
def test_small_spheroid_has_finite_quasistatic_limit(aspect):
    def normalized(size):
        return spheroid_tmatrix_block(3, 1, size, size * aspect, 1.5 + 0.02j, n_theta=64) / size**3

    reference = normalized(1e-6)
    tiny = normalized(1e-10)
    np.testing.assert_allclose(tiny, reference, rtol=1e-9, atol=1e-12)

    # An independent quasistatic check: the electrostatic polarizability of
    # an ellipsoid is V*(s**2-1)/(1+L*(s**2-1)). With the CELES -a_l convention,
    # T_N = i*k**3*alpha/(6*pi). The factor below includes V/size**3.
    if aspect > 1:
        eccentricity = np.sqrt(1 - 1 / aspect**2)
        dep_z = (
            (1 - eccentricity**2)
            / (2 * eccentricity**3)
            * (np.log((1 + eccentricity) / (1 - eccentricity)) - 2 * eccentricity)
        )
    else:
        eccentricity = np.sqrt(1 / aspect**2 - 1)
        dep_z = (1 + eccentricity**2) / eccentricity**3 * (eccentricity - np.arctan(eccentricity))
    dep_xy = (1 - dep_z) / 2
    contrast = (1.5 + 0.02j) ** 2 - 1
    for m in (-1, 0, 1):
        dep = dep_z if m == 0 else dep_xy
        expected = 2j * aspect / 9 * contrast / (1 + dep * contrast)
        i = index_vswf(1, m, 2, 3)
        np.testing.assert_allclose(tiny[i, i], expected, rtol=1e-7, atol=0)


def test_radial_products_reject_exact_zero():
    with pytest.raises(ValueError, match="zero"):
        modified_bessel_products(3, 1.5, np.array([0.0]))


@pytest.mark.parametrize("a,c", [(90.0, 150.0), (150.0, 90.0)])
def test_spheroid_meridian_geometry_and_derivative(a, c):
    geom = spheroid_geometry_quadrature(12, a, c)
    # The radial surface must satisfy the ellipsoid equation.
    np.testing.assert_allclose(
        (geom.radius * geom.sin_theta / a) ** 2 + (geom.radius * geom.mu / c) ** 2,
        1.0,
        rtol=1e-13,
        atol=1e-13,
    )
    theta = np.arccos(geom.mu)

    def radius(angle):
        return 1 / np.sqrt((np.sin(angle) / a) ** 2 + (np.cos(angle) / c) ** 2)

    h = 1e-5
    derivative = (radius(theta + h) - radius(theta - h)) / (2 * h)
    np.testing.assert_allclose(geom.dr_dtheta, derivative, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("aspect", [0.5, 2.0])
@pytest.mark.parametrize("scale", [1e-100, 1e100])
def test_spheroid_geometry_and_response_are_length_unit_covariant(aspect, scale):
    # Moderate dimensionless size and aspect ratio, despite extreme length units.
    geom = spheroid_geometry_quadrature(32, 0.5, 0.5 * aspect)
    scaled = spheroid_geometry_quadrature(32, 0.5 * scale, 0.5 * aspect * scale)
    np.testing.assert_array_equal(scaled.mu, geom.mu)
    np.testing.assert_allclose(scaled.radius / scale, geom.radius, rtol=2e-15, atol=0)
    np.testing.assert_allclose(scaled.dr_dtheta / scale, geom.dr_dtheta, rtol=2e-15, atol=0)

    expected = spheroid_tmatrix_block(3, 1.0, 0.5, 0.5 * aspect, 1.5 + 0.02j, n_theta=48)
    actual = spheroid_tmatrix_block(
        3, 1.0 / scale, 0.5 * scale, 0.5 * aspect * scale, 1.5 + 0.02j, n_theta=48
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-13)


def _psi(n, z):
    return z * spherical_jn(n, z)


def _xi(n, z):
    return _psi(n, z) + 1j * z * spherical_yn(n, z)


def _dpsi(n, z):
    return spherical_jn(n, z) + z * spherical_jn(n, z, derivative=True)


def test_regular_riccati_preparation_shares_samples_and_omits_unused_derivatives(monkeypatch):
    import pyceles.core.spheroid_ebcm as ebcm

    calls = []

    def counted(n, z, *, derivative=False):
        calls.append((n, derivative))
        return spherical_jn(n, z, derivative=derivative)

    monkeypatch.setattr(ebcm, "spherical_jn", counted)
    x = np.array([1e-10, 0.8, 2.0 + 0.3j], dtype=np.complex128)
    nmax = 4
    psi, derivatives = ebcm._riccati_psi_and_derivatives(nmax, x)
    assert psi.shape == (x.size, nmax + 2)
    assert derivatives.shape == (x.size, nmax)
    assert sorted(calls) == sorted(
        [(n, False) for n in range(nmax + 2)] + [(n, True) for n in range(1, nmax + 1)]
    )
    for n in range(nmax + 2):
        np.testing.assert_array_equal(psi[:, n], _psi(n, x))
        if 1 <= n <= nmax:
            np.testing.assert_array_equal(derivatives[:, n - 1], _dpsi(n, x))


def test_modified_bessel_products_match_direct_products_on_even_parity():
    nmax = 4
    s = 1.37 + 0.12j
    x = np.array([0.8, 1.6], dtype=np.complex128)
    regular, outgoing = modified_bessel_products(nmax, s, x)
    assert outgoing is not None
    for n in range(nmax + 2):
        for k in range(nmax + 2):
            if (n + k) % 2:
                np.testing.assert_array_equal(regular.base[n, k], 0)
                np.testing.assert_array_equal(outgoing.base[n, k], 0)
            else:
                np.testing.assert_allclose(
                    regular.base[n, k], _psi(n, x) * _psi(k, s * x), rtol=1e-13, atol=1e-13
                )
                if n <= k + 2:
                    np.testing.assert_allclose(
                        outgoing.base[n, k], _xi(n, x) * _psi(k, s * x), rtol=1e-13, atol=1e-13
                    )


def test_modified_bessel_products_derivatives_and_diagonal_helpers():
    nmax = 4
    s = 1.21 + 0.05j
    x = np.array([1.1, 2.3], dtype=np.complex128)
    regular, outgoing = modified_bessel_products(nmax, s, x)
    assert outgoing is not None
    for n in range(1, nmax + 1):
        for k in range(1, nmax + 1):
            if (n + k) % 2:
                np.testing.assert_allclose(
                    regular.derivative_n[n, k], _dpsi(n, x) * _psi(k, s * x), rtol=1e-13, atol=1e-13
                )
                np.testing.assert_allclose(
                    regular.derivative_k[n, k], _psi(n, x) * _dpsi(k, s * x), rtol=1e-13, atol=1e-13
                )
                assert np.all(np.isfinite(outgoing.derivative_n[n, k]))
                assert np.all(np.isfinite(outgoing.derivative_k[n, k]))
            else:
                for degree, actual in ((n, regular.second_n), (k, regular.second_k)):
                    expected = _dpsi(n, x) * _dpsi(k, s * x) + degree * (degree + 1) * _psi(
                        n, x
                    ) * _psi(k, s * x) / (s * x * x)
                    np.testing.assert_allclose(actual[n, k], expected, rtol=1e-13, atol=1e-13)
        for radial, exterior in ((regular, _psi), (outgoing, _xi)):
            e, ep = exterior(n, x), exterior(n + 1, x)
            i, ip = _psi(n, s * x), _psi(n + 1, s * x)
            pref = ((s - 1) * (s + 1) / s) * (n + 1) / x
            np.testing.assert_allclose(
                radial.diagonal11[n - 1], s * e * ip - ep * i, rtol=1e-13, atol=1e-13
            )
            np.testing.assert_allclose(
                radial.diagonal22[n - 1], e * ip - s * ep * i + pref * e * i, rtol=1e-13, atol=1e-13
            )
            np.testing.assert_allclose(
                radial.diagonal22_coupling[n - 1], e * i / (s * x * x), rtol=1e-13, atol=1e-13
            )


def test_axisymmetric_angular_functions_for_m_zero_match_legendre_relations():
    geom = spheroid_geometry_quadrature(
        n_theta=6,
        equatorial_radius=90.0,
        polar_radius=140.0,
    )
    ang = axisymmetric_angular_functions(nmax=4, m=0, quadrature=geom)

    assert ang.m == 0
    np.testing.assert_array_equal(ang.n_values, np.array([1, 2, 3, 4]))
    assert ang.pi_nm.shape == (4, geom.mu.size)
    assert ang.tau_nm.shape == (4, geom.mu.size)
    assert ang.d_nm.shape == (4, geom.mu.size)
    np.testing.assert_allclose(ang.pi_nm, 0.0, rtol=0.0, atol=0.0)


def test_assemble_axisymmetric_block_returns_finite_square_m_block():
    geom = spheroid_geometry_quadrature(8, 100.0, 130.0)
    regular, outgoing = modified_bessel_products(4, 1.4, 0.013 * geom.radius)
    assert outgoing is not None
    angular = axisymmetric_angular_functions(4, 1, geom)
    np.testing.assert_array_equal(angular.n_values, [1, 2, 3, 4])
    for radial in (regular, outgoing):
        block = assemble_axisymmetric_block(1.4, geom, angular, radial, k_medium=0.013)
        assert block.shape == (8, 8)
        assert np.all(np.isfinite(block))


@pytest.mark.parametrize("m", [0, 1, 2, 4])
def test_parity_sectors_partition_fixed_m_modes(m):
    degrees = np.arange(max(m, 1), 5)
    sectors = _parity_sectors(degrees, m)
    np.testing.assert_array_equal(np.sort(np.concatenate(sectors)), np.arange(2 * degrees.size))
    reflection = np.concatenate((degrees % 2, 1 - degrees % 2))
    for sector in sectors:
        if sector.size:
            assert np.all(reflection[sector] == reflection[sector[0]])
            if m == 0:
                assert np.all(sector // degrees.size == sector[0] // degrees.size)


@pytest.mark.parametrize("m", [0, 1, 2, 4])
def test_direct_sector_embedding_satisfies_response_equations(m):
    lmax = 4
    geom = spheroid_geometry_quadrature(32, 100.0, 130.0)
    regular, outgoing = modified_bessel_products(lmax, 1.4 + 0.02j, 0.013 * geom.radius)
    assert outgoing is not None
    angular = axisymmetric_angular_functions(lmax, m, geom)
    P = assemble_axisymmetric_block(1.4 + 0.02j, geom, angular, regular, k_medium=0.013)
    Q = assemble_axisymmetric_block(1.4 + 0.02j, geom, angular, outgoing, k_medium=0.013)
    size = 2 * lmax * (lmax + 2)
    T = np.zeros((size, size), dtype=np.complex128)
    C = np.zeros_like(T)
    _write_m_response(T, lmax, m, angular.n_values, P, Q)
    _write_m_response(C, lmax, m, angular.n_values, P, None)
    # Independent parity masking of the raw integrals. Half-meridian
    # quadrature is only valid for reflection-compatible entries.
    n = angular.n_values
    count = n.size
    parity = np.concatenate((n % 2, 1 - n % 2))
    allowed = parity[:, None] == parity[None, :]
    if m == 0:
        pol = np.repeat((1, 2), count)
        allowed &= pol[:, None] == pol[None, :]
    P = np.where(allowed, P, 0)
    Q = np.where(allowed, Q, 0)
    idx = [index_vswf(int(l), m, tau, lmax) for tau in (1, 2) for l in n]
    tm = T[np.ix_(idx, idx)]
    cm = C[np.ix_(idx, idx)]
    np.testing.assert_allclose(tm @ Q, -P, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(cm @ P, -np.eye(2 * count), rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(tm[~allowed], 0)
    np.testing.assert_array_equal(cm[~allowed], 0)
    assert tm.dtype == cm.dtype == np.complex128
    if m:
        negative = [index_vswf(int(l), -m, tau, lmax) for tau in (1, 2) for l in n]
        signs = np.repeat((1, -1), count)
        for matrix, response in ((T, tm), (C, cm)):
            np.testing.assert_array_equal(
                matrix[np.ix_(negative, negative)], response * signs[:, None] * signs[None, :]
            )


def test_spheroid_ebcm_reference_kernels_keep_full_precision_dtypes():
    geom = spheroid_geometry_quadrature(6, 100.0, 135.0)
    regular, outgoing = modified_bessel_products(
        4, complex(np.complex64(1.4 + 0.1j)), np.asarray(0.02 * geom.radius, dtype=np.complex64)
    )
    angular = axisymmetric_angular_functions(4, 1, geom)
    assert outgoing is not None
    block = assemble_axisymmetric_block(1.4 + 0.1j, geom, angular, regular, k_medium=0.02)
    assert geom.mu.dtype == geom.radius.dtype == np.float64
    assert angular.pi_nm.dtype == angular.tau_nm.dtype == np.float64
    assert outgoing.base.dtype == outgoing.diagonal11.dtype == np.complex128
    assert block.dtype == np.complex128


def test_axisymmetric_tmatrix_block_reduces_to_sphere_diagonal_limit():
    lmax = 3
    radius = 100.0
    k_medium = 2.0 * np.pi / 550.0
    n_medium = 1.0 + 0j
    n_particle = 1.5 + 0.0j
    T_axis = spheroid_tmatrix_block(
        lmax, k_medium, radius, radius, n_particle, n_medium, n_theta=64
    )
    T_sphere = particle_T_matrix_block(
        lmax=lmax,
        k_medium=k_medium,
        particle=Sphere(position=(0.0, 0.0, 0.0), radius=radius, refractive_index=n_particle),
        n_medium=n_medium,
    )

    np.testing.assert_allclose(T_axis, T_sphere, rtol=5e-5, atol=5e-7)


def test_axisymmetric_internal_block_reduces_to_sphere_internal_ratios():
    lmax = 3
    radius = 100.0
    k_medium = 2.0 * np.pi / 550.0
    n_medium = 1.0 + 0j
    n_particle = 1.5 + 0.0j

    C_axis = spheroid_internal_block(
        lmax=lmax,
        k_medium=k_medium,
        equatorial_radius=radius,
        polar_radius=radius,
        n_particle=n_particle,
        n_medium=n_medium,
        n_theta=64,
    )
    ratios = sphere_internal_ratios(
        lmax=lmax,
        k_medium=k_medium,
        radius=radius,
        n_particle=n_particle,
        n_medium=n_medium,
    )
    repeats = 2 * np.arange(1, lmax + 1) + 1
    diag = np.concatenate([np.repeat(ratios[1][1:], repeats), np.repeat(ratios[2][1:], repeats)])

    np.testing.assert_allclose(np.diag(C_axis), diag, rtol=5e-5, atol=5e-7)
    np.testing.assert_allclose(C_axis, np.diag(diag), rtol=5e-5, atol=5e-7)


def test_axisymmetric_internal_block_applies_negative_m_cross_sign():
    lmax = 4
    k_medium = 2.0 * np.pi
    R = spheroid_internal_block(lmax, k_medium, 2.0, 8.0, 1.2, n_theta=96)
    best_12 = 0.0
    best_12_vals: tuple[complex, complex] | None = None
    best_21 = 0.0
    best_21_vals: tuple[complex, complex] | None = None
    for m in range(1, lmax + 1):
        for l1 in range(m, lmax + 1):
            for l2 in range(m, lmax + 1):
                idx_pos_12 = (index_vswf(l1, m, 1, lmax), index_vswf(l2, m, 2, lmax))
                idx_neg_12 = (index_vswf(l1, -m, 1, lmax), index_vswf(l2, -m, 2, lmax))
                pos_12 = R[idx_pos_12]
                if abs(pos_12) > best_12:
                    best_12 = abs(pos_12)
                    best_12_vals = (pos_12, R[idx_neg_12])

                idx_pos_21 = (index_vswf(l1, m, 2, lmax), index_vswf(l2, m, 1, lmax))
                idx_neg_21 = (index_vswf(l1, -m, 2, lmax), index_vswf(l2, -m, 1, lmax))
                pos_21 = R[idx_pos_21]
                if abs(pos_21) > best_21:
                    best_21 = abs(pos_21)
                    best_21_vals = (pos_21, R[idx_neg_21])

    assert best_12_vals is not None
    assert best_21_vals is not None
    assert best_12 > 1e-10
    assert best_21 > 1e-10
    np.testing.assert_allclose(best_12_vals[1], -best_12_vals[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(best_21_vals[1], -best_21_vals[0], rtol=1e-10, atol=1e-10)


def test_internal_from_scattered_composed_with_t_matches_incident_response():
    lmax = 4
    k_medium = 2.0 * np.pi
    n_medium = 1.0 + 0.0j
    n_particle = 1.2 + 0.0j
    equatorial_radius = 2.0
    polar_radius = 8.0
    n_theta = 96
    rel_index = n_particle / n_medium

    geom = spheroid_geometry_quadrature(
        n_theta=n_theta,
        equatorial_radius=equatorial_radius,
        polar_radius=polar_radius,
    )
    _, outgoing = modified_bessel_products(
        nmax=lmax,
        relative_refractive_index=rel_index,
        x=(k_medium * geom.radius).astype(np.complex128),
    )
    assert outgoing is not None
    args = (lmax, k_medium, equatorial_radius, polar_radius, n_particle, n_medium)
    T = spheroid_tmatrix_block(*args, n_theta=n_theta)
    C = spheroid_internal_block(*args, n_theta=n_theta)
    # C T = Q^-1. Test against the incident-to-internal map directly,
    # without forming an inverse of the assembled global T matrix.
    for m in range(lmax + 1):
        angular = axisymmetric_angular_functions(lmax, m, geom)
        Q = assemble_axisymmetric_block(rel_index, geom, angular, outgoing, k_medium=k_medium)
        idx = np.array(
            [index_vswf(int(l), m, tau, lmax) for tau in (1, 2) for l in angular.n_values]
        )
        for sector in _parity_sectors(angular.n_values, m):
            if not sector.size:
                continue
            modes = np.ix_(idx[sector], idx[sector])
            np.testing.assert_allclose(
                C[modes] @ T[modes] @ Q[np.ix_(sector, sector)],
                np.eye(sector.size),
                rtol=1e-8,
                atol=1e-8,
            )


def test_fplus_removes_the_singular_laurent_term_before_evaluation():
    # chi_4=-105/x^4-15/(2*x^2)+..., psi_0(s*x)=sin(s*x).
    # The constant coefficient of x*chi_4*psi_0 after projection is
    # (105/6)*s^3-(15/2)*s. The discarded -105*s/x^2 is enormous.
    s = 1.5 + 0.1j
    x = np.array([1e-5, 2e-5 + 1e-6j])
    regular, outgoing = modified_bessel_products(3, s, x)
    assert outgoing is not None
    actual = x * (outgoing.base[4, 0] - regular.base[4, 0]) / 1j
    expected = 17.5 * s**3 - 7.5 * s
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-10)


def test_spheroid_quadrature_requires_positive_order():
    with pytest.raises(ValueError, match="n_theta"):
        spheroid_geometry_quadrature(0, 0.5, 1.0)


def test_fplus_diagonal_recurrence_matches_independent_positive_series():
    from pyceles.core.spheroid_factors import _positive_series

    x = np.array([0.1, 3.0, 20.0 + 0.1j])
    for s in (1.5 + 0.02j, 0.8 + 0.01j, 1.0 + 1e-8j):
        regular, outgoing = modified_bessel_products(11, s, x)
        assert outgoing is not None
        for n, k in ((4, 0), (8, 2), (10, 4), (11, 3), (12, 0)):
            expected = _positive_series(n, k, s, x)
            actual = x * (outgoing.base[n, k] - regular.base[n, k]) / 1j
            np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-11)


def test_spheroid_scattering_does_not_require_invertible_p(monkeypatch):
    import pyceles.core.spheroid_ebcm as ebcm

    def forbidden(*args, **kwargs):
        raise AssertionError("matched medium should not prepare EBCM integrands")

    monkeypatch.setattr(ebcm, "modified_bessel_products", forbidden)
    T = spheroid_tmatrix_block(3, 1.0, 0.5, 1.0, 1.0, n_theta=48)
    np.testing.assert_array_equal(T, 0.0)
    with pytest.raises(np.linalg.LinAlgError, match="exact index matching"):
        spheroid_internal_block(3, 1.0, 0.5, 1.0, 1.0, n_theta=48)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, 0.0])
def test_invalid_spheroid_radius_rejected_even_for_matched_medium(axis, bad):
    radii = [0.5, 1.0]
    radii[axis] = bad
    with pytest.raises(ValueError, match="finite and positive"):
        spheroid_tmatrix_block(3, 1.0, radii[0], radii[1], 1.0, n_theta=8)


def test_parity_solve_pivots_across_polarizations():
    # One diagonal subblock is singular while the full sector is invertible.
    Q = np.array([[0, 1 + 2j], [3, 4j]], dtype=np.complex128)
    P = np.array([[2, 1j], [3j, 1]], dtype=np.complex128)
    T = _solve_response_sector(P, Q)
    C = _solve_response_sector(P, None)
    np.testing.assert_allclose(T @ Q, -P, atol=1e-14)
    np.testing.assert_allclose(C @ P, -np.eye(2), atol=1e-14)


def test_internal_only_never_prepares_outgoing_radial_factors(monkeypatch):
    import pyceles.core.spheroid_ebcm as ebcm

    def forbidden(*args, **kwargs):
        raise AssertionError("internal-only preparation requested outgoing waves")

    monkeypatch.setattr(ebcm, "regularized_irregular_products", forbidden)
    monkeypatch.setattr(ebcm, "_riccati_chi_table", forbidden)
    result = spheroid_internal_block(4, 1.0, 0.5, 1.0, 1.5, n_theta=48)
    assert np.all(np.isfinite(result))
