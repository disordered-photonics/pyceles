"""Radial-table precision, physical intervals and translation endpoints."""

import numpy as np
import pytest
from scipy.special import spherical_jn

from pyceles.core.radial import passive_wavenumber
from pyceles.core.translation import (
    RadialLUT,
    translation_ab5_table,
    translation_block,
    translation_block_rect,
)
from pyceles.postprocessing.nearfield import scattered
from pyceles.postprocessing.nearfield.scattered import NearFieldRadialLUT, compute_scattered_field


def test_passive_wavenumber_normalizes_signed_imaginary_zero():
    for imag in (0.0, -0.0):
        normalized = passive_wavenumber(complex(1.5, imag))
        assert normalized == 1.5 + 0j
        assert not np.signbit(normalized.imag)
    smallest_absorption = np.nextafter(0.0, 1.0)
    for imag in (0.2, smallest_absorption):
        absorbing = complex(1.5, imag)
        assert passive_wavenumber(absorbing) == absorbing
    with pytest.raises(ValueError, match="nonnegative"):
        passive_wavenumber(complex(1.5, -smallest_absorption))


@pytest.mark.parametrize(
    "factory, degree",
    [(RadialLUT, {"max_degree": 6}), (NearFieldRadialLUT, {"lmax": 3})],
)
def test_radial_storage_cast_follows_double_precision_sampling(factory, degree):
    options = dict(**degree, k=1.3 + 0.5j, r_max=2.0, dr=0.03)
    single = factory(**options, dtype=np.complex64)
    double = factory(**options, dtype=np.complex128)
    np.testing.assert_array_equal(np.asarray(single.h), np.asarray(double.h).astype(np.complex64))
    assert single.k == options["k"]
    single.validate_interval(0.1, 2.0)
    for bounds in ((0.0, 1.0), (0.1, 3.0), (np.nan, 1.0), (1.0, 0.5)):
        with pytest.raises(ValueError, match="interval"):
            single.validate_interval(*bounds)


def test_finite_singular_prefix_is_outside_physical_query_interval():
    lut = RadialLUT(10, 2 * np.pi * (1.33 + 0.5j), 0.1, 1 / 16384, dtype=np.complex64)
    assert np.isfinite(lut.h).all()
    assert lut.minimum_hankel_radius > lut.dr
    with pytest.raises(ValueError, match="padding"):
        lut.validate_interval(lut.dr, 0.1)
    lut.validate_interval(lut.minimum_hankel_radius, 0.1)
    np.testing.assert_array_equal(lut.bessel_j_all_p(0), [1] + [0] * 10)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_outgoing_radial_use_defers_regular_sampling_until_requested(monkeypatch, dtype):
    import pyceles.core.translation as translation

    calls: list[None] = []
    original = translation.spherical_bessel_j

    def sample_regular(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(translation, "spherical_bessel_j", sample_regular)
    lut = RadialLUT(4, 1.3 + 0.2j, 2.0, 0.125, dtype=dtype)
    outgoing = lut.h.copy()
    lut.validate_interval(0.25, 2.0)
    lut.hankel_all_p(0.7)
    assert not calls

    regular = lut.j
    expected = spherical_jn(np.arange(5)[:, None], lut.k * lut.r_grid[None, :]).astype(dtype)
    np.testing.assert_array_equal(regular, expected)
    np.testing.assert_array_equal(lut.bessel_j_all_p(0), [1, 0, 0, 0, 0])
    assert lut.j is regular
    assert len(calls) == 1
    np.testing.assert_array_equal(lut.h, outgoing)


def test_unrepresentable_regular_samples_do_not_reject_outgoing_only_table():
    # At the far end Im(k*r) > 100: regular j grows beyond complex64 storage,
    # while the outgoing Hankel family decays and remains finite.
    lut = RadialLUT(2, 1.3 + 4j, 30.0, 0.05, dtype=np.complex64)
    lut.validate_interval(0.1, 30.0)
    assert np.isfinite(lut.h).all()
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(FloatingPointError, match="Regular radial samples"),
    ):
        lut.bessel_j_all_p(30.0)


@pytest.mark.parametrize("k", [1.3, 1.3 + 0.5j])
def test_last_translation_sample_is_preserved_at_upper_endpoint(k):
    lut = RadialLUT(4, k, 2.0, 0.125)
    np.testing.assert_array_equal(lut.hankel_all_p(lut.r_grid[-1]), lut.h[:, -1])
    np.testing.assert_array_equal(lut.bessel_j_all_p(lut.r_grid[-1]), lut.j[:, -1])


@pytest.mark.parametrize(
    "factory, degree",
    [(RadialLUT, {"max_degree": 2}), (NearFieldRadialLUT, {"lmax": 1})],
)
@pytest.mark.parametrize("k", [0, -1, 1 - 0.1j, complex(1, np.nan), np.inf])
def test_radial_sampling_rejects_invalid_passive_wavenumber(factory, degree, k):
    with pytest.raises(ValueError, match="finite"):
        factory(**degree, k=k, r_max=1, dr=0.01)


def test_rectangular_translation_preserves_complex_k_when_expanding_table():
    k = 1.3 + 0.5j
    lut = RadialLUT(2, k, 2.0, 0.001)
    displacement = np.array([0.4, -0.3, 0.7])
    actual = translation_block_rect(
        2, 2, k, displacement, radial_lut=lut.with_storage(max_degree=4, dtype=lut.dtype)
    )
    expected = translation_block(2, k, displacement, ab5=translation_ab5_table(2))
    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=1e-10)


@pytest.mark.parametrize("family", ["outgoing_to_regular", "regular_to_regular"])
def test_rectangular_radial_extension_preserves_interpolation_and_grid(family):
    k = 1.3 + 0.2j
    displacement = np.array([1.1, 0.2, -0.4])
    references = {}
    # Prepare the extension explicitly; a per-pair operation must not create
    # another grid or silently add it to a process-global cache.
    for interpolation in ("nearest", "linear", "nearest"):
        small = RadialLUT(2, k, 3.0, 0.5, interpolation=interpolation)
        full = RadialLUT(6, k, 3.0, 0.5, interpolation=interpolation)
        with pytest.raises(ValueError, match="covering the sum of the orders"):
            translation_block_rect(3, 1, k, displacement, radial_lut=small, family=family)
        extended = small.with_storage(max_degree=4, dtype=small.dtype)
        np.testing.assert_array_equal(extended.r_grid, small.r_grid)
        actual = translation_block_rect(3, 1, k, displacement, radial_lut=extended, family=family)
        expected = translation_block_rect(3, 1, k, displacement, radial_lut=full, family=family)
        np.testing.assert_array_equal(actual, expected)
        references[interpolation] = expected
    assert not np.array_equal(references["nearest"], references["linear"])


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_rectangular_translation_preserves_explicit_coefficient_precision(dtype):
    actual = translation_block_rect(
        2,
        1,
        1.3 + 0.5j,
        np.array([0.4, -0.3, 0.7]),
        ab5=translation_ab5_table(2, dtype=dtype, lmax_in=1),
    )
    assert actual.dtype == dtype


@pytest.mark.parametrize("k", [1.3, 1.3 + 0.5j])
@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_scattered_field_uses_only_active_physical_lut_queries(k, backend, request):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    options = dict(k=k, lmax=1, backend=backend, show_progress=False, compute_dtype=np.complex64)
    positions = np.zeros((1, 3))
    coeffs = np.ones((1, 6), dtype=np.complex64)
    lut = NearFieldRadialLUT(lmax=1, k=k, r_max=2, dr=0.125)
    points = np.array([[0, 0, 0], [1, 0, 0]])
    for invalid_points in (points, np.array([[0.05, 0, 0]]), np.array([[3, 0, 0]])):
        with pytest.raises(ValueError, match="padding or exceeds"):
            compute_scattered_field(invalid_points, positions, coeffs, lut=lut, **options)
    e, h = compute_scattered_field(
        points, positions, coeffs, lut=lut, active_mask=np.array([False, True]), **options
    )
    assert np.isfinite(e).all() and np.isfinite(h).all()
    np.testing.assert_array_equal(e[0], 0)
    np.testing.assert_array_equal(h[0], 0)
    for wrong in (
        NearFieldRadialLUT(lmax=1, k=k * 2, r_max=2, dr=0.125),
        NearFieldRadialLUT(lmax=2, k=k, r_max=2, dr=0.125),
    ):
        with pytest.raises(ValueError, match="match k and lmax"):
            compute_scattered_field(points[1:], positions, coeffs, lut=wrong, **options)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_scattered_fields_use_the_guard_in_requested_compute_precision(backend):
    k, order, radius = 1.3, 10, 0.001
    wide = NearFieldRadialLUT(lmax=order, k=k, r_max=1, dr=radius)
    native = NearFieldRadialLUT(lmax=order, k=k, r_max=1, dr=radius, dtype=np.complex64)
    assert wide.minimum_hankel_radius <= radius < native.minimum_hankel_radius
    options = dict(
        k=k, lmax=order, backend=backend, compute_dtype=np.complex64, show_progress=False
    )
    points = np.array([[radius, 0, 0], [0.2, 0, 0]])
    positions = np.zeros((1, 3))
    coefficients = np.ones((1, 2 * order * (order + 2)), dtype=np.complex64)
    with pytest.raises(ValueError, match="padding"):
        compute_scattered_field(points, positions, coefficients, lut=wide, **options)
    options["active_mask"] = np.array([False, True])
    expected = compute_scattered_field(points, positions, coefficients, lut=native, **options)
    actual = compute_scattered_field(points, positions, coefficients, lut=wide, **options)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu
def test_scattered_field_rejects_native_radius_overflow_within_the_host_grid():
    points = np.array([[1e20, 0, 0]])
    positions = np.zeros((1, 3))
    coefficients = np.ones((1, 6), dtype=np.complex64)
    table = NearFieldRadialLUT(lmax=1, k=1e-20, r_max=1e20, dr=1e19, dtype=np.complex64)
    table.validate_interval(1e20, 1e20)
    with pytest.raises(ValueError, match="Scattered field radial query interval"):
        compute_scattered_field(
            points,
            positions,
            coefficients,
            lut=table,
            k=table.k,
            lmax=1,
            backend="cupy",
            compute_dtype=np.complex64,
            show_progress=False,
        )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_zero_expansions_do_not_size_tables_or_create_singularities(
    dtype, backend, request, monkeypatch
):
    if backend == "cupy":
        request.getfixturevalue("cupy_runtime")
    positions = np.array([[0, 0, 0], [-1, 0, 0], [1000, 1000, 1000]])
    coeffs = np.zeros((3, 6), dtype=dtype)
    coeffs[1] = 1
    points = np.array([[0, 0, 0], [1.2, 0.4, 0]])
    options = dict(
        k=1.3 + 0.5j,
        lmax=1,
        backend=backend,
        show_progress=False,
        compute_dtype=dtype,
        particle_distance_resolution=0.125,
    )
    expected = compute_scattered_field(points, positions[1:2], coeffs[1:2], **options)
    table_factory = scattered.NearFieldRadialLUT
    table_sizes = []

    def make_table(**kwargs):
        assert kwargs["r_max"] < 3
        table_sizes.append(kwargs["r_max"])
        return table_factory(**kwargs)

    monkeypatch.setattr(scattered, "NearFieldRadialLUT", make_table)
    for got, ref in zip(
        compute_scattered_field(points, positions, coeffs, **options), expected, strict=True
    ):
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(got, ref)
    assert len(table_sizes) == 1
    e, h = compute_scattered_field(points, positions, np.zeros_like(coeffs), **options)
    np.testing.assert_array_equal(e, 0)
    np.testing.assert_array_equal(h, 0)
    assert not np.shares_memory(e, h)
    assert len(table_sizes) == 1


def test_supplied_field_table_can_cover_actual_distances_below_the_aabb_bound():
    positions = np.array([[0, 0, 0], [1, 1, 0]])
    points = np.array([[0, 1, 0], [1, 0, 0]])
    coeffs = np.ones((2, 6))
    lut = NearFieldRadialLUT(lmax=1, k=1.3, r_max=1, dr=0.125)
    e, h = compute_scattered_field(
        points, positions, coeffs, k=1.3, lmax=1, lut=lut, show_progress=False
    )
    assert np.isfinite(e).all() and np.isfinite(h).all()


def test_guarded_storage_reuses_wide_samples_and_preserves_degree_guards(monkeypatch):
    import pyceles.core.translation as translation

    wide = RadialLUT(12, 1.3, 0.1, 0.001)
    expected = RadialLUT(12, 1.3, 0.1, 0.001, dtype=np.complex64)
    lower_order = RadialLUT(4, 1.3, 0.1, 0.001, dtype=np.complex64)
    before = wide.h.copy()
    regular = wide.j

    def no_resampling(*args, **kwargs):
        raise AssertionError("Narrowing must reuse the prepared outgoing samples.")

    monkeypatch.setattr(translation, "sph_hankel1", no_resampling)
    narrow = wide.with_storage(max_degree=12, dtype=np.complex64)
    smaller = narrow.with_storage(max_degree=4, dtype=np.complex64)
    assert narrow.r_grid is wide.r_grid
    assert narrow.minimum_hankel_radius == expected.minimum_hankel_radius
    assert narrow.minimum_hankel_radius > wide.minimum_hankel_radius
    assert smaller.minimum_hankel_radius == lower_order.minimum_hankel_radius
    np.testing.assert_array_equal(narrow.h, expected.h)
    np.testing.assert_array_equal(smaller.h, lower_order.h)
    np.testing.assert_array_equal(wide.h, before)
    assert wide.j is regular
    assert "j" not in narrow.__dict__
    assert narrow.j.dtype == np.dtype(np.complex64)


def test_widening_radial_storage_recovers_samples_on_same_grid():
    narrow = RadialLUT(12, 1.3, 0.1, 0.001, dtype=np.complex64)
    wide = narrow.with_storage(max_degree=12, dtype=np.complex128)
    expected = RadialLUT(12, 1.3, 0.1, 0.001)
    assert wide.r_grid is narrow.r_grid
    assert wide.minimum_hankel_radius < narrow.minimum_hankel_radius
    np.testing.assert_array_equal(wide.h, expected.h)


@pytest.mark.parametrize("family", ["hankel_all_p", "bessel_j_all_p"])
def test_radial_lookup_rejects_unprepared_degrees(family):
    lut = RadialLUT(0, 1.3, 2.0, 0.1)
    lookup = getattr(lut, family)
    assert lookup(0.7, max_degree=0).shape == (1,)
    for degree in (-1, 1):
        with pytest.raises(ValueError, match="prepared degree range"):
            lookup(0.7, max_degree=degree)


def test_translation_rejects_degree_zero_broadcast_and_mismatched_tables():
    delta = np.array([0.3, 0.4, 0.5])
    with pytest.raises(ValueError, match="covering the sum of the orders"):
        translation_block(
            1,
            1.3,
            delta,
            ab5=translation_ab5_table(1),
            radial_lut=RadialLUT(0, 1.3, 2.0, 0.1),
        )
    with pytest.raises(ValueError, match="wavenumber must match"):
        translation_block_rect(2, 1, 1.3, delta, radial_lut=RadialLUT(3, 1.4, 2.0, 0.1))
    with pytest.raises(ValueError, match="angular table must have shape"):
        translation_block_rect(2, 1, 1.3, delta, ab5=translation_ab5_table(2))
