"""Finite-radius multipole contraction structure, precision and ownership."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyceles.core.indexing import n_modes
from pyceles.core.optical_mechanics import (
    prepare_load_contractions,
    prepare_surface_load_contractions,
    prepare_surface_load_plan,
)


def test_lossless_high_order_flux_survives_large_reactive_radials():
    # Unit high-degree outgoing modes have large near fields at small k*R,
    # while the lossless net load is radius independent. Building traction
    # and pressure independently would lose this cancellation at preparation.
    order = 9
    rng = np.random.default_rng(73)
    outgoing = rng.normal(size=n_modes(order)) + 1j * rng.normal(size=n_modes(order))
    exciting = rng.normal(size=n_modes(order + 1)) + 1j * rng.normal(size=n_modes(order + 1))
    expected = prepare_load_contractions(order).apply(exciting, outgoing, k=4, n_medium=1.33)
    for radius in (0.2, 0.7, 2.0):
        maps = prepare_surface_load_contractions(
            order,
            exciting_lmax=order + 1,
            radius=radius,
            wavelength=2 * np.pi * 1.33 / 4,
            n_medium=1.33,
        )
        actual = maps.apply(exciting, outgoing)
        assert_allclose(actual[0], expected[0], rtol=2e-12, atol=2e-12)
        assert_allclose(actual[1], expected[1], rtol=2e-12, atol=2e-12)
        for matrix in (*maps.momentum, *maps.angular_momentum):
            assert_allclose((matrix - matrix.conj().T).data, 0, atol=0)
            assert matrix.nnz < 20 * (n_modes(order) + n_modes(order + 1))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.gpu
def test_surface_maps_cupy_match_numpy_preserve_inputs_and_owned_outputs(cupy_runtime, dtype):
    cp, _ = cupy_runtime
    rng = np.random.default_rng(15)
    e = (rng.normal(size=(2, n_modes(3))) + 1j * rng.normal(size=(2, n_modes(3)))).astype(dtype)
    a = (rng.normal(size=(2, n_modes(2))) + 1j * rng.normal(size=(2, n_modes(2)))).astype(dtype)
    options = dict(
        exciting_lmax=3,
        radius=0.7,
        wavelength=2.1,
        n_medium=1.33 + 0.08j,
        accum_dtype=dtype,
    )
    expected = prepare_surface_load_contractions(2, **options).apply(e, a)
    maps = prepare_surface_load_contractions(2, **options, backend="cupy")
    device_e, device_a = cp.asarray(e), cp.asarray(a)
    actual = maps.apply(device_e, device_a)
    saved = tuple(cp.asnumpy(value).copy() for value in actual)
    tolerance = 3e-6 if dtype == np.complex64 else 2e-13
    for value, reference in zip(actual, expected, strict=True):
        assert value.dtype == np.empty((), dtype=dtype).real.dtype
        assert_allclose(cp.asnumpy(value), reference, rtol=tolerance, atol=tolerance * 1e-2)
    scaled = maps.apply(2j * device_e, 2j * device_a)
    for value, reference, original in zip(scaled, saved, actual, strict=True):
        assert_allclose(cp.asnumpy(value), 4 * reference, rtol=tolerance, atol=tolerance * 1e-2)
        assert_allclose(cp.asnumpy(original), reference, rtol=0, atol=0)
    assert_allclose(cp.asnumpy(device_e), e, rtol=0, atol=0)
    assert_allclose(cp.asnumpy(device_a), a, rtol=0, atol=0)


def test_surface_maps_reject_wrong_orders_and_unrepresentable_storage():
    maps = prepare_surface_load_contractions(
        1, exciting_lmax=2, radius=0.5, wavelength=1, n_medium=1.33 + 0.1j
    )
    with pytest.raises(ValueError, match="regular order"):
        maps.apply(np.zeros(n_modes(1)), np.zeros(n_modes(1)))
    with pytest.raises(ValueError, match="outgoing order"):
        maps.apply(np.zeros(n_modes(2)), np.zeros(n_modes(2)))
    with pytest.raises(ValueError, match="leading shapes"):
        maps.apply(np.zeros((2, n_modes(2))), np.zeros(n_modes(1)))
    with pytest.raises(FloatingPointError):
        prepare_surface_load_contractions(
            9,
            exciting_lmax=10,
            radius=0.001,
            wavelength=1,
            n_medium=1.33 + 0.1j,
            accum_dtype=np.complex64,
        )


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_variable_radii_share_angular_terms_and_keep_owned_results(backend, dtype, request):
    xp = np if backend == "numpy" else request.getfixturevalue("cupy_runtime")[0]
    rng = np.random.default_rng(19)
    e = (rng.normal(size=(3, n_modes(3))) + 1j * rng.normal(size=(3, n_modes(3)))).astype(dtype)
    a = (rng.normal(size=(3, n_modes(2))) + 1j * rng.normal(size=(3, n_modes(2)))).astype(dtype)
    radii = np.array([0.4, 0.7, 0.4])
    options = dict(
        exciting_lmax=3,
        wavelength=2.1,
        n_medium=1.33 + 0.08j,
        accum_dtype=dtype,
    )
    plan = prepare_surface_load_plan(2, backend=backend, **options)
    device_e, device_a = xp.asarray(e), xp.asarray(a)
    actual = plan.apply(device_e, device_a, radii=radii)
    expected = [
        prepare_surface_load_contractions(2, radius=r, **options).apply(e[i], a[i])
        for i, r in enumerate(radii)
    ]
    tolerance = 3e-6 if dtype == np.complex64 else 3e-13
    for component, values in enumerate(actual):
        host = np.asarray(values) if backend == "numpy" else xp.asnumpy(values)
        assert values.dtype == e.real.dtype
        reference = np.array([row[component] for row in expected])
        # The sparse matrix and term-wise reductions round in different orders.
        # Compare each vector on its own scale, including nearly canceled axes.
        scale = np.linalg.norm(reference, axis=-1)[:, None]
        assert_allclose(
            host / scale,
            reference / scale,
            rtol=0,
            atol=tolerance,
        )
    saved = tuple(value.copy() for value in actual)
    plan.apply(2j * device_e, 2j * device_a, radii=radii[::-1])
    for before, after in zip(saved, actual, strict=True):
        xp.testing.assert_array_equal(before, after)
    xp.testing.assert_array_equal(device_e, e)
    xp.testing.assert_array_equal(device_a, a)
    with pytest.raises(ValueError, match="one radius"):
        plan.apply(device_e, device_a, radii=radii[:1])
