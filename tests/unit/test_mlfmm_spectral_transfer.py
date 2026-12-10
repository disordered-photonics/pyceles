"""Physical angular modes and algebraic contracts of spectral transport."""

import numpy as np
import pytest

from pyceles.core.operators.mlfmm_directional import (
    directional_grid,
    directional_transforms,
)
from pyceles.core.operators.mlfmm_transfer import (
    apply_directional_transfer,
    build_directional_transfer,
)

pytestmark = pytest.mark.unit


def _transfer(source, target, *, alpha_factor=1.0, beta_factor=1.0):
    return build_directional_transfer(
        directional_grid(source, alpha_factor=alpha_factor, beta_factor=beta_factor),
        directional_grid(target, alpha_factor=alpha_factor, beta_factor=beta_factor),
    )


def _expanded_reference(source, target):
    """Independent polynomial/Fourier construction without parity packing."""
    count = len(source.beta)
    vandermonde = np.polynomial.legendre.legvander(np.cos(source.beta), count - 1)
    target_values = np.polynomial.legendre.legvander(np.cos(target.beta), count - 1)
    even = np.linalg.solve(vandermonde.T, target_values.T).T
    odd = np.sin(target.beta)[:, None] * even / np.sin(source.beta)[None, :]
    n_phi = len(source.alpha)
    half_turn = np.eye(n_phi)[(np.arange(n_phi) + n_phi // 2) % n_phi]
    polar = np.kron(np.eye(n_phi), 0.5 * (even + odd)) + np.kron(half_turn, 0.5 * (odd - even))
    delta = target.alpha[:, None] - source.alpha[None, :]
    azimuth = np.ones_like(delta)
    for mode in range(1, n_phi // 2):
        azimuth += 2 * np.cos(mode * delta)
    azimuth += np.cos((n_phi // 2) * delta)
    azimuth /= n_phi
    matrix = np.kron(azimuth, np.eye(len(target.beta))) @ polar
    return matrix[np.ix_(target.reflection_permutation, np.argsort(source.reflection_permutation))]


@pytest.mark.parametrize("m", [2, 3, -8, 8, -9, 9])
def test_transfer_resolves_polar_parity_at_source_band_edge(m):
    child, parent = 9, 17

    def field(grid):
        polar = np.sin if m % 2 == 0 else np.cos
        values = (np.exp(1j * m * grid.alpha[:, None]) * polar(child * grid.beta)).ravel()
        return values[grid.reflection_permutation, None]

    source, target = directional_grid(child), directional_grid(parent)
    actual = apply_directional_transfer(field(source), _transfer(child, parent))
    np.testing.assert_allclose(actual, field(target), atol=1e-13, rtol=0)


@pytest.mark.parametrize("orders", [(3, 7), (7, 3), (5, 5), (9, 17)])
@pytest.mark.parametrize("sampling", [(1.0, 1.0), (1.5, 1.25)])
def test_transfer_resolves_all_supported_svwf_modes(orders, sampling):
    source_order, target_order = orders
    degree = min(orders)

    def samples(grid_order):
        transforms = directional_transforms(
            degree, grid_order=grid_order, alpha_factor=sampling[0], beta_factor=sampling[1]
        )
        permutation = transforms.grid.reflection_permutation
        return np.stack((transforms.Fth[permutation], transforms.Fph[permutation]))

    mapping = _transfer(
        source_order, target_order, alpha_factor=sampling[0], beta_factor=sampling[1]
    )
    actual = apply_directional_transfer(samples(source_order), mapping)
    # Reversed sizes resample a shared representable band. Downward physical
    # transport is instead the transpose checked with arbitrary samples below.
    tolerance = 512 * degree * np.finfo(float).eps
    np.testing.assert_allclose(actual, samples(target_order), atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("orders", [(3, 7), (7, 3), (5, 5), (5, 9)])
@pytest.mark.parametrize("nrhs", [1, 3])
def test_transfer_matches_independent_matrix_and_strided_adjoint(orders, nrhs):
    child, parent = orders
    source_grid, target_grid = directional_grid(child), directional_grid(parent)
    up = _transfer(child, parent)
    down = up.transpose()
    reference = _expanded_reference(source_grid, target_grid)
    rng = np.random.default_rng(2026)
    shape_in = (2, 2, len(source_grid.directions), 2 * nrhs)
    shape_out = (2, 2, len(target_grid.directions), 2 * nrhs)
    source_storage = rng.normal(size=shape_in) + 1j * rng.normal(size=shape_in)
    target_storage = rng.normal(size=shape_out) + 1j * rng.normal(size=shape_out)
    source_before, target_before = source_storage.copy(), target_storage.copy()
    source, target = source_storage[..., ::2], target_storage[..., ::2]
    forward = apply_directional_transfer(source, up)
    reverse = apply_directional_transfer(target, down)
    np.testing.assert_allclose(
        forward, np.einsum("ts,bcsr->bctr", reference, source), atol=2e-12, rtol=2e-12
    )
    np.testing.assert_allclose(
        reverse, np.einsum("st,bctr->bcsr", reference.T, target), atol=2e-12, rtol=2e-12
    )
    np.testing.assert_allclose(
        np.vdot(forward, target), np.vdot(source, reverse), atol=2e-12, rtol=2e-13
    )
    np.testing.assert_array_equal(source_storage, source_before)
    np.testing.assert_array_equal(target_storage, target_before)
    assert not np.shares_memory(forward, source_storage)
    assert not np.shares_memory(reverse, target_storage)


def test_equal_grid_transfer_preserves_arbitrary_samples_and_owned_output():
    mapping = _transfer(5, 5)
    values = np.random.default_rng(17).normal(size=(2, len(directional_grid(5).directions), 3))
    result = apply_directional_transfer(values, mapping)
    np.testing.assert_allclose(result, values, atol=8 * np.finfo(float).eps, rtol=0)
    assert not np.shares_memory(result, values)


@pytest.mark.parametrize("shape", [(), (5,), (3, 2)])
def test_transfer_rejects_missing_or_incorrect_direction_axis(shape):
    with pytest.raises(ValueError, match="source angular grid"):
        apply_directional_transfer(np.zeros(shape), _transfer(3, 7))


@pytest.mark.gpu
@pytest.mark.parametrize("orders", [(3, 7), (7, 3), (5, 5)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cupy_transfer_matches_numpy_and_shares_transpose_factors(cupy_runtime, orders, dtype):
    from pyceles.core.operators.mlfmm_transfer_cupy import (
        apply_directional_transfer as apply_cupy,
    )
    from pyceles.core.operators.mlfmm_transfer_cupy import upload_directional_transfer

    cupy, _ = cupy_runtime
    source, target = orders
    host = _transfer(source, target)
    device = upload_directional_transfer(host, cupy=cupy)
    reverse = device.transpose()
    assert cupy.shares_memory(device.polar_cosine, reverse.polar_cosine)
    rng = np.random.default_rng(42)
    storage = cupy.asarray(
        (
            rng.normal(size=(2, len(directional_grid(source).directions), 6))
            + 1j * rng.normal(size=(2, len(directional_grid(source).directions), 6))
        ).astype(dtype)
    )
    saved = storage.copy()
    values = storage[..., ::2]
    actual = apply_cupy(values, device, cupy=cupy)
    expected = apply_directional_transfer(cupy.asnumpy(values).astype(np.complex128), host)
    assert actual.dtype == cupy.complex128
    np.testing.assert_allclose(cupy.asnumpy(actual), expected, atol=2e-12, rtol=2e-12)
    reverse_actual = apply_cupy(actual, reverse, cupy=cupy)
    reverse_expected = apply_directional_transfer(expected, host.transpose())
    np.testing.assert_allclose(
        cupy.asnumpy(reverse_actual), reverse_expected, atol=2e-12, rtol=2e-12
    )
    cupy.testing.assert_array_equal(storage, saved)


@pytest.mark.parametrize("transpose", [False, True])
def test_numpy_transfer_widens_before_parity_arithmetic(transpose):
    mapping = _transfer(3, 7)
    if transpose:
        mapping = mapping.transpose()
    ndir = 2 * mapping.azimuth_symmetric.shape[1] * mapping.polar_cosine.shape[1]
    scale = np.float32(0.75 * np.finfo(np.float32).max)
    storage = np.full((2, ndir, 6), complex(scale, scale), dtype=np.complex64)
    storage[1, ndir // 2 :] *= -1
    saved = storage.copy()
    with np.errstate(over="raise", invalid="raise"):
        actual = apply_directional_transfer(storage[..., ::2], mapping)
    expected = apply_directional_transfer(saved[..., ::2].astype(np.complex128), mapping)
    assert actual.dtype == np.complex128
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(
        actual / float(scale), expected / float(scale), rtol=2e-12, atol=2e-12
    )
    np.testing.assert_array_equal(storage, saved)
