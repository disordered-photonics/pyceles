"""Selected and separate-point regular reception, independent of observables."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyceles._optional import asnumpy
from pyceles.core.indexing import n_modes
from pyceles.core.operators import reception as reception_module
from pyceles.core.operators.coupling_pairwise_cupy import CuPyPairwiseCouplingOperator
from pyceles.core.operators.reception import PairwiseRegularReception
from pyceles.core.translation import RadialLUT, translation_block_rect


def test_rectangular_selected_reception_preserves_source_order_and_chunk_ownership():
    positions = np.array([[0, 0, 0], [0.5, 0.1, 0.2], [-0.3, 0.5, -0.1]])
    rng = np.random.default_rng(18)
    outgoing = rng.normal(size=(3, n_modes(1))) + 1j * rng.normal(size=(3, n_modes(1)))
    original = outgoing.copy()
    reception = PairwiseRegularReception(
        positions,
        lmax_out=2,
        lmax_in=1,
        k=2 * np.pi * 1.33,
        lut_dr=1 / 16384,
        compute_dtype=np.complex128,
        accum_dtype=np.complex128,
    )
    targets = np.array([2, 0, 2])
    chunks = list(reception.iter_apply(outgoing, targets, batch_size=1))
    actual = np.concatenate([values for _, values in chunks])
    expected = np.zeros_like(actual)
    for row, owner in enumerate(targets):
        for source in range(3):
            if source != owner:
                expected[row] += (
                    translation_block_rect(
                        2, 1, 2 * np.pi * 1.33, positions[owner] - positions[source]
                    )
                    @ outgoing[source]
                )
    assert_allclose(actual, expected, rtol=2e-6, atol=2e-8)
    chunks[0][1][:] = 0
    assert_allclose(reception.apply(outgoing, targets), actual, rtol=0, atol=0)
    assert_allclose(outgoing, original, rtol=0, atol=0)


@pytest.mark.gpu
def test_unequal_order_device_adjoint_and_guard_use_only_rectangular_degrees(cupy_runtime):
    cp, _ = cupy_runtime
    degree_in, degree_out = 6, 1
    positions = np.array([[0, 0, 0], [0.003, 0, 0]], dtype=float)
    k = 1.3
    dtype = np.dtype(np.complex64)
    table = RadialLUT(degree_in + degree_out, k, 1.0, 0.001, dtype=dtype)
    square_table = RadialLUT(2 * degree_in, k, 1.0, 0.001, dtype=dtype)
    assert table.minimum_hankel_radius <= 0.003 < square_table.minimum_hankel_radius
    receiver = PairwiseRegularReception(
        positions,
        lmax_in=degree_in,
        lmax_out=degree_out,
        k=k,
        lut_dr=0.001,
        compute_dtype=dtype,
        accum_dtype=np.complex128,
        backend="cupy",
    )
    x = cp.arange(2 * n_modes(degree_in), dtype=dtype) / 100
    u = cp.arange(2 * n_modes(degree_out), dtype=dtype) * (1 + 1j)
    actual = receiver.apply(x, np.arange(2)).reshape(-1)
    block = translation_block_rect(degree_out, degree_in, k, positions[1], radial_lut=table)
    reverse = translation_block_rect(degree_out, degree_in, k, -positions[1], radial_lut=table)
    dense = np.block([[np.zeros_like(block), reverse], [block, np.zeros_like(block)]])
    assert_allclose(cp.asnumpy(actual), dense @ cp.asnumpy(x), rtol=5e-6)
    device = CuPyPairwiseCouplingOperator(
        degree_in, k, positions, table, dtype, lmax_out=degree_out
    )
    right = cp.vdot(cp.asarray(device.apply_adjoint(u), dtype=cp.complex128), x)
    assert_allclose(cp.asnumpy(cp.vdot(u, actual)), cp.asnumpy(right), rtol=5e-6)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_separate_point_reception_grows_grid_only_for_selected_points(backend):
    points = np.array([[1.0, 0, 0], [4.0, 0, 0], [1e160, 0, 0], [0, 0, 0]])
    values = np.ones((1, n_modes(1)), dtype=np.complex128)
    receiver = PairwiseRegularReception(
        np.zeros((1, 3)),
        points=points,
        lmax_in=1,
        lmax_out=2,
        k=1.3,
        lut_dr=0.01,
        compute_dtype=np.complex128,
        accum_dtype=np.complex128,
        backend=backend,
    )
    first = receiver.apply(values, np.array([0]))
    assert receiver._prepared is not None
    small = receiver._prepared[0]
    assert small.r_grid[-1] < 2
    farther = receiver.apply(values, np.array([1]))
    assert receiver._prepared[0].r_grid[-1] >= 4
    assert receiver._prepared[0] is not small
    for row, actual in enumerate((first, farther)):
        expected = translation_block_rect(2, 1, 1.3, points[row]) @ values[0]
        assert_allclose(actual[0], expected, rtol=5e-13, atol=1e-14)
    cached = receiver._prepared
    with pytest.raises(ValueError, match="interval"):
        receiver.apply(values, np.array([3]))
    assert receiver._prepared is cached
    np.testing.assert_array_equal(receiver.apply(values, np.array([0])), first)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("orders", [(1, 2), (3, 2)])
def test_separate_point_reception_matches_dense_translation(cupy_runtime, dtype, orders):
    cupy, _ = cupy_runtime
    source_order, receiver_order = orders
    positions = np.array([[0, 0, 0], [-0.4, 0.1, 0.2]])
    points = np.array([[0.3, 0.5, 0.2], [0.2, -0.4, 0.1], [0.6, 0.2, -0.1]])
    rng = np.random.default_rng(17)
    values = (
        rng.normal(size=(2, n_modes(source_order)))
        + 1j * rng.normal(size=(2, n_modes(source_order)))
    ).astype(dtype)
    values[1] = 0
    targets = np.array([0, 2, 0, 1])
    common = dict(
        lmax_in=source_order,
        lmax_out=receiver_order,
        k=1.33,
        lut_dr=1 / 16384,
        compute_dtype=dtype,
        accum_dtype=np.complex128,
        points=points,
    )
    reference = PairwiseRegularReception(positions, **common)
    expected = reference.apply(values, targets)
    table = RadialLUT(source_order + receiver_order, 1.33, 2.0, 1 / 16384, dtype=dtype)
    independent = np.stack(
        [
            translation_block_rect(
                receiver_order,
                source_order,
                1.33,
                points[row] - positions[0],
                radial_lut=table,
            )
            .astype(dtype)
            .astype(np.complex128)
            @ values[0]
            for row in targets
        ]
    )
    assert_allclose(expected, independent, rtol=2e-12 if dtype == np.complex128 else 2e-6)
    device_values = cupy.asarray(values)
    receiver = PairwiseRegularReception(positions, **common, backend="cupy")
    actual = cupy.asnumpy(receiver.apply(device_values, targets))
    tolerance = 5e-6 if dtype == np.complex64 else 2e-12
    assert np.linalg.norm(actual - independent) / np.linalg.norm(independent) < tolerance
    assert_allclose(cupy.asnumpy(device_values), values, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_single_centre_reception_skips_preparation_and_owns_zero_batches(
    backend, request, monkeypatch
):
    xp = np if backend == "numpy" else request.getfixturevalue("cupy_runtime")[0]

    def unexpected(*args, **kwargs):
        raise AssertionError("No angular table or device operator is needed without nonself pairs")

    monkeypatch.setattr(reception_module, "translation_block_rect", unexpected)
    monkeypatch.setattr(reception_module, "CuPyPairwiseCouplingOperator", unexpected)
    receiver = PairwiseRegularReception(
        np.zeros((1, 3)),
        lmax_in=1,
        lmax_out=12,
        k=1.33,
        lut_dr=0,
        compute_dtype=np.complex64,
        accum_dtype=np.complex128,
        backend=backend,
    )
    coefficients = xp.ones((1, n_modes(1)), dtype=np.complex64)
    chunks = list(receiver.iter_apply(coefficients, np.array([0, 0, 0]), batch_size=2))
    assert len(chunks) == 2
    assert chunks[0][1].shape == (2, n_modes(12))
    assert chunks[1][1].dtype == np.complex128
    assert_allclose(asnumpy(chunks[0][1]), 0, atol=0)
    chunks[1][1][:] = 7
    assert_allclose(asnumpy(chunks[0][1]), 0, atol=0)
    assert_allclose(asnumpy(coefficients), 1, atol=0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("separate_points", [False, True])
def test_reusable_reception_owns_geometry(backend, separate_points, request):
    xp = np if backend == "numpy" else request.getfixturevalue("cupy_runtime")[0]
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    points = np.array([[0.5, 1.0, 0.0]]) if separate_points else None
    receiver = PairwiseRegularReception(
        positions,
        points=points,
        lmax_in=1,
        lmax_out=2,
        k=1.3,
        lut_dr=0.01,
        compute_dtype=np.complex128,
        accum_dtype=np.complex128,
        backend=backend,
    )
    values = xp.ones((2, n_modes(1)), dtype=np.complex128)
    targets = np.array([0, 0])
    before = asnumpy(receiver.apply(values, targets)).copy()
    positions[1, 0] = 100.0
    if points is not None:
        points[0, 1] = 100.0
    assert not receiver.positions.flags.writeable
    assert not receiver.points.flags.writeable
    assert not np.shares_memory(receiver.positions, positions)
    if points is not None:
        assert not np.shares_memory(receiver.points, points)
    assert_allclose(asnumpy(receiver.apply(values, targets)), before, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_empty_source_reception_does_not_prepare_translation(backend, request, monkeypatch):
    xp = np if backend == "numpy" else request.getfixturevalue("cupy_runtime")[0]

    def unexpected(*args, **kwargs):
        raise AssertionError("Empty source reception must not prepare translation resources")

    monkeypatch.setattr(reception_module, "CuPyPairwiseCouplingOperator", unexpected)
    monkeypatch.setattr(reception_module, "translation_block_rect", unexpected)
    monkeypatch.setattr(reception_module, "RadialLUT", unexpected)
    receiver = PairwiseRegularReception(
        np.empty((0, 3)),
        points=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        lmax_in=1,
        lmax_out=2,
        k=1.3,
        lut_dr=0.0,
        compute_dtype=np.complex64,
        accum_dtype=np.complex128,
        backend=backend,
    )
    values = xp.empty((0, n_modes(1)), dtype=np.complex64)
    targets = np.array([1, 0, 1])
    chunks = list(receiver.iter_apply(values, targets, batch_size=2))
    assert len(chunks) == 2
    for rows, result in chunks:
        assert result.shape == (len(targets[rows]), n_modes(2))
        assert result.dtype == np.complex128
        assert_allclose(asnumpy(result), 0, atol=0)
