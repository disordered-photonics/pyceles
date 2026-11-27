"""Selected and separate-point regular reception, independent of observables."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyceles._optional import asnumpy
from pyceles.core.indexing import n_modes
from pyceles.core.operators import reception as reception_module
from pyceles.core.operators.reception import PairwiseRegularReception
from pyceles.core.translation import translation_block_rect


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
    independent = np.stack(
        [
            translation_block_rect(
                receiver_order,
                source_order,
                1.33,
                points[row] - positions[0],
                radial_lut=reference._lut,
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

    monkeypatch.setattr(reception_module, "translation_ab5_table", unexpected)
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
