from __future__ import annotations

import weakref
from typing import Any

import numpy as np
import pytest

from pyceles.linear.krylov_cupy import (
    _basis_dots,
    _basis_update,
    _block_basis_projection,
    _block_basis_update,
    _dot,
    _norm,
    _norms_block,
    block_gmres_cupy_native,
    fgmres_cupy_native,
    gmres_cupy_native,
    lgmres_cupy_native,
)

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("case", ("roundoff", "overflow"))
def test_dot_widens_operands_before_multiplication(
    cupy_runtime: tuple[Any, Any], case: str
) -> None:
    cupy, _ = cupy_runtime
    if case == "roundoff":
        # The first product rounds to 1 in float32, erasing the final -2**-46.
        eps = 2.0**-23
        left = np.asarray([1.0 + eps, 1.0], dtype=np.complex64)
        right = np.asarray([1.0 - eps, -1.0], dtype=np.complex64)
    else:
        # Inputs fit in float32, but their products require float64 range.
        scale = 2.0**70
        left = np.asarray([scale * (1.0 + 1.0j), -scale], dtype=np.complex64)
        right = np.asarray([scale * (1.0 - 1.0j), scale * 1.0j], dtype=np.complex64)
    expected = np.vdot(left.astype(np.complex128), right.astype(np.complex128))
    actual = _dot(
        cupy.asarray(left),
        cupy.asarray(right),
        cupy=cupy,
        accum_dtype=np.dtype(np.complex128),
    )
    assert actual.dtype == np.dtype(np.complex128)
    np.testing.assert_array_equal(cupy.asnumpy(actual), expected)


@pytest.mark.parametrize(
    ("input_dtype", "accum_dtype"),
    ((np.complex64, np.complex64), (np.complex64, np.complex128), (np.complex128, np.complex128)),
)
@pytest.mark.parametrize("strided", (False, True))
def test_block_norms_match_wide_reference_without_widening_input(
    cupy_runtime: tuple[Any, Any],
    monkeypatch,
    input_dtype,
    accum_dtype,
    strided: bool,
) -> None:
    cupy, _ = cupy_runtime
    rng = np.random.default_rng(20261003)
    host = (rng.standard_normal((258, 6)) + 1j * rng.standard_normal((258, 6))).astype(input_dtype)
    device = cupy.asarray(host)
    if strided:
        host = host[::2, ::2]
        device = device[::2, ::2]
    expected = np.linalg.norm(host.astype(accum_dtype), axis=0)
    expected_frob = np.linalg.norm(host.astype(accum_dtype))
    original_asarray = cupy.asarray

    def no_input_widening(values, dtype=None, *args, **kwargs):
        if values is device and dtype is not None:
            assert np.dtype(dtype).itemsize <= device.dtype.itemsize
        return original_asarray(values, dtype, *args, **kwargs)

    monkeypatch.setattr(cupy, "asarray", no_input_widening)
    actual = _norms_block(device, cupy=cupy, accum_dtype=np.dtype(accum_dtype))
    tolerance = 2.0e-6 if accum_dtype == np.complex64 else 2.0e-14
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(cupy.asnumpy(actual), expected, rtol=tolerance, atol=0.0)
    actual_frob = _norm(device, cupy=cupy, accum_dtype=np.dtype(accum_dtype))
    np.testing.assert_allclose(actual_frob, expected_frob, rtol=tolerance, atol=0.0)


@pytest.mark.parametrize("shape", ((0, 3), (7, 0), (0, 0)))
def test_block_norms_empty_axes(cupy_runtime: tuple[Any, Any], shape) -> None:
    cupy, _ = cupy_runtime
    actual = _norms_block(
        cupy.empty(shape, dtype=cupy.complex64),
        cupy=cupy,
        accum_dtype=np.dtype(np.complex128),
    )
    assert actual.shape == (shape[1],)
    assert actual.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(cupy.asnumpy(actual), np.zeros(shape[1]))


@pytest.mark.parametrize(
    ("input_dtype", "accum_dtype"),
    ((np.complex64, np.complex64), (np.complex64, np.complex128), (np.complex128, np.complex128)),
)
@pytest.mark.parametrize("n_blocks", (1, 4))
def test_block_projection_packs_into_owned_accumulation_workspace(
    cupy_runtime: tuple[Any, Any],
    input_dtype,
    accum_dtype,
    n_blocks: int,
) -> None:
    cupy, _ = cupy_runtime
    rng = np.random.default_rng(20261004)
    n, p = 17, 3
    basis_host = (
        rng.standard_normal((n_blocks, 2 * n, p)) + 1j * rng.standard_normal((n_blocks, 2 * n, p))
    ).astype(input_dtype)
    values_host = (rng.standard_normal((2 * n, p)) + 1j * rng.standard_normal((2 * n, p))).astype(
        input_dtype
    )
    basis = cupy.asarray(basis_host)[:, ::2, :]
    values = cupy.asarray(values_host)[::2, :]
    # Force several chunks and a short final chunk without large allocations.
    budget = 5 * (n_blocks * p + p) * np.dtype(accum_dtype).itemsize
    actual = _block_basis_projection(
        basis,
        values,
        cupy=cupy,
        accum_dtype=np.dtype(accum_dtype),
        workspace_bytes=budget,
    )
    packed = basis_host[:, ::2, :].transpose(1, 0, 2).reshape(n, n_blocks * p)
    expected = packed.astype(accum_dtype).conj().T @ values_host[::2, :].astype(accum_dtype)
    tolerance = 5.0e-6 if accum_dtype == np.complex64 else 2.0e-13
    assert actual.dtype == np.dtype(accum_dtype)
    np.testing.assert_allclose(cupy.asnumpy(actual), expected, rtol=tolerance, atol=tolerance)
    np.testing.assert_array_equal(cupy.asnumpy(basis), basis_host[:, ::2, :])
    np.testing.assert_array_equal(cupy.asnumpy(values), values_host[::2, :])

    updated = _block_basis_update(values, -actual, basis)
    reference = values_host[::2] - packed.astype(accum_dtype) @ cupy.asnumpy(actual)
    np.testing.assert_allclose(
        cupy.asnumpy(updated), reference.astype(input_dtype), rtol=tolerance, atol=tolerance
    )
    np.testing.assert_array_equal(cupy.asnumpy(values), values_host[::2])


@pytest.mark.parametrize("p", [1, 2, 3, 4, 8])
@pytest.mark.parametrize(
    "storage,accum",
    [(np.complex64, np.complex64), (np.complex64, np.complex128), (np.complex128, np.complex128)],
)
def test_block_projection_matches_dense_adjoint(cupy_runtime, p, storage, accum):
    cp, _ = cupy_runtime
    rng = np.random.default_rng(42)
    n = 2053
    blocks = 5
    data = rng.standard_normal((blocks + 1, n, p, 2)).view(np.complex128)[..., 0].astype(storage)
    basis, w = data[:-1], data[-1]
    packed = basis.transpose(1, 0, 2).reshape(n, blocks * p)
    expected = packed.astype(np.complex128).conj().T @ w.astype(np.complex128)
    # Force two partitions with multiple grid strides and an uneven final row.
    result = _block_basis_projection(
        cp.asarray(basis),
        cp.asarray(w),
        cupy=cp,
        accum_dtype=np.dtype(accum),
        workspace_bytes=2 * blocks * p * p * np.dtype(accum).itemsize,
    )
    assert result.dtype == accum
    tol = 2e-6 if accum == np.complex64 else 2e-14
    np.testing.assert_allclose(cp.asnumpy(result), expected, atol=tol * np.sqrt(n), rtol=tol)


def test_block_projection_widens_before_multiplication(cupy_runtime):
    cp, _ = cupy_runtime
    eps = 2.0**-23
    basis = cp.asarray([[[1 + eps, 0], [1, 0]]], dtype=cp.complex64)
    w = cp.asarray([[1 - eps, 0], [-1, 0]], dtype=cp.complex64)
    result = _block_basis_projection(basis, w, cupy=cp, accum_dtype=np.dtype(np.complex128))
    np.testing.assert_array_equal(cp.asnumpy(result), [[-(eps**2), 0], [0, 0]])


def test_block_update_rounds_after_cancellation(cupy_runtime):
    cupy, _ = cupy_runtime
    basis = cupy.ones((2, 5, 2), dtype=cupy.complex64)
    weights = cupy.zeros((4, 2), dtype=cupy.complex128)
    weights[0, 0] = 1 + 2.0**-30
    weights[3, 1] = 1 - 2.0**-30
    actual = _block_basis_update(-basis[0], weights, basis)
    assert actual.dtype == cupy.complex64
    np.testing.assert_array_equal(cupy.asnumpy(actual), np.tile([2.0**-30, -(2.0**-30)], (5, 1)))


@pytest.mark.parametrize(
    "input_dtype,accum_dtype,exponent",
    [
        (np.complex64, np.complex64, 26),
        (np.complex64, np.complex128, 55),
        (np.complex128, np.complex128, 55),
    ],
)
def test_block_update_preserves_sum_through_complex_product_cancellation(
    cupy_runtime, input_dtype, accum_dtype, exponent
):
    cupy, _ = cupy_runtime
    large = float(2**exponent)
    # The second product is purely imaginary or purely real. Its two large
    # cancelling components must not erase the first product's unit component.
    basis = cupy.asarray(np.tile([1, 1 + 1j], (1, 5, 1)), dtype=input_dtype)
    weights = cupy.asarray([[1, 1j], [large + 1j * large, large - 1j * large]], dtype=accum_dtype)
    x = cupy.zeros((5, 2), dtype=input_dtype)
    actual = _block_basis_update(x, weights, basis)
    expected = np.tile([1 + 2j * large, 2 * large + 1j], (5, 1)).astype(input_dtype)
    assert actual.dtype == input_dtype
    np.testing.assert_array_equal(cupy.asnumpy(actual), expected)


@pytest.mark.parametrize("input_dtype", (np.complex64, np.complex128))
def test_basis_projection_strided(cupy_runtime, input_dtype):
    cupy, _ = cupy_runtime
    rng = np.random.default_rng(42)
    storage = (rng.normal(size=(10, 34)) + 1j * rng.normal(size=(10, 34))).astype(input_dtype)
    rows = cupy.asarray(storage)[::2, ::2]
    x = rows[0]
    weights = _basis_dots(rows, x, accum_dtype=np.dtype(np.complex128))
    actual = _basis_update(x, -weights, rows)
    host = storage[::2, ::2].astype(np.complex128)
    expected = host.conj() @ host[0]
    np.testing.assert_allclose(cupy.asnumpy(weights), expected, atol=1e-12, rtol=1e-12)
    assert actual.dtype == input_dtype
    tolerance = 3e-6 if input_dtype == np.complex64 else 1e-12
    np.testing.assert_allclose(
        cupy.asnumpy(actual), host[0] - expected @ host, atol=tolerance, rtol=tolerance
    )
    np.testing.assert_array_equal(cupy.asnumpy(rows), storage[::2, ::2])


def test_basis_update_rounds_after_cancellation(cupy_runtime):
    cupy, _ = cupy_runtime
    epsilon = 2.0**-24
    weights = cupy.asarray([1.0 + epsilon], dtype=cupy.complex128)
    basis = cupy.ones((1, 3), dtype=cupy.complex64)
    actual = _basis_update(-basis[0], weights, basis)
    np.testing.assert_array_equal(cupy.asnumpy(actual), np.full(3, epsilon, dtype=np.complex64))


def test_lgmres_right_preconditioning_starts_from_physical_residual(cupy_runtime):
    cupy, _ = cupy_runtime
    diagonal = cupy.asarray([2, 3, 5], dtype=cupy.complex128)
    b = cupy.asarray([1j, 2, -3], dtype=cupy.complex128)
    result = lgmres_cupy_native(
        lambda v: diagonal * v,
        b,
        cupy=cupy,
        preconditioner=lambda v: v / diagonal,
        x0=cupy.ones_like(b),
        maxiter=1,
        rtol=1e-12,
    )
    assert result.info == 0
    np.testing.assert_allclose(cupy.asnumpy(result.x), cupy.asnumpy(b / diagonal), atol=1e-12)


@pytest.mark.parametrize("solver", (gmres_cupy_native, fgmres_cupy_native, lgmres_cupy_native))
@pytest.mark.parametrize("refinement", ("never", "ifneeded", "always"))
def test_cgs_mixed_precision_solvers_reconstruct_across_restarts(cupy_runtime, solver, refinement):
    cupy, _ = cupy_runtime
    rng = np.random.default_rng(23)
    n = 24
    matrix = np.diag(np.linspace(1.0, 3.0, n)).astype(np.complex64)
    matrix += (0.02 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))).astype(
        np.complex64
    )
    expected = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    a = cupy.asarray(matrix)
    b = cupy.asarray(matrix @ expected)
    result = solver(
        lambda x: a @ x,
        b,
        cupy=cupy,
        operator_dtype=np.complex64,
        accum_dtype=np.complex128,
        orthogonalization="cgs",
        cgs_refinement=refinement,
        restart=3,
        maxiter=60,
        rtol=2e-6,
    )
    assert result.info == 0
    assert result.iterations > 3
    assert result.relative_residual <= 2e-6
    actual = cupy.asnumpy(result.x)
    rhs_wide = cupy.asnumpy(b).astype(np.complex128)
    residual = rhs_wide - matrix.astype(np.complex128) @ actual.astype(np.complex128)
    assert np.linalg.norm(residual) / np.linalg.norm(rhs_wide) <= 2.2e-6
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize(
    "solver", (fgmres_cupy_native, lgmres_cupy_native, block_gmres_cupy_native)
)
def test_device_restart_releases_previous_basis(cupy_runtime, monkeypatch, solver):
    cupy, _ = cupy_runtime
    n = 64
    block = solver is block_gmres_cupy_native
    basis_shape = (2, n, 2) if block else (2, n)
    refs: list[weakref.ReferenceType[Any]] = []
    live_at_allocation = []
    original_empty = cupy.empty

    def tracked_empty(shape, *args, **kwargs):
        result = original_empty(shape, *args, **kwargs)
        if isinstance(shape, tuple) and shape == basis_shape:
            live_at_allocation.append(sum(ref() is not None for ref in refs))
            refs.append(weakref.ref(result))
        return result

    monkeypatch.setattr(cupy, "empty", tracked_empty)
    rng = np.random.default_rng(41)
    b = cupy.asarray(rng.standard_normal((n, 2) if block else (n,)), dtype=cupy.complex128)
    diagonal = cupy.linspace(1.0, 3.0, n)
    if block:
        diagonal = diagonal[:, None]
    kwargs = {"outer_k": 0} if solver is lgmres_cupy_native else {}
    result = solver(
        lambda x: diagonal * x,
        b,
        cupy=cupy,
        preconditioner=lambda x: x,
        restart=1,
        maxiter=2,
        rtol=0.0,
        atol=0.0,
        **kwargs,
    )
    assert result.iterations == 2
    assert live_at_allocation == [0, 0]
    assert all(ref() is None for ref in refs)
