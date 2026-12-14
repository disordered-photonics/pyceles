"""Physical Ewald cache representations and their common action contract."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyceles.core.lattice import RectangularLattice2D
from pyceles.core.operators import CuPyPeriodicCouplingOperator, PeriodicCouplingOperator
from pyceles.core.periodic import PeriodicOptions, PeriodicSpec
from pyceles.core.translation import translation_ab5_table


def _case(dtype: Any) -> dict[str, Any]:
    return dict(
        lmax=3,
        k=2 * np.pi * (1.33 + 0.04j) / 550,
        positions=np.array([[0.0, 0.0, 40.0], [210.0, -120.0, 185.0], [30.0, 80.0, 40.0]]),
        ab5=translation_ab5_table(3, dtype=dtype),
        periodic=PeriodicSpec(
            lattice=RectangularLattice2D(900.0, 850.0),
            options=PeriodicOptions(method="ewald", eta=0.004, real_shells=3, reciprocal_shells=3),
        ),
        k_parallel=np.array([4e-4, -2e-4]),
        dtype=np.dtype(dtype),
    )


def _reject_recompute(*args, **kwargs):
    raise AssertionError("A populated structural cache must not evaluate Ewald again")


def _exercise(uncached, dense, compact, xp, asnumpy, dtype):
    n = compact.n_particles * compact.n_modes
    rng = np.random.default_rng(42)
    x = xp.asarray((rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))).astype(dtype))
    z = xp.asarray((rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))).astype(dtype))
    dense.populate()
    compact.populate()
    ref = dense.apply(x)
    ref_h = dense.apply_adjoint(z)
    tol = 5e-5 if dtype == np.complex64 else 2e-10
    for op in (uncached, compact):
        np.testing.assert_allclose(asnumpy(op.apply(x)), asnumpy(ref), rtol=tol, atol=tol)
        np.testing.assert_allclose(asnumpy(op.apply_adjoint(z)), asnumpy(ref_h), rtol=tol, atol=tol)
        np.testing.assert_allclose(
            asnumpy(op.apply(x[:, 0])), asnumpy(ref[:, 0]), rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            asnumpy(op.apply_adjoint(z[:, 0])), asnumpy(ref_h[:, 0]), rtol=tol, atol=tol
        )
        assert op.apply(x[:, :0]).shape == (n, 0)
        assert op.apply_adjoint(z[:, :0]).shape == (n, 0)
        with pytest.raises(ValueError):
            op.apply(x.reshape(3, -1))
    for batch in compact.iter_source_block_batches(for_dense_assembly=True):
        eye = xp.eye(n, dtype=dtype)
        for local, source in enumerate(batch.source_indices):
            cols = slice(source * compact.n_modes, (source + 1) * compact.n_modes)
            expected = dense.apply(eye[:, cols])
            np.testing.assert_allclose(
                asnumpy(batch.blocks[local]).reshape(n, compact.n_modes),
                asnumpy(expected),
                rtol=tol,
                atol=tol,
            )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_numpy_structural_cache(dtype, monkeypatch):
    kwargs = _case(dtype)
    uncached = PeriodicCouplingOperator(**kwargs)
    dense = PeriodicCouplingOperator(**kwargs, cache_blocks=True)
    compact = PeriodicCouplingOperator(**kwargs, cache_structural_sums=True)
    _exercise(uncached, dense, compact, np, np.asarray, dtype)
    cache = compact._ewald_structural_cache
    assert cache is not None and cache.shape == (3, 3, 49)
    assert cache.dtype == np.dtype(dtype)
    assert compact._dense_w_cache is None
    import pyceles.core.operators.coupling_periodic as operator_module
    import pyceles.core.periodic.ewald as ewald

    monkeypatch.setattr(ewald, "periodic_ewald_sums_for_source", _reject_recompute)
    monkeypatch.setattr(operator_module, "periodic_ewald_sums_for_source", _reject_recompute)
    compact.populate()
    compact.apply(np.ones(90, dtype=dtype))
    compact.apply_adjoint(np.ones(90, dtype=dtype))
    assert compact._ewald_structural_cache is cache


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cupy_structural_cache(dtype, cupy_runtime, monkeypatch):
    cp, _ = cupy_runtime
    kwargs = _case(dtype)
    uncached = CuPyPeriodicCouplingOperator(**kwargs)
    dense = CuPyPeriodicCouplingOperator(**kwargs, cache_blocks=True)
    compact = CuPyPeriodicCouplingOperator(**kwargs, cache_structural_sums=True)
    for op in (uncached, compact):
        monkeypatch.setattr(op, "_source_batch_size", lambda **_: 2)
    empty_rhs = cp.empty((90, 0), dtype=dtype)
    assert cp.asnumpy(compact.apply(empty_rhs)).shape == (90, 0)
    assert cp.asnumpy(compact.apply_adjoint(empty_rhs)).shape == (90, 0)
    assert compact._ewald_structural_cache_gpu is None
    _exercise(uncached, dense, compact, cp, cp.asnumpy, dtype)
    cache = compact._ewald_structural_cache_gpu
    assert cache is not None and cache.shape == (3, 3, 49)
    assert cache.dtype == np.dtype(dtype)
    assert compact._dense_w_cache_gpu is None
    monkeypatch.setattr(compact, "_structural_sums_for_sources", _reject_recompute)
    compact.populate()
    compact.apply(cp.ones(90, dtype=dtype))
    compact.apply_adjoint(cp.ones(90, dtype=dtype))
    assert compact._ewald_structural_cache_gpu is cache


@pytest.mark.parametrize("operator", [PeriodicCouplingOperator, CuPyPeriodicCouplingOperator])
def test_cache_representations_are_exclusive(operator):
    with pytest.raises(ValueError, match="exclusive"):
        operator(**_case(np.complex128), cache_blocks=True, cache_structural_sums=True)


@pytest.mark.parametrize("operator", [PeriodicCouplingOperator, CuPyPeriodicCouplingOperator])
def test_periodic_preparation_owns_geometry(operator):
    kwargs = _case(np.complex128)
    positions, bloch = kwargs["positions"], kwargs["k_parallel"]
    radii = np.array([10.0, 20.0, 30.0])
    expected_positions, expected_bloch, expected_radii = (
        positions.copy(),
        bloch.copy(),
        radii.copy(),
    )
    op = operator(**kwargs, circumscribing_radii=radii)
    positions[:] = 0
    bloch[:] = 0
    radii[:] = 0
    np.testing.assert_array_equal(op.positions, expected_positions)
    np.testing.assert_array_equal(op.k_parallel, expected_bloch)
    np.testing.assert_array_equal(op.circumscribing_radii, expected_radii)
    for arr in (op.positions, op.k_parallel, op.circumscribing_radii):
        assert arr is not None
        with pytest.raises(ValueError):
            arr.setflags(write=True)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_numpy_dense_cache_streams_then_reuses_matrix(dtype, monkeypatch):
    op = PeriodicCouplingOperator(**_case(dtype), cache_blocks=True)
    n = op.n_particles * op.n_modes
    nm = op.n_modes
    # A direct assembly must not implicitly allocate a second dense W.
    expected = np.empty((n, n), dtype=dtype)
    for batch in op.iter_source_block_batches(for_dense_assembly=True):
        (source,) = batch.source_indices
        expected[:, source * nm : (source + 1) * nm] = batch.blocks[0].reshape(n, nm)
    assert op._dense_w_cache is None
    assert op._block_projection_cache is None
    assert op.apply(np.empty((n, 0), dtype=dtype)).shape == (n, 0)
    assert op._dense_w_cache is None

    op.populate()
    matrix = op._dense_w_cache
    assert matrix is not None
    assert matrix.flags.c_contiguous
    assert matrix.dtype == np.dtype(dtype)
    assert op._block_projection_cache is None
    assert op._ewald_shell_workspace is None
    tol = 5e-5 if dtype == np.complex64 else 2e-10
    np.testing.assert_allclose(matrix, expected, rtol=tol, atol=tol)
    monkeypatch.setattr(op, "_compute_blocks_for_source", _reject_recompute)
    op.populate()
    assert op._dense_w_cache is matrix
    rng = np.random.default_rng(42)
    x = (rng.normal(size=(n, 6)) + 1j * rng.normal(size=(n, 6))).astype(dtype)[:, ::2]
    y = op.apply(x)
    saved = y.copy()
    np.testing.assert_allclose(y, expected @ x, rtol=tol, atol=tol)
    np.testing.assert_allclose(op.apply_adjoint(x), expected.conj().T @ x, rtol=tol, atol=tol)
    np.testing.assert_array_equal(y, saved)
    for batch in op.iter_source_block_batches(for_dense_assembly=True):
        (source,) = batch.source_indices
        assert np.shares_memory(batch.blocks, matrix)
        with pytest.raises(ValueError):
            batch.blocks.setflags(write=True)
        np.testing.assert_allclose(
            batch.blocks[0].reshape(n, nm),
            expected[:, source * nm : (source + 1) * nm],
            rtol=tol,
            atol=tol,
        )


def test_numpy_dense_cache_population_is_transactional(monkeypatch):
    op = PeriodicCouplingOperator(**_case(np.complex128), cache_blocks=True)
    compute = op._compute_blocks_for_source

    def fail(source):
        if source == 1:
            raise RuntimeError("failed source")
        return compute(source)

    monkeypatch.setattr(op, "_compute_blocks_for_source", fail)
    with pytest.raises(RuntimeError, match="failed source"):
        op.populate()
    assert op._dense_w_cache is None
    assert op._block_projection_cache is None
    assert op._ewald_shell_workspace is None
    monkeypatch.setattr(op, "_compute_blocks_for_source", compute)
    op.populate()
    assert op._dense_w_cache is not None


def test_numpy_failed_compact_cache_fill_releases_preparation(monkeypatch):
    import pyceles.core.operators.coupling_periodic as operator_module

    op = PeriodicCouplingOperator(**_case(np.complex128), cache_structural_sums=True)
    compute = operator_module.periodic_ewald_sums_for_source

    def fail(**kwargs):
        if kwargs["source_index"] == 1:
            raise RuntimeError("failed source")
        return compute(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(operator_module, "periodic_ewald_sums_for_source", fail)
        with pytest.raises(RuntimeError, match="failed source"):
            op.populate()
    assert op._ewald_structural_cache is None
    assert op._ewald_shell_workspace is None
    op.populate()
    assert op._ewald_structural_cache is not None


@pytest.mark.gpu
@pytest.mark.parametrize("cache_blocks", [False, True])
@pytest.mark.parametrize("close_early", [False, True])
def test_cupy_streamed_block_assembly_releases_projection(cache_blocks, close_early, monkeypatch):
    op = CuPyPeriodicCouplingOperator(**_case(np.complex128), cache_blocks=cache_blocks)
    monkeypatch.setattr(op, "_source_batch_size", lambda **_: 1)
    batches = op.iter_source_block_batches(for_dense_assembly=True)
    next(batches)
    assert op._block_projection_gpu is not None
    if close_early:
        batches.close()
    else:
        for _ in batches:
            pass
    assert op._block_projection_gpu is None
    assert op._dense_w_cache_gpu is None


@pytest.mark.gpu
@pytest.mark.parametrize("compact", [False, True])
def test_cupy_failed_cache_fill_releases_preparation(monkeypatch, compact):
    op = CuPyPeriodicCouplingOperator(
        **_case(np.complex128), cache_blocks=not compact, cache_structural_sums=compact
    )
    monkeypatch.setattr(op, "_source_batch_size", lambda **_: 1)
    compute = op._structural_sums_for_sources

    def fail(sources):
        if sources.start == 1:
            raise RuntimeError("failed source")
        return compute(sources)

    with monkeypatch.context() as patch:
        patch.setattr(op, "_structural_sums_for_sources", fail)
        with pytest.raises(RuntimeError, match="failed source"):
            op.populate()
    assert op._dense_w_cache_gpu is None
    assert op._ewald_structural_cache_gpu is None
    assert op._block_projection_gpu is None
    assert op._workspace is None
    assert op._self_correction_gpu is None
    op.populate()
    assert (op._ewald_structural_cache_gpu is not None) == compact
    assert (op._dense_w_cache_gpu is not None) == (not compact)
