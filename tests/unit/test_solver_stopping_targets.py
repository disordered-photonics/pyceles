"""Setup guards must not replace or add work to the native norm reductions."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pyceles.linear import _gcro_cupy, krylov_cupy, solvers
from pyceles.linear._stopping import _absolute_residual_target
from pyceles.linear.solvers import solve_linear_system
from pyceles.simulation import SimulationConfig


@pytest.mark.parametrize(
    ("norm", "rtol", "atol", "expected"),
    [(2.0, 0.1, 0.0, 0.2), (2.0, 0.1, 0.5, 0.5), (0.0, 0.0, 0.0, 0.0)],
)
def test_absolute_residual_target_preserves_finite_policy(
    norm: float, rtol: float, atol: float, expected: float
) -> None:
    assert _absolute_residual_target(norm, rtol=rtol, atol=atol) == expected


@pytest.mark.parametrize("name", ["rtol", "atol"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_absolute_residual_target_rejects_invalid_tolerances(name: str, value: float) -> None:
    tolerances = {"rtol": 1.0e-6, "atol": 0.0}
    tolerances[name] = value
    with pytest.raises(ValueError, match=name):
        _absolute_residual_target(1.0, **tolerances)


@pytest.mark.parametrize("norm", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_absolute_residual_target_rejects_unusable_rhs_norm(norm: float) -> None:
    with pytest.raises(FloatingPointError, match="RHS norm"):
        _absolute_residual_target(norm, rtol=1.0e-6, atol=0.0)


def test_absolute_residual_target_rejects_product_overflow() -> None:
    with pytest.raises(FloatingPointError, match="target overflowed"):
        _absolute_residual_target(float(np.finfo(float).max), rtol=2.0, atol=0.0)


@pytest.mark.fake_gpu
@pytest.mark.parametrize(
    "method", ["gmres", "fgmres", "lgmres", "bicgstab", "lsqr", "gcro", "block"]
)
@pytest.mark.parametrize("bad_norm", [float("nan"), float("inf")])
def test_native_solvers_reject_nonfinite_rhs_norm_before_operator_actions(
    monkeypatch: pytest.MonkeyPatch, method: str, bad_norm: float
) -> None:
    # A test-only host stand-in. All cases must stop before a recurrence, custom
    # kernel, preconditioner action, or extra norm evaluation is needed.
    cupy = SimpleNamespace(
        asarray=np.asarray,
        asnumpy=np.asarray,
        array=np.array,
        zeros=np.zeros,
        zeros_like=np.zeros_like,
    )
    norm_calls = 0

    def norm(values: Any, **kwargs: Any) -> float:
        nonlocal norm_calls
        norm_calls += 1
        return bad_norm

    def column_norms(values: Any, **kwargs: Any) -> np.ndarray:
        return np.full(values.shape[1], bad_norm)

    def unexpected_action(values: Any) -> Any:
        pytest.fail("A solve with an unusable RHS norm must not apply the operator.")

    monkeypatch.setattr(krylov_cupy, "_norm", norm)
    monkeypatch.setattr(_gcro_cupy, "_norm", norm)
    monkeypatch.setattr(krylov_cupy, "_norms_block", column_norms)
    rhs = np.ones(3, dtype=np.complex128)
    with pytest.raises(FloatingPointError, match="RHS norm"):
        if method == "lsqr":
            krylov_cupy.lsqr_cupy_native(unexpected_action, unexpected_action, rhs, cupy=cupy)
        elif method == "gcro":
            _gcro_cupy.gcro_cupy_native(unexpected_action, rhs, cupy=cupy)
        elif method == "block":
            krylov_cupy.block_gmres_cupy_native(unexpected_action, rhs[:, None], cupy=cupy)
        else:
            solver = getattr(krylov_cupy, f"{method}_cupy_native")
            solver(unexpected_action, rhs, cupy=cupy)
    assert norm_calls == 1


@pytest.mark.parametrize("rtol", [float("nan"), float("inf")])
def test_simulation_rejects_nonfinite_relative_tolerance(rtol: float) -> None:
    with pytest.raises(ValueError, match=r"solver_rtol.*finite"):
        SimulationConfig(solver_rtol=rtol, verbose=False)


@pytest.mark.parametrize("name", ["rtol", "atol"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
@pytest.mark.parametrize(
    "entrypoint", ["dispatch", "gmres", "bicgstab", "lgmres", "gcrotmk", "lsqr"]
)
def test_public_iterative_entrypoints_reject_invalid_tolerances_before_actions(
    name: str, value: float, entrypoint: str
) -> None:
    def unexpected_action(values: np.ndarray) -> np.ndarray:
        pytest.fail("Invalid stopping controls must be rejected before an operator action.")

    tolerances = {"rtol": 1.0e-6, "atol": 0.0}
    tolerances[name] = value
    with pytest.raises(ValueError, match=name):
        if entrypoint == "dispatch":
            solve_linear_system(
                unexpected_action,
                np.ones(2, dtype=np.complex128),
                method="gmres",
                show_progress=False,
                rtol=tolerances["rtol"],
                atol=tolerances["atol"],
            )
        else:
            solver = getattr(solvers, f"{entrypoint}_scipy")
            actions = (
                (unexpected_action, unexpected_action)
                if entrypoint == "lsqr"
                else (unexpected_action,)
            )
            solver(*actions, np.ones(2, dtype=np.complex128), show_progress=False, **tolerances)


@pytest.mark.parametrize("method", ["gmres", "bicgstab", "lgmres", "gcrotmk"])
@pytest.mark.parametrize("verify", [False, True])
def test_scipy_success_respects_verified_residual(
    method: str, verify: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The complex64 approximation to 1/3 does not satisfy 3*x=1 in a wide
    # residual evaluation.
    # Inject a successful library status so this wrapper regression remains
    # valid if a future SciPy release independently improves its stopping rule.
    import scipy.sparse.linalg as spla

    monkeypatch.setattr(
        spla, method, lambda *args, **kwargs: (np.array([1 / 3], dtype=np.complex64), 0)
    )
    calls = 0

    def action(x: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return 3 * x

    solver = getattr(solvers, f"{method}_scipy")
    result = solver(
        action,
        np.ones(1, dtype=np.complex64),
        rtol=1e-10,
        maxiter=4,
        show_progress=False,
        compute_final_residual=verify,
    )
    assert calls == int(verify)
    if verify:
        assert result.residual_norm == pytest.approx(2.0**-25)
        assert result.info != 0
        assert result.converged_reason == "tolerance_not_met"
    else:
        assert result.info == 0
        assert np.isnan(result.residual_norm)


@pytest.mark.parametrize("residual", [0.125, 0.25, np.nan, np.inf])
def test_verified_scipy_status_uses_absolute_target(residual: float) -> None:
    result = solvers._finalize_result(
        lambda x: np.full_like(x, residual),
        np.zeros(1, dtype=np.complex64),
        np.zeros(1, dtype=np.complex64),
        info=0,
        iterations=0,
        method="gmres",
        stopping_tolerances=(1e-6, 0.125),
    )
    assert (result.info == 0) == (residual == 0.125)


@pytest.mark.parametrize("method", ["gmres", "bicgstab", "lgmres", "gcrotmk"])
def test_scipy_column_rhs_verified_as_one_vector(method: str) -> None:
    rhs = np.array([[1.0], [2.0j]])
    solver = getattr(solvers, f"{method}_scipy")
    result = solver(lambda x: x, rhs, show_progress=False)
    assert result.info == 0
    assert result.relative_residual < 1e-14
    np.testing.assert_allclose(result.x, rhs[:, 0], rtol=1e-14)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_verified_residual_preserves_extreme_finite_scales(scale: float) -> None:
    result = solvers._finalize_result(
        lambda x: x,
        np.array([scale]),
        np.zeros(1),
        info=0,
        iterations=1,
        method="gmres",
        stopping_tolerances=(1e-6, 0.0),
    )
    assert result.info != 0
    assert result.relative_residual == 1.0


def test_multi_rhs_final_diagnostics_preserve_finite_column_scales() -> None:
    rhs = np.array([[1e-200, 1e200], [1e-200j, 1e200j]])
    result = solvers._finalize_multi_result(
        lambda x: x,
        rhs,
        np.zeros_like(rhs),
        info=np.ones(2, dtype=int),
        iterations=np.ones(2, dtype=int),
        method="direct",
    )
    np.testing.assert_allclose(
        result.residual_norm, np.sqrt(2) * np.array([1e-200, 1e200]), rtol=2e-15, atol=0
    )
    np.testing.assert_array_equal(result.relative_residual, [1.0, 1.0])
