"""Linear-system shape and adjoint parity for the NumPy direct fallback."""

import numpy as np
import pytest

from pyceles.core.indexing import n_modes
from pyceles.core.operators.coupling_pairwise import PairwiseCouplingOperator, apply_A_numpy
from pyceles.core.operators.mlfmm import MLFMMOptions, prepare_mlfmm_coupling
from pyceles.core.translation import translation_ab5_table, translation_block


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_direct_fallback_preserves_rhs_shape_and_adjoint(count, dtype):
    lmax = 1
    k = 1.3 + 0.1j
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])[:count]
    operator = prepare_mlfmm_coupling(
        lmax=lmax,
        k=k,
        positions=positions,
        particle_circumscribing_radii=np.full(count, 0.1),
        options=MLFMMOptions(max_depth=0),
        dtype=dtype,
        cache_translation_blocks=True,
    )
    assert isinstance(operator, PairwiseCouplingOperator)
    nm = n_modes(lmax)
    size = count * nm
    ab5 = translation_ab5_table(lmax)
    matrix = np.zeros((size, size), dtype=dtype)
    for i in range(count):
        for j in range(count):
            if i != j:
                matrix[i * nm : (i + 1) * nm, j * nm : (j + 1) * nm] = translation_block(
                    lmax,
                    k,
                    positions[i] - positions[j],
                    ab5=ab5,
                    radial_lut=operator.radial_lut,
                )
    rng = np.random.default_rng(42)
    x = (rng.normal(size=(size, 6)) + 1j * rng.normal(size=(size, 6))).astype(dtype)[:, ::2]
    for action, expected in ((operator.apply, matrix), (operator.apply_adjoint, matrix.conj().T)):
        for state in (x[:, 0], x[:, :1], x, x[:, :0]):
            actual = action(state)
            assert actual.shape == state.shape
            assert actual.dtype == np.dtype(dtype)
            assert not np.shares_memory(actual, state)
            np.testing.assert_allclose(actual, expected @ state, rtol=2e-6, atol=2e-6)
        with pytest.raises(ValueError, match="Coupling apply expects"):
            action(x.reshape(count, nm, 3))


def test_pairwise_low_level_A_preserves_rhs_matrix():
    lmax = 1
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    k = 1.3
    nm = n_modes(lmax)
    x = np.arange(2 * nm * 3, dtype=np.complex128).reshape(2 * nm, 3)
    ab5 = translation_ab5_table(lmax)
    diag = np.arange(2 * nm).reshape(2, nm) * 0.01
    operator = PairwiseCouplingOperator(lmax, k, positions, ab5, None)
    actual = apply_A_numpy(
        lmax,
        k,
        positions,
        x,
        T_M=np.empty(0),
        T_N=np.empty(0),
        T_diag=diag,
        ab5=ab5,
        radial_lut=None,
    )
    np.testing.assert_allclose(actual, x - diag.reshape(-1, 1) * operator.apply(x))
