"""Prepared finite coupling geometry remains fixed across repeated actions."""

import numpy as np
import pytest

from pyceles.core.indexing import n_modes
from pyceles.core.operators.coupling_pairwise import PairwiseCouplingOperator
from pyceles.core.operators.coupling_pairwise_cupy import CuPyPairwiseCouplingOperator
from pyceles.core.operators.mlfmm import (
    MLFMMCouplingOperator,
    MLFMMOptions,
    prepare_mlfmm_coupling,
    resolve_mlfmm_plan,
)
from pyceles.core.translation import translation_ab5_table


@pytest.mark.parametrize("depth", (1, 2, 3))
def test_prepared_mlfmm_owns_positions(sampled_mlfmm_positions, depth):
    positions = sampled_mlfmm_positions(depth)
    original = positions.copy()
    coupling = prepare_mlfmm_coupling(
        lmax=1,
        k=1.3,
        positions=positions,
        particle_circumscribing_radii=np.full(len(positions), 0.04),
        options=MLFMMOptions(
            max_leaf_particles=2, max_depth=depth, accuracy_level=1, order_additive=0
        ),
    )
    if depth == 1:
        assert isinstance(coupling, PairwiseCouplingOperator)
    else:
        assert isinstance(coupling, MLFMMCouplingOperator)
        assert coupling.resolved_plan.selected_depth == depth
    x = np.arange(len(positions) * n_modes(1), dtype=np.complex128) + 1j
    forward = coupling.apply(x)
    adjoint = coupling.apply_adjoint(x)
    positions[0] += 0.1
    assert not coupling.positions.flags.writeable
    assert not np.shares_memory(coupling.positions, positions)
    np.testing.assert_array_equal(coupling.positions, original)
    np.testing.assert_allclose(coupling.apply(x), forward, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(coupling.apply_adjoint(x), adjoint, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("backend", ("numpy", "cupy"))
def test_pairwise_constructor_owns_positions_without_device_access(backend):
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    original = positions.copy()
    operator: PairwiseCouplingOperator | CuPyPairwiseCouplingOperator
    if backend == "numpy":
        operator = PairwiseCouplingOperator(1, 1.3, positions, translation_ab5_table(1), None)
    else:
        operator = CuPyPairwiseCouplingOperator(1, 1.3, positions, None)
    positions[0] = 100.0
    assert not operator.positions.flags.writeable
    assert not np.shares_memory(operator.positions, positions)
    np.testing.assert_array_equal(operator.positions, original)


@pytest.mark.parametrize("positions", (np.zeros((2, 2)), np.full((2, 3), np.nan)))
def test_pairwise_constructors_reject_malformed_positions(positions):
    with pytest.raises(ValueError, match="positions must"):
        PairwiseCouplingOperator(1, 1.3, positions, None, None)
    with pytest.raises(ValueError, match="positions must"):
        CuPyPairwiseCouplingOperator(1, 1.3, positions, None)


@pytest.mark.parametrize("bad", (np.nan, np.inf, -np.inf))
def test_mlfmm_plan_rejects_nonfinite_geometry_before_integer_binning(bad):
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    radii = np.array([0.1, 0.1])
    with pytest.raises(ValueError, match="finite"):
        resolve_mlfmm_plan(positions, particle_circumscribing_radii=np.array([0.1, bad]))
    positions[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        resolve_mlfmm_plan(positions, particle_circumscribing_radii=radii)
