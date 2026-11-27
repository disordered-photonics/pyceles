"""Rectangular leaf translations and selected higher-order hierarchy reception."""

from functools import cache

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyceles._optional import asnumpy
from pyceles.core.indexing import iter_modes, n_modes
from pyceles.core.operators import reception as reception_module
from pyceles.core.operators.mlfmm import (
    MLFMMCouplingOperator,
    MLFMMOptions,
    _leaf_translation_blocks_from_pair_deltas,
    prepare_mlfmm_coupling,
)
from pyceles.core.operators.mlfmm_cupy import CuPyMLFMMHostCachePolicy
from pyceles.core.operators.mlfmm_reception import MLFMMRegularReception
from pyceles.core.operators.mlfmm_reception_cupy import CuPyMLFMMRegularReception
from pyceles.core.operators.reception import PairwiseRegularReception
from pyceles.core.translation import RadialLUT, translation_block_rect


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


@pytest.mark.parametrize("orders", [(1, 3), (3, 1), (2, 4), (4, 2)])
@pytest.mark.parametrize("k", [1.33, 1.33 + 0.08j])
@pytest.mark.parametrize("use_lut", [False, True], ids=["native", "lut"])
def test_compact_regular_blocks_match_independent_dense_reference(orders, k, use_lut):
    receiver_order, source_order = orders
    deltas = np.array(
        [
            [0, 0, 0],
            [0.3, -0.2, 0.4],
            [0, 0, -0.3],
            [1e-12, -2e-12, 0.3],
        ]
    )
    lut = RadialLUT(max(orders), k, 1.0, 1 / 4096) if use_lut else None
    actual = _leaf_translation_blocks_from_pair_deltas(
        lmax_out=receiver_order,
        lmax_in=source_order,
        k=k,
        pair_deltas=deltas,
        radial_lut=lut,
        dtype=np.dtype(np.complex128),
    )
    expected = np.stack(
        [
            translation_block_rect(
                receiver_order, source_order, k, delta, radial_lut=lut, family="interior"
            )
            for delta in deltas
        ]
    )
    assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)


@pytest.fixture(scope="module")
def reception_hierarchy():
    @cache
    def build(depth, k, dense=False, compute_dtype=np.complex128):
        if depth == 4:
            # Exercise a deep tree without subwavelength leaves amplifying
            # roundoff in sampled box states before the receiver is tested.
            corners = np.array(
                [[x, y, z] for x in (-12.0, 12.0) for y in (-12.0, 12.0) for z in (-12.0, 12.0)]
            )
            offsets = ([0, 0, 0], [0.6, 0.45, 0.3], [1.5, 0.9, 0.75], [1.8, 1.5, 1.2])
            extra = [[3.3, 0.6, 0.3], [6.9, 1.35, 0.9], [1.8, 3.6, 0.9]]
        else:
            corners = np.array(
                [[x, y, z] for x in (-4.0, 4.0) for y in (-4.0, 4.0) for z in (-4.0, 4.0)]
            )
            offsets = ([0, 0, 0], [0.2, 0.15, 0.1], [0.5, 0.3, 0.25], [0.6, 0.5, 0.4])
            extra = [[1.1, 0.2, 0.1], [2.3, 0.45, 0.3], [0.6, 1.2, 0.3]]
        positions = np.vstack([corners + offset for offset in offsets] + [corners[0] + extra])
        lut = RadialLUT(
            1, k, np.linalg.norm(np.ptp(positions, axis=0)), 2 * np.pi / 8192, dtype=compute_dtype
        )
        coupling = prepare_mlfmm_coupling(
            lmax=1,
            k=k,
            positions=positions,
            particle_circumscribing_radii=np.full(len(positions), 0.04),
            radial_lut=lut,
            options=MLFMMOptions(
                max_leaf_particles=2,
                max_depth=depth,
                accuracy_level=3,
                order_additive=2,
                interpolation_half_width=3,
            ),
            build_leaf_maps=dense,
            minimum_box_order=2,
            dtype=compute_dtype,
        )
        assert isinstance(coupling, MLFMMCouplingOperator)
        assert coupling.resolved_plan.selected_depth == depth
        operators = (
            coupling.single_level if coupling.single_level is not None else coupling.multilevel
        )
        assert operators is not None
        assert not operators.aggregation
        assert operators.leaf_groups
        assert all((group.aggregation is not None) == dense for group in operators.leaf_groups)
        particle_leaf = np.empty(len(positions), dtype=np.intp)
        for leaf in operators.partition.leaves:
            particle_leaf[leaf.particle_indices] = leaf.id
        source_leaf = particle_leaf[0]
        near_leaves = {source_leaf}
        for first, second in operators.partition.leaf_near_pairs:
            if first == source_leaf:
                near_leaves.add(second)
            if second == source_leaf:
                near_leaves.add(first)
        far = np.flatnonzero(~np.isin(particle_leaf, tuple(near_leaves)))
        assert len(far) >= 3
        far_targets = far[[0, len(far) // 2, -1, 0]]
        reference = PairwiseRegularReception(
            positions,
            lmax_out=2,
            lmax_in=1,
            k=k,
            lut_dr=lut.dr,
            compute_dtype=compute_dtype,
            accum_dtype=np.complex128,
        )
        return coupling, reference, far_targets

    return build


@pytest.mark.parametrize(
    "depth,backend,leaf_mode,k",
    [
        (2, "numpy", "on_the_fly", 1.33),
        (3, "numpy", "on_the_fly", 1.33 + 0.08j),
        (4, "numpy", "on_the_fly", 1.33),
        pytest.param(2, "cupy", "on_the_fly", 1.33, marks=pytest.mark.gpu),
        pytest.param(3, "cupy", "dense", 1.33, marks=pytest.mark.gpu),
        pytest.param(3, "cupy", "on_the_fly", 1.33 + 0.08j, marks=pytest.mark.gpu),
        pytest.param(4, "cupy", "on_the_fly", 1.33, marks=pytest.mark.gpu),
    ],
)
def test_higher_reception_matches_original_action_and_pairwise_far_shell(
    reception_hierarchy, depth, backend, leaf_mode, k, request
):
    coupling, pairwise, far_targets = reception_hierarchy(depth, k, leaf_mode == "dense")
    rng = np.random.default_rng(48)
    values = rng.normal(size=(len(coupling.positions), 6)) + 1j * rng.normal(
        size=(len(coupling.positions), 6)
    )
    original = values.copy()
    receiver: MLFMMRegularReception | CuPyMLFMMRegularReception
    if backend == "cupy":
        cupy, _ = request.getfixturevalue("cupy_runtime")
        receiver = CuPyMLFMMRegularReception(
            coupling,
            lmax_out=2,
            accum_dtype=np.complex128,
            host_cache_policy=CuPyMLFMMHostCachePolicy(
                leaf_apply_mode=leaf_mode,
                host_cache_retention="none",
                leaf_otf_chunk_leaves=2,
            ),
        )
        values = cupy.asarray(values)
        baseline = asnumpy(receiver._gpu.apply(values.reshape(-1))).reshape(-1, 6)
    else:
        receiver = MLFMMRegularReception(coupling, lmax_out=2, accum_dtype=np.complex128)
        baseline = coupling.apply(values.reshape(-1)).reshape(-1, 6)
    targets = np.array([34, 0, 17, 34, 1, 10, 17])
    expected = asnumpy(receiver.apply(values, targets))
    lower = np.array([index for _, degree, _, index in iter_modes(2) if degree == 1])
    # Different traversal/reduction shapes need not round identically after
    # sampled translation. Keep this much tighter than the far approximation.
    assert_allclose(expected[:, lower], baseline[targets], rtol=1e-9, atol=2e-11)

    retained = []

    def keep(rows, received):
        retained.append((np.arange(len(targets))[rows].copy(), received))

    receiver.visit_batches(values, targets, keep, batch_size=2)
    # A later action may reuse hierarchy workspaces, but previously delivered
    # chunks must remain valid and input coefficients must remain untouched.
    receiver.apply(-0.5j * values, targets[::-1])
    reconstructed = np.empty_like(expected)
    visits = np.zeros(len(targets), dtype=int)
    for rows, received in retained:
        reconstructed[rows] = asnumpy(received)
        visits[rows] += 1
    assert_allclose(visits, 1, rtol=0, atol=0)
    assert_allclose(reconstructed, expected, rtol=1e-9, atol=2e-11)
    assert_allclose(asnumpy(values), original, rtol=0, atol=0)

    # Isolate one emitter and exclude every leaf-near target. Strong exact-near
    # terms therefore cannot hide a broken far receiver or added degree shell.
    probe = np.zeros_like(original)
    probe[0] = original[0]
    reference = pairwise.apply(probe, far_targets)
    if backend == "cupy":
        probe = cupy.asarray(probe)
    actual = asnumpy(receiver.apply(probe, far_targets))
    added = np.array([index for _, degree, _, index in iter_modes(2) if degree == 2])
    full_error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    added_error = np.linalg.norm(actual[:, added] - reference[:, added]) / np.linalg.norm(
        reference[:, added]
    )
    # Accuracy is an ordinal hierarchy control. Qualify whole far blocks and
    # the added shell independently, rather than interpreting a Krylov rtol.
    assert full_error < 1e-3, (depth, backend, full_error)
    assert added_error < 1e-3, (depth, backend, added_error)


@pytest.mark.gpu
@pytest.mark.parametrize("accum_dtype", [np.complex64, np.complex128])
def test_single_precision_near_reception_matches_numpy_with_requested_accumulation(
    reception_hierarchy, cupy_runtime, accum_dtype
):
    cupy, _ = cupy_runtime
    coupling, _, _ = reception_hierarchy(2, 1.33, compute_dtype=np.complex64)
    rng = np.random.default_rng(19)
    values = (
        rng.normal(size=(len(coupling.positions), 6))
        + 1j * rng.normal(size=(len(coupling.positions), 6))
    ).astype(np.complex64)
    targets = np.array([0, 17, 34, 0])
    reference = MLFMMRegularReception(coupling, lmax_out=2, accum_dtype=accum_dtype).apply(
        values, targets
    )
    receiver = CuPyMLFMMRegularReception(coupling, lmax_out=2, accum_dtype=accum_dtype)
    actual = receiver.apply(cupy.asarray(values), targets)
    assert actual.dtype == np.dtype(accum_dtype)
    assert np.linalg.norm(asnumpy(actual) - reference) / np.linalg.norm(reference) < 2e-6
