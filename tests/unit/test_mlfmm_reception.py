"""Selected higher-order reception from native sampled MLFMM hierarchies."""

from dataclasses import replace
from functools import cache
from math import fsum
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyceles._optional import asnumpy
from pyceles.core.indexing import iter_modes, n_modes
from pyceles.core.operators.mlfmm import (
    MLFMMCouplingOperator,
    MLFMMOptions,
    prepare_mlfmm_coupling,
)
from pyceles.core.operators.mlfmm_cupy import (
    CuPyMLFMMHostCachePolicy,
    prepare_mlfmm_cupy_coupling,
)
from pyceles.core.operators.mlfmm_partition import leaf_near_distance_bound
from pyceles.core.operators.mlfmm_reception import MLFMMRegularReception
from pyceles.core.operators.mlfmm_reception_cupy import CuPyMLFMMRegularReception
from pyceles.core.operators.reception import PairwiseRegularReception
from pyceles.core.translation import RadialLUT, translation_block_rect


@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_near_radial_bound_covers_opposite_cube_corners_without_far_extent(scale):
    from pyceles.core.operators.mlfmm_partition import (
        MLFMMBox,
        MLFMMPartition,
    )

    # Two diagonally neighbouring cubes attain the full radius bound. A third,
    # separated cube must not enlarge the leaf-near radial table to the domain.
    coords = [(0, 0, 0), (1, 1, 1), (50, 0, 0)]
    leaves = tuple(
        MLFMMBox(
            id=i,
            level=8,
            grid_index=coord,
            center=2 * scale * np.asarray(coord),
            half_size=scale,
            particle_indices=np.array([i]),
            max_radius=0.0,
        )
        for i, coord in enumerate(coords)
    )
    partition = MLFMMPartition(
        root_center=np.full(3, 255 * scale),
        root_half_size=256 * scale,
        depth=8,
        leaves=leaves,
        leaf_near_pairs=((0, 0), (0, 1), (1, 1), (2, 2)),
    )
    bound = leaf_near_distance_bound(partition)
    opposite_corners = np.linalg.norm(np.full(3, 4 * scale))
    assert_allclose(bound, opposite_corners, rtol=4 * np.finfo(float).eps, atol=0)
    assert bound < np.linalg.norm(leaves[2].center - leaves[0].center)

    # Relative integer geometry is unchanged even if rounded absolute centres
    # cannot represent the leaf separation at a large origin.
    origin = np.full(3, 2.0**50)
    shifted = replace(
        partition,
        root_center=partition.root_center + origin,
        leaves=tuple(replace(leaf, center=leaf.center + origin) for leaf in leaves),
    )
    assert leaf_near_distance_bound(shifted) == bound

    # An isolated leaf or an axial neighbour must not force a corner-neighbour
    # bound. Preserve the existing circumscribed-cube support formula.
    isolated = replace(
        partition,
        leaves=(
            leaves[0],
            replace(leaves[1], grid_index=(2, 2, 2), center=np.full(3, 4 * scale)),
            leaves[2],
        ),
        leaf_near_pairs=((0, 0), (1, 1), (2, 2)),
    )
    assert_allclose(leaf_near_distance_bound(isolated), 2 * scale * np.sqrt(3))
    axial = replace(
        partition,
        leaves=(
            leaves[0],
            replace(leaves[1], grid_index=(1, 0, 0), center=np.array([2 * scale, 0, 0])),
            leaves[2],
        ),
    )
    assert_allclose(leaf_near_distance_bound(axial), 2 * scale * (1 + np.sqrt(3)))


@pytest.mark.parametrize("compute_dtype", [np.complex64, np.complex128])
def test_public_reception_prepares_radials_only_for_resolved_near_extent(
    sampled_mlfmm_positions, monkeypatch, compute_dtype
):
    import pyceles.core.operators.mlfmm_radial as radial_module
    import pyceles.core.operators.prepare as prepare_module

    positions = sampled_mlfmm_positions(3)
    constructions = []

    def record_radial_lut(*args, **kwargs):
        table = RadialLUT(*args, **kwargs)
        constructions.append(table)
        return table

    # Observe staging as well as retained tables: an eager full-domain LUT
    # can otherwise be discarded before the prepared receiver is inspected.
    monkeypatch.setattr(radial_module, "RadialLUT", record_radial_lut)
    receiver = prepare_module.prepare_mlfmm_reception(
        lmax_in=1,
        lmax_out=2,
        k=1.33 + 0.08j,
        positions=positions,
        circumscribing_radii=np.full(len(positions), 0.04),
        lut_dr=2 * np.pi / 8192,
        compute_dtype=compute_dtype,
        accum_dtype=np.complex128,
        backend="numpy",
        options=MLFMMOptions(
            max_leaf_particles=2,
            max_depth=3,
            accuracy_level=3,
            order_additive=4,
        ),
    )
    assert isinstance(receiver, MLFMMRegularReception)
    assert receiver.hierarchy.leaf_level == 3
    assert not constructions
    receiver.apply(np.ones((len(positions), 6)), np.arange(len(positions)))
    assert len(constructions) == 1
    assert constructions[0].max_degree == 3
    bound = leaf_near_distance_bound(receiver.hierarchy.partition)
    assert bound < np.linalg.norm(np.ptp(positions, axis=0))
    table = constructions[0]
    assert table.r_grid[-1] <= bound + 2 * table.dr
    assert table.dtype == np.dtype(np.complex128)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_selected_reception_certifies_only_active_near_pairs(backend):
    from pyceles.core.operators.prepare import prepare_mlfmm_reception

    positions = np.array([[0, 0, 0], [0.003, 0, 0], [0.9, 0.05, 0], [4.5, 0, 0], [10, 0, 0]])
    radii = np.full(len(positions), 0.0001)
    options = MLFMMOptions(max_leaf_particles=1, max_depth=2, accuracy_level=2)
    k, dr = 1.33, 0.01
    with pytest.raises(ValueError, match="MLFMM exact-near"):
        prepare_mlfmm_coupling(
            lmax=1,
            k=k,
            positions=positions,
            particle_circumscribing_radii=radii,
            radial_lut_dr=dr,
            options=options,
            dtype=np.complex64,
        )
    receiver = prepare_mlfmm_reception(
        lmax_in=1,
        lmax_out=2,
        k=k,
        positions=positions,
        circumscribing_radii=radii,
        lut_dr=dr,
        options=options,
        backend=backend,
        compute_dtype=np.complex64,
        accum_dtype=np.complex128,
    )
    values = np.zeros((len(positions), n_modes(1)), dtype=np.complex64)
    values[0, 0] = 1 + 1j
    assert np.isfinite(receiver.apply(values, np.array([4]))).all()
    assert "_near_radials" not in vars(receiver)

    expected = (
        translation_block_rect(
            2, 1, k, positions[2] - positions[0], radial_lut=RadialLUT(3, k, 1, dr)
        )
        @ values[0]
    )
    assert_allclose(receiver.apply(values, np.array([2]))[0], expected, rtol=2e-6, atol=1e-6)
    with pytest.raises(ValueError, match="exact-near reception"):
        receiver.apply(values, np.array([1]))
    values[0] = 0
    np.testing.assert_array_equal(receiver.apply(values, np.array([1])), 0)


@pytest.fixture(scope="module")
def reception_hierarchy(sampled_mlfmm_positions):
    @cache
    def build(depth, k, compute_dtype=np.complex128):
        positions = sampled_mlfmm_positions(depth)
        lut = RadialLUT(
            2, k, np.linalg.norm(np.ptp(positions, axis=0)), 2 * np.pi / 8192, dtype=compute_dtype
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
                order_additive=4,
            ),
            minimum_grid_order=2,
            dtype=compute_dtype,
        )
        assert isinstance(coupling, MLFMMCouplingOperator)
        assert coupling.resolved_plan.selected_depth == depth
        operators = coupling.hierarchy
        assert operators.leaf_groups
        assert operators.source_order == 1
        assert all(
            group.pair_deltas.shape == (*group.particle_indices.shape, 3)
            for group in operators.leaf_groups
        )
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


@pytest.mark.gpu
def test_reception_reuses_larger_radial_table_with_rectangular_kernel_stride(
    reception_hierarchy, cupy_runtime
):
    cupy, _ = cupy_runtime
    original, _, _ = reception_hierarchy(2, 1.33)
    lut = RadialLUT(
        6,
        original.k,
        leaf_near_distance_bound(original.resolved_plan.partition),
        original.radial_lut.dr,
    )
    receiver_options: dict[str, Any] = dict(
        lmax_out=2, compute_dtype=np.complex128, accum_dtype=np.complex128, radial_lut=lut
    )
    receiver = CuPyMLFMMRegularReception(original.hierarchy, **receiver_options)
    reduced = receiver._geometry.make_radial_lut()
    assert reduced.r_grid is lut.r_grid
    assert reduced.max_degree == 3
    assert receiver._near_radials[1].re_radial.size == len(lut.r_grid) * 4
    rng = np.random.default_rng(319)
    values = rng.normal(size=(len(original.positions), 6)) + 1j * rng.normal(
        size=(len(original.positions), 6)
    )
    targets = np.array([0, 8, 17, 0])
    reference = MLFMMRegularReception(original.hierarchy, **receiver_options).apply(values, targets)
    actual = asnumpy(receiver.apply(cupy.asarray(values), targets))
    assert_allclose(actual, reference, rtol=1e-9, atol=2e-11)


@pytest.mark.parametrize(
    "depth,backend,k",
    [
        (2, "numpy", 1.33),
        (3, "numpy", 1.33 + 0.08j),
        (4, "numpy", 1.33),
        pytest.param(2, "cupy", 1.33, marks=pytest.mark.gpu),
        pytest.param(3, "cupy", 1.33, marks=pytest.mark.gpu),
        pytest.param(3, "cupy", 1.33 + 0.08j, marks=pytest.mark.gpu),
        pytest.param(4, "cupy", 1.33, marks=pytest.mark.gpu),
    ],
)
def test_higher_reception_matches_original_action_and_pairwise_far_shell(
    reception_hierarchy, depth, backend, k, request
):
    coupling, pairwise, far_targets = reception_hierarchy(depth, k)
    rng = np.random.default_rng(48)
    values = rng.normal(size=(len(coupling.positions), 6)) + 1j * rng.normal(
        size=(len(coupling.positions), 6)
    )
    original = values.copy()
    receiver_options: dict[str, Any] = dict(
        lmax_out=2,
        compute_dtype=coupling.near_dtype,
        accum_dtype=np.complex128,
        radial_lut=coupling.radial_lut,
    )
    receiver: MLFMMRegularReception | CuPyMLFMMRegularReception
    if backend == "cupy":
        cupy, _ = request.getfixturevalue("cupy_runtime")
        receiver = CuPyMLFMMRegularReception(
            coupling.hierarchy,
            host_cache_policy=CuPyMLFMMHostCachePolicy(
                host_cache_retention="none",
                leaf_chunk_leaves=2,
            ),
            **receiver_options,
        )
        values = cupy.asarray(values)
        baseline = asnumpy(prepare_mlfmm_cupy_coupling(coupling).apply(values.reshape(-1))).reshape(
            -1, 6
        )
    else:
        receiver = MLFMMRegularReception(coupling.hierarchy, **receiver_options)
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
    receiver_options: dict[str, Any] = dict(
        lmax_out=2,
        compute_dtype=coupling.near_dtype,
        accum_dtype=accum_dtype,
        radial_lut=coupling.radial_lut,
    )
    reference = MLFMMRegularReception(coupling.hierarchy, **receiver_options).apply(values, targets)
    receiver = CuPyMLFMMRegularReception(coupling.hierarchy, **receiver_options)
    # GPU storage needs its own representable-radius guard; simply narrowing
    # the shared complex128 LUT during upload can overflow its leading rows.
    assert receiver._near_radials[0].dtype == np.dtype(np.complex64)
    strided = cupy.empty((len(values), 2 * values.shape[1]), dtype=cupy.complex64)[:, ::2]
    strided[...] = cupy.asarray(values)
    actual = receiver.apply(strided, targets)
    assert actual.dtype == np.dtype(accum_dtype)
    assert np.linalg.norm(asnumpy(actual) - reference) / np.linalg.norm(reference) < 2e-6


@pytest.mark.gpu
def test_fused_near_reception_spans_multiple_input_modes_per_lane(
    sampled_mlfmm_positions, cupy_runtime
):
    from pyceles.core.operators.prepare import prepare_mlfmm_reception

    cupy, _ = cupy_runtime
    positions = sampled_mlfmm_positions(2)
    k = 1.33 + 0.04j
    receiver = prepare_mlfmm_reception(
        lmax_in=4,
        lmax_out=3,
        k=k,
        positions=positions,
        circumscribing_radii=np.full(len(positions), 0.04),
        lut_dr=2 * np.pi / 8192,
        compute_dtype=np.complex128,
        accum_dtype=np.complex128,
        backend="cupy",
        options=MLFMMOptions(max_leaf_particles=2, max_depth=2),
    )
    assert isinstance(receiver, CuPyMLFMMRegularReception)
    source = 1 + np.argmin(np.linalg.norm(positions[1:] - positions[0], axis=1))
    delta = positions[0] - positions[source]
    domain, tables = receiver._near_radials
    distance = float(np.linalg.norm(delta))
    domain.validate(distance, distance)
    modes = np.arange(n_modes(4), dtype=np.float64)
    states = np.cos(modes) + 1j * np.sin(modes)
    values = cupy.zeros((len(positions), n_modes(4), 1), dtype=cupy.complex128)
    values[source, :, 0] = cupy.asarray(states)
    deltas = np.array([delta, [0, 0, distance], [1e-8, -2e-8, -distance]])
    actual = receiver._near_pair_contributions(deltas, np.full(len(deltas), source), values, tables)
    lut = receiver._geometry.make_radial_lut()
    expected = [translation_block_rect(3, 4, k, d, radial_lut=lut) @ states for d in deltas]
    assert_allclose(asnumpy(actual), expected, rtol=2e-12, atol=2e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype,exponent", [(np.complex64, 30), (np.complex128, 60)])
def test_near_segment_accumulation_is_independent_of_preceding_query(cupy_runtime, dtype, exponent):
    """A huge preceding sum must not erase a small neighbouring segment."""
    from pyceles.core.operators.mlfmm_reception_cupy import _accumulate_near_pair_segments_kernel

    cupy, _ = cupy_runtime
    large = float(2**exponent)
    terms = np.asarray(
        [[large + 1j * large, -large + 1j * large], [1 + 2j, 3 - 4j], [2 - 1j, -1 + 2j]],
        dtype=dtype,
    )
    expected = np.asarray([terms[0], [3 + 1j, 2 - 2j], [0, 0]], dtype=dtype)
    kernel = _accumulate_near_pair_segments_kernel()
    for batches in (
        ((terms, [0, 1], [0, 1, 3]),),
        ((terms[:2], [0, 1], [0, 1, 2]), (terms[2:], [1], [0, 1])),
    ):
        out = cupy.zeros((3, 2), dtype=dtype)
        for contributions, rows, offsets in batches:
            kernel(
                cupy.asarray(contributions),
                cupy.asarray(rows, dtype=cupy.int32),
                cupy.asarray(offsets, dtype=cupy.int32),
                np.int32(2),
                out,
                size=len(rows) * 2,
            )
        np.testing.assert_array_equal(asnumpy(out), expected)


@pytest.mark.gpu
def test_fused_near_segment_reduction_matches_accurate_pair_sum(
    reception_hierarchy, cupy_runtime, monkeypatch
):
    """Isolate reduction error from per-pair translation evaluation."""
    cupy, _ = cupy_runtime
    coupling, _, _ = reception_hierarchy(2, 1.33 + 0.04j)
    positions = coupling.positions
    receiver = CuPyMLFMMRegularReception(
        coupling.hierarchy,
        lmax_out=2,
        compute_dtype=np.complex128,
        accum_dtype=np.complex128,
        radial_lut=coupling.radial_lut,
    )
    geometry = receiver._geometry
    rng = np.random.default_rng(746)
    shape = (len(positions), n_modes(receiver.lmax_in), 1)
    host_values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    active = np.ones(len(positions), dtype=bool)
    active[3] = False
    host_values[~active] = 0
    values = cupy.asarray(host_values)
    owners = np.asarray([0, 1, 0, len(positions) - 1], dtype=np.intp)
    _, tables = receiver._near_radials
    expected = np.zeros((len(owners), n_modes(2)), dtype=np.complex128)
    allowance = np.zeros(expected.shape, dtype=float)
    pair_counts = np.zeros(len(owners), dtype=int)
    eps = np.finfo(float).eps
    particle_ids = np.arange(len(positions))
    for row, owner in enumerate(owners):
        leaf = geometry.particle_leaf[owner]
        # Enumerate independently of the batched near-pair iterator.
        neighbors = {
            second if first == leaf else first
            for first, second in geometry.partition.leaf_near_pairs
            if first == leaf or second == leaf
        }
        sources = np.flatnonzero(
            active & (particle_ids != owner) & np.isin(geometry.particle_leaf, list(neighbors))
        )
        pair_counts[row] = len(sources)
        if not len(sources):
            continue
        terms = asnumpy(
            receiver._near_pair_contributions(
                positions[owner] - positions[sources], sources, values, tables
            )
        )
        for mode, column in enumerate(terms.T):
            expected[row, mode] = complex(fsum(column.real), fsum(column.imag))
        # Scale the roundoff allowance by the absolute sum of the pair terms.
        # The independent block oracle above covers their modal contraction.
        allowance[row] = 8 * eps * (len(sources) + 1) * np.sum(np.abs(terms), axis=0)

    assert pair_counts.max() > 3
    original_pairs = receiver._near_pairs

    def tiled_pairs(owners, _pair_cap, active):
        return original_pairs(owners, cap, active)

    monkeypatch.setattr(receiver, "_near_pairs", tiled_pairs)
    results = []
    expected_pairs = [
        (row, int(source))
        for row, owner in enumerate(owners)
        for leaf in geometry.near_leaves[geometry.particle_leaf[owner]]
        for source in geometry.partition.leaves[leaf].particle_indices
        if source != owner and active[source]
    ]
    for cap in (1, 3, int(pair_counts.sum())):
        pairs: list[tuple[int, int]] = []
        for rows, offsets, sources in original_pairs(owners, cap, active):
            assert rows.dtype == offsets.dtype == np.dtype(np.int32)
            assert np.all(np.diff(rows) > 0)
            assert offsets[0] == 0 and offsets[-1] == len(sources) <= cap
            assert np.all(np.diff(offsets) > 0)
            pairs.extend(
                zip(np.repeat(rows, np.diff(offsets)).tolist(), sources.tolist(), strict=True)
            )
        assert pairs == expected_pairs
        actual = asnumpy(receiver._receive_near(values, owners, active))
        assert np.all(np.abs(actual - expected) <= allowance), cap
        results.append(actual)
    for actual in results[1:]:
        np.testing.assert_array_equal(actual, results[0])


def test_receiving_radial_storage_reuses_grid_and_resamples_only_for_higher_degree(
    reception_hierarchy, monkeypatch
):
    import pyceles.core.translation as translation
    from pyceles.core.operators.mlfmm_reception import _MLFMMReceptionGeometry

    coupling, _, _ = reception_hierarchy(2, 1.33, compute_dtype=np.complex64)
    base = coupling.radial_lut
    original = translation.sph_hankel1
    calls: list[None] = []

    def record(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(translation, "sph_hankel1", record)
    same_order = _MLFMMReceptionGeometry(
        coupling.hierarchy, lmax_out=coupling.lmax, lut_dr=0, radial_lut=base
    ).make_radial_lut()
    assert not calls
    assert same_order.r_grid is base.r_grid
    assert same_order is base
    extended = _MLFMMReceptionGeometry(
        coupling.hierarchy, lmax_out=coupling.lmax + 1, lut_dr=0, radial_lut=base
    ).make_radial_lut()
    assert len(calls) == 1
    assert extended.r_grid is base.r_grid
    assert extended.max_degree == 2 * coupling.lmax + 1
    assert np.all(np.isfinite(extended.h))
