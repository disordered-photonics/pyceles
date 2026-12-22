"""Native direct angular boundaries, independent physical oracles and layouts."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from pyceles.core.indexing import iter_modes, n_modes
from pyceles.core.operators.mlfmm_directional import (
    box_outgoing_to_directional,
    emit_particle_directions,
    receive_particle_directions,
    sampled_particle_basis,
    structured_directional_transforms,
)
from pyceles.core.translation import translate_coefficients

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("k", [1.3, 1.3 + 0.08j])
def test_direct_emission_matches_independent_regular_recenter(k):
    degree, reference_degree, grid_order = 3, 18, 24
    grid, basis = sampled_particle_basis(degree, grid_order)
    reference_basis = structured_directional_transforms(reference_degree, grid_order=grid_order)
    rng = np.random.default_rng(614)
    coeffs = rng.normal(size=(3, n_modes(degree), 2)) + 1j * rng.normal(
        size=(3, n_modes(degree), 2)
    )
    deltas = np.array([[0, 0, 0], [0.2, -0.3, 0.1], [-0.3, 0.3, -0.3]])
    translated = np.zeros((n_modes(reference_degree), 2), np.complex128)
    for particle in range(len(deltas)):
        for rhs in range(2):
            translated[:, rhs] += translate_coefficients(
                coeffs[particle, :, rhs],
                lmax_in=degree,
                lmax_out=reference_degree,
                k=k,
                displacement=deltas[particle],
                family="interior",
            )
    expected = np.stack(
        [
            np.stack(box_outgoing_to_directional(reference_basis, translated[:, rhs]))
            for rhs in range(2)
        ],
        axis=-1,
    )
    actual = emit_particle_directions(coeffs, deltas, basis, grid.directions, k=k)
    # At |k delta| < 0.7, reference degree 18 leaves a negligible Bessel tail.
    # This tolerance covers double-precision angular/translation contractions.
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 4096 * np.finfo(float).eps


@pytest.mark.parametrize("orders", [(1, 3), (3, 1), (3, 3), (9, 9)])
@pytest.mark.parametrize("k", [1.3, 1.3 + 0.08j])
def test_physical_direct_reception_matches_rectangular_regular_translation(orders, k):
    source_degree, target_degree = orders
    grid, source_basis = sampled_particle_basis(source_degree, 20)
    _, target_basis = sampled_particle_basis(target_degree, 20)
    rng = np.random.default_rng(315)
    coeffs = rng.normal(size=(n_modes(source_degree), 2)) + 1j * rng.normal(
        size=(n_modes(source_degree), 2)
    )
    # The incoming representation of a regular field contains quadrature
    # weights; the receiver itself must not insert them for a second time.
    incoming = (np.einsum("cdm,mr->cdr", source_basis, coeffs) * grid.weights[None, :, None])[None]
    deltas = np.array([[0, 0, 0], [0.3, -0.2, 0.4], [0.3, -0.2, 0.4]])
    actual = receive_particle_directions(
        incoming,
        deltas,
        np.zeros(3, dtype=int),
        target_basis,
        grid.directions,
        k=np.conj(k),
    )
    expected = np.empty_like(actual)
    for query, delta in enumerate(deltas):
        for rhs in range(2):
            expected[query, :, rhs] = translate_coefficients(
                coeffs[:, rhs],
                lmax_in=source_degree,
                lmax_out=target_degree,
                k=k,
                displacement=-delta,
                family="interior",
            )
    np.testing.assert_allclose(
        actual, expected, rtol=4096 * np.finfo(float).eps, atol=4096 * np.finfo(float).eps
    )


def test_boundary_algebraic_adjoint_is_distinct_from_physical_reception():
    grid, basis = sampled_particle_basis(2, 9)
    rng = np.random.default_rng(823)
    deltas = np.array([[0.3, -0.2, 0.1], [-0.1, 0.4, -0.2]])
    source = rng.normal(size=(2, n_modes(2), 3)) + 1j * rng.normal(size=(2, n_modes(2), 3))
    incoming = rng.normal(size=(1, 2, len(grid.directions), 3)) + 1j * rng.normal(
        size=(1, 2, len(grid.directions), 3)
    )
    k = 1.3 + 0.08j
    emitted = emit_particle_directions(source, deltas, basis, grid.directions, k=k)
    adjoint = receive_particle_directions(
        incoming, deltas, np.zeros(2, int), basis, grid.directions, k=k
    )
    physical = receive_particle_directions(
        incoming, deltas, np.zeros(2, int), basis, grid.directions, k=k.conjugate()
    )
    np.testing.assert_allclose(
        np.vdot(emitted, incoming[0]), np.vdot(source, adjoint), rtol=2e-13, atol=2e-13
    )
    assert np.linalg.norm(adjoint - physical) > 1e-4 * np.linalg.norm(adjoint)


@pytest.fixture
def direct_hierarchy(sampled_mlfmm_positions):
    from pyceles.core.operators.mlfmm import (
        MLFMMCouplingOperator,
        MLFMMOptions,
        prepare_mlfmm_coupling,
    )
    from pyceles.core.translation import RadialLUT

    def build(depth, k, *, source_degree=1, target_degree=2):
        positions = sampled_mlfmm_positions(depth)
        lut = RadialLUT(
            2 * source_degree, k, np.linalg.norm(np.ptp(positions, axis=0)), 2 * np.pi / 8192
        )
        host = prepare_mlfmm_coupling(
            lmax=source_degree,
            k=k,
            positions=positions,
            particle_circumscribing_radii=np.full(len(positions), 0.04),
            radial_lut=lut,
            options=MLFMMOptions(
                max_leaf_particles=2, max_depth=depth, accuracy_level=3, order_additive=4
            ),
            minimum_grid_order=target_degree,
            dtype=np.complex128,
        )
        assert isinstance(host, MLFMMCouplingOperator)
        assert host.resolved_plan.selected_depth == depth
        return host

    return build


@pytest.mark.parametrize("depth", [2, 3])
def test_native_preparation_builds_only_particle_degree_patterns(
    direct_hierarchy, monkeypatch, depth
):
    from pyceles.core.operators import mlfmm_directional

    source_degree = 3
    # Guard the canonical constructors beneath any imported front-end alias.
    # Both dense and structured box-modal preparation must remain absent.
    for name in ("_cached_structured_directional_transforms", "_cached_directional_transforms"):
        original = getattr(mlfmm_directional, name)

        def particle_patterns(order, *args, _original=original, **kwargs):
            assert order == source_degree, "A direct hierarchy must not build box-modal transforms"
            return _original(order, *args, **kwargs)

        monkeypatch.setattr(mlfmm_directional, name, particle_patterns)
    host = direct_hierarchy(depth, 1.3, source_degree=source_degree, target_degree=4)
    stage = host.hierarchy
    assert stage is not None
    grid = stage.leaf_grid
    assert stage.particle_basis.shape == (2, len(grid.directions), n_modes(source_degree))
    # Raising receiving support affects the grid, not the physical source basis.
    assert stage.source_order == source_degree
    assert grid.order >= 4


@pytest.mark.parametrize("depth", [2, 3])
def test_native_leaf_boundaries_fill_every_row_from_particle_patterns(
    direct_hierarchy, monkeypatch, depth
):
    from pyceles.core.operators import mlfmm

    k = 1.3 + 0.08j
    host = direct_hierarchy(depth, k)
    stage = host.hierarchy
    assert stage is not None
    grid = stage.leaf_grid
    rng = np.random.default_rng(763)
    storage = rng.normal(size=(len(host.positions), n_modes(host.lmax), 6)) + 1j * rng.normal(
        size=(len(host.positions), n_modes(host.lmax), 6)
    )
    before = storage.copy()
    storage.setflags(write=False)
    values = storage[..., ::2]
    shape = (len(stage.partition.leaves), 2, len(grid.directions), values.shape[-1])
    incoming = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    incoming_before = incoming.copy()
    incoming.setflags(write=False)
    expected_emission = np.zeros(shape, dtype=np.complex128)
    expected_reception = np.empty(values.shape, dtype=np.complex128)
    for leaf in stage.partition.leaves:
        for particle in leaf.particle_indices:
            delta = leaf.center - host.positions[particle]
            phase = np.exp(1j * k * (grid.directions @ delta))
            radiation = (stage.particle_basis * phase[None, :, None]).reshape(
                -1, n_modes(host.lmax)
            )
            expected_emission[leaf.id] += (radiation @ values[particle]).reshape(shape[1:])
            expected_reception[particle] = radiation.conj().T @ incoming[leaf.id].reshape(
                -1, values.shape[-1]
            )

    allocate = np.empty

    def poisoned_empty(*args, **kwargs):
        result = allocate(*args, **kwargs)
        if np.issubdtype(result.dtype, np.complexfloating):
            result.fill(np.nan)
        return result

    # Missing a row must remain visible when native boundaries skip zero fills.
    monkeypatch.setattr(mlfmm.np, "empty", poisoned_empty)
    emitted = mlfmm._aggregate_leaf_directions(k=k, x=values, operators=stage)
    received = mlfmm._receive_leaf_directions(k=k, incoming=incoming, operators=stage)
    np.testing.assert_allclose(emitted, expected_emission, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(received, expected_reception, rtol=2e-12, atol=2e-12)
    np.testing.assert_array_equal(storage, before)
    np.testing.assert_array_equal(incoming, incoming_before)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("k", [1.3, 1.3 + 0.08j])
def test_native_direct_operator_has_its_exact_adjoint(direct_hierarchy, request, backend, depth, k):
    from pyceles._optional import asnumpy
    from pyceles.core.operators.mlfmm_cupy import (
        CuPyMLFMMHostCachePolicy,
        prepare_mlfmm_cupy_coupling,
    )

    host = direct_hierarchy(depth, k)
    if backend == "cupy":
        xp, _ = request.getfixturevalue("cupy_runtime")
        operator = prepare_mlfmm_cupy_coupling(
            host,
            host_cache_policy=CuPyMLFMMHostCachePolicy(
                host_cache_retention="none", leaf_chunk_leaves=2
            ),
        )
    else:
        xp, operator = np, host
    rng = np.random.default_rng(941)
    shape = (len(host.positions) * n_modes(1), 6)
    source_storage = xp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    probe_storage = xp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    source, probe = source_storage[:, ::2], probe_storage[:, ::2]
    before_source, before_probe = source_storage.copy(), probe_storage.copy()
    forward = operator.apply(source)
    reverse = operator.apply_adjoint(probe)
    scale = xp.linalg.norm(forward) * xp.linalg.norm(probe)
    defect = xp.abs(xp.vdot(forward, probe) - xp.vdot(source, reverse)) / scale
    assert float(defect) < 2e-11
    xp.testing.assert_array_equal(source_storage, before_source)
    xp.testing.assert_array_equal(probe_storage, before_probe)
    if backend == "cupy":
        # A self-consistent GPU adjoint can share a wrong forward convention.
        # Compare both complete actions to the canonical native NumPy path.
        for actual, expected in (
            (asnumpy(forward), host.apply(asnumpy(source))),
            (asnumpy(reverse), host.apply_adjoint(asnumpy(probe))),
        ):
            assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 2e-11


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("depth", [2, 3])
def test_native_receiver_rejects_unsupported_output_before_traversal(
    direct_hierarchy, backend, depth
):
    from pyceles.core.operators.mlfmm_reception import MLFMMRegularReception
    from pyceles.core.operators.mlfmm_reception_cupy import CuPyMLFMMRegularReception

    host = direct_hierarchy(depth, 1.3)
    stage = host.hierarchy
    assert stage is not None
    grid = stage.leaf_grid
    receiver_type: Any = CuPyMLFMMRegularReception if backend == "cupy" else MLFMMRegularReception
    with pytest.raises(ValueError, match="angular grid"):
        receiver_type(
            host.hierarchy,
            lmax_out=grid.order + 1,
            compute_dtype=host.near_dtype,
            accum_dtype=np.complex128,
        )


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_native_added_degree_far_shell_preserves_qualified_direct_accuracy(
    direct_hierarchy, request, backend
):
    from pyceles._optional import asnumpy
    from pyceles.core.operators.mlfmm_reception import MLFMMRegularReception
    from pyceles.core.operators.mlfmm_reception_cupy import CuPyMLFMMRegularReception
    from pyceles.core.operators.reception import PairwiseRegularReception

    k = 1.3 + 0.08j
    host = direct_hierarchy(3, k)
    partition = host.hierarchy.partition
    owners = np.empty(len(host.positions), dtype=np.intp)
    for leaf in partition.leaves:
        owners[leaf.particle_indices] = leaf.id
    source_leaf = owners[0]
    near = {source_leaf}
    for first, second in partition.leaf_near_pairs:
        if first == source_leaf:
            near.add(second)
        if second == source_leaf:
            near.add(first)
    far = np.flatnonzero(~np.isin(owners, tuple(near)))
    assert len(far) >= 3
    targets = far[[0, len(far) // 2, -1, 0]]
    # Keep the qualified research vector and the stronger added-shell bound.
    rng = np.random.default_rng(581)
    values = rng.normal(size=(len(host.positions), 6)) + 1j * rng.normal(
        size=(len(host.positions), 6)
    )
    values[1:] = 0
    reference = PairwiseRegularReception(
        host.positions,
        lmax_in=1,
        lmax_out=2,
        k=k,
        lut_dr=host.radial_lut.dr,
        compute_dtype=np.complex128,
        accum_dtype=np.complex128,
    ).apply(values, targets)
    receiver: Any
    if backend == "cupy":
        cp, _ = request.getfixturevalue("cupy_runtime")
        receiver = CuPyMLFMMRegularReception(
            host.hierarchy,
            lmax_out=2,
            compute_dtype=host.near_dtype,
            accum_dtype=np.complex128,
            radial_lut=host.radial_lut,
        )
        values = cp.asarray(values)
    else:
        receiver = MLFMMRegularReception(
            host.hierarchy,
            lmax_out=2,
            compute_dtype=host.near_dtype,
            accum_dtype=np.complex128,
            radial_lut=host.radial_lut,
        )
    actual = asnumpy(receiver.apply(values, targets))
    added = [index for _, degree, _, index in iter_modes(2) if degree == 2]
    error = np.linalg.norm(actual[:, added] - reference[:, added]) / np.linalg.norm(
        reference[:, added]
    )
    assert error < 2e-6


@pytest.mark.gpu
@pytest.mark.parametrize("depth", [2, 3])
def test_native_leaf_chunk_budget_preserves_forward_and_adjoint(
    direct_hierarchy, cupy_runtime, depth
):
    from pyceles.core.operators.mlfmm_cupy import (
        CuPyMLFMMHostCachePolicy,
        prepare_mlfmm_cupy_coupling,
    )

    cp, _ = cupy_runtime
    host = direct_hierarchy(depth, 1.3 + 0.08j)
    operator = prepare_mlfmm_cupy_coupling(
        host,
        host_cache_policy=CuPyMLFMMHostCachePolicy(
            host_cache_retention="none", leaf_chunk_leaves=2
        ),
    )
    rng = np.random.default_rng(42)
    count = len(host.positions) * n_modes(1)
    values = cp.asarray(rng.normal(size=count) + 1j * rng.normal(size=count))
    expected = operator.apply(values)
    expected_adjoint = operator.apply_adjoint(values)
    budget = 1 if depth == 2 else 128 * 1024
    operator.host_cache_policy = replace(
        operator.host_cache_policy, streamed_far_chunk_bytes_budget=budget
    )
    actual = operator.apply(values)
    actual_adjoint = operator.apply_adjoint(values)
    for candidate, reference in ((actual, expected), (actual_adjoint, expected_adjoint)):
        assert float(cp.linalg.norm(candidate - reference) / cp.linalg.norm(reference)) < 2e-11
    streaming = operator.memory_diagnostics()["sampled_streaming"]
    assert isinstance(streaming, dict)
    assert streaming["resolved_streamed_far_chunk_bytes_budget"] <= budget
    if depth == 2:
        assert operator.prepared_data.hierarchy.levels[depth].n_boxes > 1
        assert streaming["resolved_streamed_far_chunk_box_cap"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("dtype", "degree", "nrhs"),
    [
        (np.complex64, 1, 1),  # width 4, padded final lane
        (np.complex128, 2, 1),  # width 8, exact tile
        (np.complex64, 1, 3),  # width 16, padded final lanes
        (np.complex128, 3, 3),  # width 32, multiple tiles per particle
    ],
)
@pytest.mark.parametrize("k", [1.3, 1.3 + 0.08j])
def test_native_kernels_preserve_strided_rhs_and_add_into_strided_output(
    cupy_runtime, dtype, degree, nrhs, k
):
    from pyceles.core.operators import mlfmm_leaf_cupy

    cp, _ = cupy_runtime
    rng = np.random.default_rng(510)
    grid, basis = sampled_particle_basis(degree, 9)
    particles = np.array([1, 4, 0], dtype=np.int32)
    deltas = np.array([[0.2, -0.3, 0.1], [0, 0, 0], [-0.3, 0.3, -0.3]])
    states_host = (
        rng.normal(size=(5, n_modes(degree), 2 * nrhs))
        + 1j * rng.normal(size=(5, n_modes(degree), 2 * nrhs))
    ).astype(dtype)
    states = cp.asarray(states_host)[..., ::2]
    emitted_storage = cp.full((1, 2, len(grid.directions), 2 * nrhs), 7, cp.complex128)
    emitted = emitted_storage[..., ::2]
    rows = cp.zeros(1, cp.int32)
    common = dict(
        group_rows=rows,
        indices=cp.asarray(particles[None]),
        deltas=cp.asarray(deltas),
        occupancy=len(particles),
        basis=cp.asarray(basis),
        directions=cp.asarray(grid.directions),
        k=k,
        cupy=cp,
    )
    mlfmm_leaf_cupy.emit_particle_directions(states, target_rows=rows, out=emitted, **common)
    expected = emit_particle_directions(
        states_host[particles, :, ::2], deltas, basis, grid.directions, k=k
    )
    cp.testing.assert_allclose(emitted[0], cp.asarray(expected), rtol=2e-12, atol=2e-12)
    cp.testing.assert_array_equal(emitted_storage[..., 1::2], 7)
    channels_host = rng.normal(size=(1, 2, len(grid.directions), 2 * nrhs)) + 1j * rng.normal(
        size=(1, 2, len(grid.directions), 2 * nrhs)
    )
    channels = cp.asarray(channels_host)[..., ::2]
    output = cp.ones((5, n_modes(degree), 2 * nrhs), cp.complex128)
    mlfmm_leaf_cupy.receive_particle_directions(
        channels, incoming_rows=rows, out=output[..., ::2], **common
    )
    received = receive_particle_directions(
        channels_host[..., ::2],
        deltas,
        np.zeros(len(particles), int),
        basis,
        grid.directions,
        k=k,
    )
    cp.testing.assert_allclose(
        output[particles, :, ::2], 1 + cp.asarray(received), rtol=2e-12, atol=2e-12
    )
    cp.testing.assert_array_equal(output[..., 1::2], 1)
    cp.testing.assert_array_equal(output[[2, 3]], 1)
    cp.testing.assert_array_equal(states, cp.asarray(states_host[..., ::2]))


@pytest.mark.gpu
def test_circular_emission_widens_before_combining_polarizations(cupy_runtime):
    from pyceles.core.operators import mlfmm_leaf_cupy

    cp, _ = cupy_runtime
    grid, basis = sampled_particle_basis(1, 3)
    # Both the sum beyond float32 range and the weak difference matter.
    large = np.finfo(np.float32).max
    small = np.nextafter(large, np.float32(0))
    x = np.zeros((1, 6, 2), dtype=np.complex64)
    x[0, 0] = large
    x[0, 3] = [small, -small]
    out = cp.empty((1, 2, len(grid.directions), 2), dtype=cp.complex128)
    rows = cp.zeros(1, cp.int32)
    mlfmm_leaf_cupy.emit_particle_directions(
        cp.asarray(x),
        group_rows=rows,
        target_rows=rows,
        indices=rows[:, None],
        deltas=cp.zeros((1, 3)),
        occupancy=1,
        basis=cp.asarray(basis),
        directions=cp.asarray(grid.directions),
        k=1,
        cupy=cp,
        out=out,
    )
    a, b = float(large), float(small)
    expected = basis[:, :, :1] * np.array([[a + b, a - b], [a - b, a + b]])[:, None, :]
    np.testing.assert_allclose(cp.asnumpy(out[0]), expected, rtol=2e-15, atol=0)


@pytest.mark.gpu
def test_leaf_reuse_is_budgeted_and_scoped_to_one_forward_action(
    direct_hierarchy, cupy_runtime, monkeypatch
):
    from pyceles.core.operators import mlfmm_cupy as runtime

    cp, _ = cupy_runtime
    host = direct_hierarchy(3, 1.3 + 0.08j)
    operator = runtime.prepare_mlfmm_cupy_coupling(
        host, host_cache_policy=runtime.CuPyMLFMMHostCachePolicy(collect_stream_stats=True)
    )
    hierarchy = operator.prepared_data.hierarchy
    leaf = hierarchy.levels[hierarchy.leaf_level]
    sizes = {i: runtime._level_directional_bytes(v, 2) for i, v in hierarchy.levels.items()}
    payload = sizes[hierarchy.leaf_level]
    rng = np.random.default_rng(42)
    shape = (len(host.positions) * n_modes(1), 2)
    x = cp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    emissions = []
    emit = runtime._emit_selected_leaves

    def record(*args, **kwargs):
        emissions.append(kwargs["selected_leaf_ids"].size)
        return emit(*args, **kwargs)

    monkeypatch.setattr(runtime, "_emit_selected_leaves", record)
    y = operator.apply(x)
    plan = operator._last_stream_memory_plan
    assert plan is not None
    assert plan.leaf_outgoing_bytes == payload
    assert plan.resident_level == hierarchy.leaf_level
    assert plan.frontier_reuse_bytes == 0
    # All incoming levels fit together. The leaf cache is charged to the source.
    forward_stats = operator._last_stream_stats
    assert forward_stats is not None
    assert forward_stats["frontier_budget_peak_bytes"] == sum(sizes.values())
    assert (
        payload + plan.source_outgoing_bytes_budget + plan.frontier_bytes_budget
        <= plan.stream_transient_budget_bytes
    )
    # Exact power-of-two scales change each RHS without moving the input
    # or rotating real and imaginary products in the directional contractions.
    scales = cp.asarray([-2, 0.5], dtype=x.dtype)
    x *= scales
    updated = operator.apply(x)
    cp.testing.assert_allclose(updated, y * scales, rtol=2e-11, atol=2e-11)
    assert emissions == [leaf.n_boxes, leaf.n_boxes]
    probe = cp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    reverse = operator.apply_adjoint(probe)
    # Reverse traversal holds only one active level at a time.
    reverse_stats = operator._last_stream_stats
    assert reverse_stats is not None
    assert reverse_stats["frontier_budget_peak_bytes"] == max(
        sizes[i] for i, level in hierarchy.levels.items() if level.far_offset_batches
    )
    lhs = cp.sum(updated.conj() * probe, axis=0)
    rhs = cp.sum(x.conj() * reverse, axis=0)
    scale = cp.linalg.norm(updated, axis=0) * cp.linalg.norm(probe, axis=0)
    assert bool(cp.all(cp.abs(lhs - rhs) <= 2e-11 * scale))
    assert operator._last_stream_memory_plan is not None
    assert operator._last_stream_memory_plan.leaf_outgoing_bytes == 0
    assert operator._last_stream_memory_plan.resident_level is None
    assert operator._last_stream_memory_plan.frontier_reuse_bytes == 0

    # Disable only reuse, keeping the allocator policy and source budget.
    resolve = runtime._resolve_sampled_stream_plan

    def without_reuse(*args, **kwargs):
        kwargs["reuse_outgoing"] = False
        return resolve(*args, **kwargs)

    monkeypatch.setattr(runtime, "_resolve_sampled_stream_plan", without_reuse)
    cp.testing.assert_allclose(operator.apply(x), updated, rtol=2e-11, atol=2e-11)
    assert operator._last_stream_memory_plan is not None
    assert operator._last_stream_memory_plan.leaf_outgoing_bytes == 0
    assert operator._last_stream_memory_plan.resident_level is None
    assert operator._last_stream_memory_plan.frontier_reuse_bytes == 0


@pytest.mark.gpu
@pytest.mark.parametrize("k", [1.3, 1.3 + 0.08j])
def test_intermediate_outgoing_released_before_descending(
    direct_hierarchy, cupy_runtime, monkeypatch, k
):
    from pyceles.core.operators import mlfmm_cupy as runtime

    cp, _ = cupy_runtime
    host = direct_hierarchy(4, k)
    operator = runtime.prepare_mlfmm_cupy_coupling(host)
    h = operator.prepared_data.hierarchy
    level = h.leaf_level - 1
    shape = (len(host.positions), n_modes(1), 2)
    rng = np.random.default_rng(42)
    x = cp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    x[:, :, 1] *= 1e-6
    size = runtime._level_directional_bytes(h.levels[level], 2)
    ancestors = runtime._level_directional_bytes(h.levels[level - 1], 2)
    options = dict(
        leaf_chunk_leaves=None,
        streamed_far_chunk_bytes_budget=sum(
            runtime._level_chunk_bytes_per_box(level=v, nrhs=2) for v in h.levels.values()
        ),
        streamed_far_frontier_bytes_budget=2 * (size + ancestors),
        workspace=None,
        cupy=cp,
    )
    reference = runtime._apply_sampled_far(h, x, stream_stats=None, **options)
    visit = runtime._apply_same_level_far_streamed_chunk_group
    observed = []

    def check_lifetime(**kwargs):
        depth = kwargs["level_idx"]
        cache = kwargs["cached_outgoing"]
        assert (level in cache) == (depth <= level)
        observed.append(depth)
        return visit(**kwargs)

    monkeypatch.setattr(runtime, "_apply_same_level_far_streamed_chunk_group", check_lifetime)
    stats: dict[str, Any] = {}
    actual = runtime._apply_sampled_far(h, x, resident_level=level, stream_stats=stats, **options)
    assert observed.count(level) == 1
    assert h.leaf_level in observed
    assert stats["frontier_budget_peak_bytes"] <= options["streamed_far_frontier_bytes_budget"]
    assert stats["frontier_budget_peak_bytes"] >= 2 * size + ancestors
    assert stats["work_sizes_by_level"][str(level)]["outgoing_build_boxes_level_cache"]["sum"] == (
        h.levels[level].n_boxes
    )
    error = cp.linalg.norm((actual - reference).reshape(-1, 2), axis=0)
    assert bool(cp.all(error <= 2e-11 * cp.linalg.norm(reference.reshape(-1, 2), axis=0)))


@pytest.mark.gpu
def test_forward_descendant_reservation_preserves_native_action_and_adjoint(
    direct_hierarchy, cupy_runtime, monkeypatch
):
    from pyceles.core.operators import mlfmm_cupy as runtime

    cp, _ = cupy_runtime
    host = direct_hierarchy(4, 1.3 + 0.08j)
    operator = runtime.prepare_mlfmm_cupy_coupling(host)
    multi = operator.prepared_data.hierarchy
    assert multi is not None
    # Force a budget near the sum of incoming ancestor states. The source
    # budget remains sufficiently large for the small reference hierarchy.
    budget = sum(
        level.n_boxes * runtime._level_group_bytes_per_box(level=level, nrhs=2)
        for level in multi.levels.values()
        if level.level < multi.leaf_level
    ) + runtime._level_group_bytes_per_box(level=multi.levels[multi.leaf_level], nrhs=2)
    rng = np.random.default_rng(20261209)
    n = len(host.positions) * n_modes(1)
    x = cp.asarray(rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2)))
    y = cp.asarray(rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2)))
    original_plan = runtime._resolve_sampled_stream_plan

    def limited_plan(*args, **kwargs):
        # Isolate frontier scheduling. A synthetic budget must not retain an
        # outgoing reservation chosen against the original frontier capacity.
        kwargs["reuse_outgoing"] = False
        snapshot, plan, chunk, frontier = original_plan(*args, **kwargs)
        return snapshot, replace(plan, frontier_bytes_budget=budget), chunk, frontier

    monkeypatch.setattr(runtime, "_resolve_sampled_stream_plan", limited_plan)
    actual = operator.apply(x)
    adjoint = operator.apply_adjoint(y)

    def greedy(**kwargs):
        return runtime._level_group_box_cap(
            level=kwargs["levels"][kwargs["level_idx"]],
            nrhs=kwargs["nrhs"],
            bytes_budget=kwargs["bytes_budget"],
        )

    monkeypatch.setattr(runtime, "_forward_frontier_box_cap", greedy)
    reference = operator.apply(x)
    assert float(cp.linalg.norm(actual - reference) / cp.linalg.norm(reference)) < 2e-11
    scale = cp.linalg.norm(actual) * cp.linalg.norm(y)
    assert float(cp.abs(cp.vdot(actual, y) - cp.vdot(x, adjoint)) / scale) < 2e-11


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("depth", [2, 3])
def test_sampled_empty_rhs_needs_no_traversal(
    direct_hierarchy, request, monkeypatch, backend, depth
):
    from pyceles.core.operators import mlfmm, mlfmm_cupy

    host = direct_hierarchy(depth, 1.3)

    def unexpected(*args, **kwargs):
        raise AssertionError("An empty RHS matrix must not enter the numerical traversal")

    if backend == "cupy":
        xp, _ = request.getfixturevalue("cupy_runtime")
        operator = mlfmm_cupy.prepare_mlfmm_cupy_coupling(host)
        warm_state = xp.ones((len(host.positions) * n_modes(host.lmax), 1), dtype=host.dtype)
        operator.apply(warm_state)
        workspaces = dict(operator._near_workspace_cache)
        assert workspaces
        # A previous action's diagnostic payload must not describe the empty action.
        operator._last_stream_stats = {"action": "forward"}
        operator._last_apply_timing_seconds = {"total": 1.0}
        operator._last_resolved_streamed_far_chunk_box_cap = 1
        monkeypatch.setattr(mlfmm_cupy, "_ensure_exact_near_workspace", unexpected)
    else:
        xp, operator = np, host
        monkeypatch.setattr(mlfmm, "_exact_leaf_near_apply", unexpected)
        monkeypatch.setattr(mlfmm, "_sampled_incoming_directions", unexpected)
    state = xp.empty((len(host.positions) * n_modes(host.lmax), 0), dtype=host.dtype)
    for action in (operator.apply, operator.apply_adjoint):
        result = action(state)
        assert result.shape == state.shape
        assert result.dtype == host.dtype
        assert result is not state
        if backend == "cupy":
            assert operator._last_stream_stats is None
            assert operator._last_apply_timing_seconds is None
            assert operator._last_resolved_streamed_far_chunk_box_cap is None
            assert operator._near_workspace_cache.keys() == workspaces.keys()
            assert all(
                operator._near_workspace_cache[key] is value for key, value in workspaces.items()
            )
