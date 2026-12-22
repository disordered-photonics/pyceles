"""Direct boundaries retain schedules and allocate only the states they use."""

from __future__ import annotations

import weakref
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

import pyceles.core.operators.mlfmm_cupy as runtime

pytestmark = [pytest.mark.unit, pytest.mark.fake_gpu]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_downward_phase_mutates_only_the_owned_gather(
    monkeypatch: pytest.MonkeyPatch, dtype: Any
) -> None:
    rng = np.random.default_rng(763)
    storage = (rng.normal(size=(5, 2, 6, 4)) + 1j * rng.normal(size=(5, 2, 6, 4))).astype(dtype)
    before = storage.copy()
    storage.setflags(write=False)
    source = storage[..., ::2]
    source_rows = np.array([4, 1, 3], dtype=np.int32)
    target_rows = np.array([0, 2, 4], dtype=np.int32)
    matrix = rng.normal(size=(4, 6))
    phase = np.exp(0.1j * np.arange(6))
    target = np.full((5, 2, 4, 2), 3 + 2j, dtype=np.complex128)
    expected = target.copy()
    selected = source[source_rows].astype(np.complex128) * phase[None, None, :, None]
    expected[target_rows] = np.einsum("ij,bcjr->bcir", matrix, selected)
    shifted_refs: list[weakref.ReferenceType[np.ndarray]] = []

    def transfer(values: Any, _map: Any, *, cupy: Any) -> Any:
        assert values.dtype == np.dtype(np.complex128)
        shifted_refs.append(weakref.ref(values))
        return np.einsum("ij,bcjr->bcir", matrix, values)

    def accumulate(output: Any, rows: Any, values: Any, *, cupy: Any) -> None:
        assert shifted_refs[-1]() is None
        output[rows] = values

    monkeypatch.setattr(runtime, "apply_directional_transfer", transfer)
    monkeypatch.setattr(runtime, "_assign_at_complex128", accumulate)
    runtime._transfer_down_assign_complex128(
        target,
        target_rows,
        source,
        source_rows,
        cast(Any, None),
        phase,
        cupy=np,
    )
    np.testing.assert_allclose(target, expected, rtol=2e-15, atol=2e-15)
    np.testing.assert_array_equal(storage, before)


class _NumpyDevice:
    asnumpy = staticmethod(np.asarray)

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


def test_compact_schedules_retain_only_final_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batches = [
        (
            "a",
            np.array([1, 4, 6, 8], dtype=np.int32),
            np.array([0, 2, 5, 7], dtype=np.int32),
        ),
        (
            "b",
            np.array([0, 3, 6, 9], dtype=np.int32),
            np.array([2, 3, 7, 9], dtype=np.int32),
        ),
    ]
    groups = [np.array(ids, dtype=np.int32) for ids in ([0, 2, 7], [3, 5], [42])]
    before = [(source.copy(), destination.copy()) for _tag, source, destination in batches]
    for _tag, source, destination in batches:
        source.setflags(write=False)
        destination.setflags(write=False)
    filtered_refs: list[weakref.ReferenceType[Any]] = []
    original_filter = runtime._filter_batch_for_sorted_dst_ids

    def observe_filter(**kwargs: Any) -> Any:
        result = original_filter(**kwargs)
        if result is not None:
            filtered_refs.extend(weakref.ref(array) for array in result)
        return result

    monkeypatch.setattr(runtime, "_filter_batch_for_sorted_dst_ids", observe_filter)
    source_ids, schedules = runtime._build_compact_streamed_schedules(
        batches=iter(batches), destination_id_groups=iter(groups), chunk_size=2, cupy=_NumpyDevice()
    )
    # Original filter arrays must not accompany the later directional recursion.
    assert filtered_refs and all(reference() is None for reference in filtered_refs)
    assert len(schedules) == len(groups)
    np.testing.assert_array_equal(source_ids, [0, 1, 3, 4, 6, 8])
    for group, schedule in zip(groups, schedules, strict=True):
        expected = {}
        local = {int(box): row for row, box in enumerate(group)}
        for tag, sources, destinations in batches:
            pairs = [
                (int(src), local[int(dst)])
                for src, dst in zip(sources, destinations, strict=True)
                if int(dst) in local
            ]
            if pairs:
                expected[tag] = sorted(pairs)
        actual = {}
        for tag, partitions in schedule:
            pairs = []
            for chunk, (source_local, destination_local) in partitions.items():
                assert source_local.dtype == destination_local.dtype == np.dtype(np.int32)
                chunk_ids = source_ids[2 * chunk : 2 * chunk + 2]
                pairs.extend(
                    zip(chunk_ids[source_local].tolist(), destination_local.tolist(), strict=True)
                )
            actual[tag] = sorted(pairs)
        assert actual == expected
    for (_tag, source, destination), (old_source, old_destination) in zip(
        batches, before, strict=True
    ):
        np.testing.assert_array_equal(source, old_source)
        np.testing.assert_array_equal(destination, old_destination)


@pytest.mark.parametrize(
    ("adjoint", "resident", "source_cap"),
    [(False, False, 2), (False, False, 10), (True, False, 2), (True, False, 10), (False, True, 2)],
)
@pytest.mark.parametrize("contiguous", [False, True])
def test_streamed_far_schedules_match_direct_pairs(
    monkeypatch: pytest.MonkeyPatch,
    adjoint: bool,
    resident: bool,
    source_cap: int,
    contiguous: bool,
) -> None:
    batches = {
        (1, 0, 0): SimpleNamespace(
            src_indices=np.array([1, 4, 6, 8], dtype=np.int32),
            dst_indices=np.array([0, 2, 5, 7], dtype=np.int32),
        ),
        (0, 1, 0): SimpleNamespace(
            src_indices=np.array([0, 3, 6, 9], dtype=np.int32),
            dst_indices=np.array([2, 3, 7, 9], dtype=np.int32),
        ),
    }
    diagonals = {
        (1, 0, 0): np.array([1.2 + 0.3j, -0.5j]),
        (0, 1, 0): np.array([0.4j, -1.1 + 0.2j]),
    }
    level: Any = SimpleNamespace(
        n_boxes=10,
        far_offset_batches=batches,
        offset_diagonals={key: runtime.CuPyM2LWeights(value) for key, value in diagonals.items()},
    )
    rng = np.random.default_rng(945)
    values = rng.normal(size=(10, 2, 2, 2)) + 1j * rng.normal(size=(10, 2, 2, 2))
    values.setflags(write=False)
    id_groups: list[list[int]] = [[0, 1, 6], [3, 4, 8]] if adjoint else [[0, 2, 7], [3, 5]]
    ranges = (range(1, 4), range(6, 9)) if contiguous else None
    if ranges is not None:
        id_groups = [list(ids) for ids in ranges]
    chunks = [
        (np.array(ids, dtype=np.int32), np.zeros((len(ids), 2, 2, 2), dtype=np.complex128))
        for ids in id_groups
    ]
    expected = [np.zeros_like(target) for _ids, target in chunks]
    for (ids, _target), reference in zip(chunks, expected, strict=True):
        local = {int(box): row for row, box in enumerate(ids)}
        for offset, batch in batches.items():
            diagonal = diagonals[offset].conj() if adjoint else diagonals[offset]
            for src, dst in zip(batch.src_indices, batch.dst_indices, strict=True):
                target_id, input_id = (int(src), int(dst)) if adjoint else (int(dst), int(src))
                if target_id in local:
                    reference[local[target_id]] += values[input_id] * diagonal[None, :, None]

    monkeypatch.setattr(runtime, "_level_chunk_box_cap", lambda **_kwargs: source_cap)

    def build(**kwargs: Any) -> Any:
        return values[kwargs["box_ids_sorted"]]

    def accumulate(
        target: Any,
        rows: Any,
        source: Any,
        source_rows: Any,
        weights: runtime.CuPyM2LWeights,
        *,
        conjugate_weights: bool = False,
        **_kwargs: Any,
    ) -> None:
        if resident:
            # Even below the full source cap, M2L reads all global rows in place.
            assert source.shape == values.shape
            assert np.shares_memory(source, values)
        diagonal = weights.values
        if conjugate_weights:
            diagonal = diagonal.conj()
        target[rows] += source[source_rows] * diagonal[None, None, :, None]

    if not resident:
        monkeypatch.setattr(runtime, "_build_outgoing_subset_streamed", build)
        monkeypatch.setattr(runtime, "_build_incoming_adjoint_subset_streamed", build)
    monkeypatch.setattr(runtime, "_weighted_gather_add_complex128", accumulate)
    common: dict[str, Any] = dict(
        levels=(level,),
        transfer_by_parent={},
        leaf_groups=(),
        leaf_boundary=None,
        leaf_chunk_leaves=None,
        streamed_far_chunk_bytes_budget=1,
        level_idx=0,
        leaf_level=0,
        x_states=values,
        nrhs=2,
        cupy=_NumpyDevice(),
        stream_stats=None,
    )
    if adjoint:
        runtime._apply_same_level_far_adjoint_streamed_chunk_group(
            source_chunks=chunks, source_ranges=ranges, **common
        )
    else:
        runtime._apply_same_level_far_streamed_chunk_group(
            chunks=chunks,
            destination_ranges=ranges,
            cached_outgoing={0: values} if resident else None,
            **common,
        )
    for (_ids, actual), reference in zip(chunks, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=2e-15, atol=2e-15)


@pytest.mark.parametrize("contiguous", [False, True])
def test_streamed_child_specs_preserve_parent_child_pairs(
    monkeypatch: pytest.MonkeyPatch,
    contiguous: bool,
) -> None:
    batches = {
        (1, 0, 0): SimpleNamespace(
            src_indices=np.array([1, 7, 9], dtype=np.int32),
            dst_indices=np.array([0, 3, 4], dtype=np.int32),
        ),
        (0, 1, 0): SimpleNamespace(
            src_indices=np.array([2, 5, 8], dtype=np.int32),
            dst_indices=np.array([0, 3, 4], dtype=np.int32),
        ),
    }
    transfer: Any = SimpleNamespace(child_level=1, batches_by_shift=batches)
    level_data: Any = SimpleNamespace(n_boxes=10, grid=SimpleNamespace(n_directions=3))
    selection = range(3, 5) if contiguous else np.array([0, 4], dtype=np.int32)
    parents = np.asarray(selection, dtype=np.int32)
    monkeypatch.setattr(runtime, "_level_chunk_box_cap", lambda **_kwargs: 2)
    specs = runtime._iter_child_chunk_specs_streamed(
        levels={0: level_data, 1: level_data},
        transfer_down=transfer,
        box_ids_sorted=selection,
        streamed_far_chunk_bytes_budget=1,
        chunk_box_cap_limit=None,
        nrhs=1,
        cupy=_NumpyDevice(),
        stream_stats=None,
    )
    actual: list[tuple[tuple[int, int, int], int, int]] = []
    child_groups: list[list[int]] = []
    for level, child_ids, matches in specs:
        assert level == 1
        child_groups.append(child_ids.tolist())
        for shift, child_rows, parent_rows in matches:
            actual.extend(
                (shift, int(child), int(parent))
                for child, parent in zip(child_ids[child_rows], parents[parent_rows], strict=True)
            )
    if contiguous:
        assert child_groups == [[5, 7], [8, 9]]
        expected = [((1, 0, 0), 7, 3), ((1, 0, 0), 9, 4), ((0, 1, 0), 5, 3), ((0, 1, 0), 8, 4)]
    else:
        assert child_groups == [[1, 2], [8, 9]]
        expected = [((1, 0, 0), 1, 0), ((1, 0, 0), 9, 4), ((0, 1, 0), 2, 0), ((0, 1, 0), 8, 4)]
    assert sorted(actual) == sorted(expected)


@pytest.mark.parametrize(
    ("n_boxes", "chunk_cap", "frontier_cap", "group_sizes"),
    [
        (10, 4, 6, [[4], [4, 2]]),
        (13, 3, 7, [[3, 3], [3, 3, 1]]),
        (8, 4, 3, [[4], [4]]),
        (0, 4, 6, []),
    ],
)
def test_zero_frontiers_have_no_payload_lookahead(
    n_boxes: int, chunk_cap: int, frontier_cap: int, group_sizes: list[list[int]]
) -> None:
    refs: list[weakref.ReferenceType[Any]] = []
    live_before: list[int] = []

    def zeros(shape: tuple[int, ...], *, dtype: Any) -> np.ndarray:
        live_before.append(
            sum(array.nbytes for reference in refs if (array := reference()) is not None)
        )
        result = np.zeros(shape, dtype=dtype)
        refs.append(weakref.ref(result))
        return result

    cupy: Any = SimpleNamespace(
        arange=np.arange, int32=np.int32, complex128=np.complex128, zeros=zeros
    )
    level: Any = SimpleNamespace(n_boxes=n_boxes, grid=SimpleNamespace(n_directions=3))
    actual_sizes: list[list[int]] = []
    seen_ids: list[int] = []
    frontiers = runtime._iter_zero_directional_frontiers_for_level(
        level=level,
        chunk_box_cap=chunk_cap,
        frontier_box_cap=frontier_cap,
        nrhs=2,
        cupy=cupy,
    )
    for group_index, (frontier, ranges) in enumerate(frontiers):
        assert [ids.tolist() for ids, _values in frontier] == [
            list(id_range) for id_range in ranges
        ]
        sizes = [len(ids) for ids, _values in frontier]
        actual_sizes.append(sizes)
        assert max(sizes) <= chunk_cap
        assert sum(sizes) <= frontier_cap or len(sizes) == 1
        seen_ids.extend(int(box) for ids, _values in frontier for box in ids)
        # A following frontier must not already have an allocated lookahead.
        assert len(refs) == sum(len(group) for group in group_sizes[: group_index + 1])
    assert actual_sizes == group_sizes
    assert seen_ids == list(range(n_boxes))
    assert all(reference() is None for reference in refs)
    bytes_per_box = 2 * 3 * 2 * np.dtype(np.complex128).itemsize
    expected_live = [
        sum(group[:index]) * bytes_per_box for group in group_sizes for index in range(len(group))
    ]
    assert live_before == expected_live


def test_selected_emission_overwrites_every_leaf_across_occupancy_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = np.array([0, 2, 3, 5], dtype=np.int32)
    groups = tuple(
        runtime.CuPyLeafApplyGroupData(
            leaf_ids=np.asarray(ids, dtype=np.int32),
            occupancy=occupancy,
            particle_indices=np.broadcast_to(np.asarray(ids)[:, None], (len(ids), occupancy)),
            pair_deltas=None,
        )
        for ids, occupancy in (([0, 3], 1), ([1, 2, 4, 5], 2))
    )
    boundary: Any = SimpleNamespace(
        grid=SimpleNamespace(n_directions=3), k=1.0, basis=None, directions=None
    )
    result = np.full((len(selected), 2, 3, 2), np.nan, dtype=np.complex128)
    visits = np.zeros(len(selected), dtype=int)

    def launch(_coefficients: Any, **kwargs: Any) -> None:
        rows = kwargs["target_rows"]
        values = kwargs["indices"][kwargs["group_rows"], 0] + 1
        kwargs["out"][rows] = values[:, None, None, None]
        visits[rows] += 1

    monkeypatch.setattr(runtime, "emit_particle_directions", launch)
    returned = runtime._emit_selected_leaves(
        np.empty((6, 3, 2)),
        selected_leaf_ids=selected,
        leaf_groups=groups,
        leaf_boundary=boundary,
        leaf_chunk_leaves=1,
        nrhs=2,
        cupy=np,
        out=result,
    )
    assert returned is result
    np.testing.assert_array_equal(visits, 1)
    np.testing.assert_array_equal(
        result, np.broadcast_to((selected + 1)[:, None, None, None], result.shape)
    )


def test_depth_two_streamed_receiver_needs_no_particle_accumulator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    level = SimpleNamespace(
        n_boxes=2,
        grid=SimpleNamespace(n_directions=3),
        transfer_scratch_directions=0,
        far_offset_batches={},
    )
    hierarchy: Any = SimpleNamespace(
        leaf_level=2,
        hf_start_level=2,
        levels={2: level},
        transfers={},
        leaf_groups=(),
        boundary=object(),
    )
    monkeypatch.setattr(runtime, "_apply_same_level_far_streamed_chunk_group", lambda **kw: None)
    received: list[int] = []

    def zeros(shape: tuple[int, ...], *, dtype: Any) -> np.ndarray:
        assert shape == (1, 2, 3, 2)
        return np.zeros(shape, dtype=dtype)

    cupy = SimpleNamespace(
        zeros=zeros,
        arange=np.arange,
        complex128=np.complex128,
        int32=np.int32,
    )

    def receive(incoming: np.ndarray, ids: np.ndarray) -> None:
        assert incoming.shape == (len(ids), 2, 3, 2)
        np.testing.assert_array_equal(incoming, 0)
        received.extend(ids.tolist())

    assert (
        runtime._apply_sampled_far(
            hierarchy,
            np.empty((100, 6, 2), dtype=np.complex128),
            leaf_chunk_leaves=None,
            streamed_far_chunk_bytes_budget=576,
            streamed_far_frontier_bytes_budget=192,
            workspace=None,
            cupy=cupy,
            stream_stats=None,
            receive=receive,
        )
        is None
    )
    assert received == [0, 1]


def test_selected_direct_receive_does_not_gather_unused_particle_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OriginalSchedule:
        def __getitem__(self, _key: Any) -> Any:
            raise AssertionError("Direct receive must not materialize a particle-index gather")

    schedule = OriginalSchedule()
    rows = np.array([0, 1], dtype=np.int32)
    group: Any = SimpleNamespace(
        leaf_ids=rows,
        occupancy=2,
        particle_indices=schedule,
        pair_deltas=np.zeros((2, 2, 3)),
    )
    boundary: Any = SimpleNamespace(
        k=1.0 + 0.1j,
        basis=object(),
        directions=object(),
    )
    calls = 0

    def matched(**_kwargs: Any) -> tuple[Any, Any]:
        return rows, rows

    def launch(_incoming: Any, **kwargs: Any) -> None:
        nonlocal calls
        assert kwargs["indices"] is schedule
        np.testing.assert_array_equal(kwargs["group_rows"], rows)
        np.testing.assert_array_equal(kwargs["incoming_rows"], rows)
        assert kwargs["k"] == boundary.k.conjugate()
        calls += 1

    monkeypatch.setattr(runtime, "_matched_sorted_rows", matched)
    monkeypatch.setattr(runtime, "receive_particle_directions", launch)
    runtime._receive_selected_leaves(
        np.ones((2, 2, 4, 1), dtype=np.complex128),
        selected_leaf_ids=rows,
        leaf_groups=(group,),
        leaf_boundary=boundary,
        leaf_chunk_leaves=None,
        conjugate_wavenumber=True,
        out=np.zeros((4, 3, 1), dtype=np.complex128),
        cupy=np,
    )
    assert calls == 1


def test_stream_size_summary_is_host_only_and_tracks_small_caps() -> None:
    stats: dict[str, object] = {}
    for value in (8, 1, 1, 3):
        runtime._record_stream_size(stats, level_idx=6, key="frontier", size=value)
    runtime._record_stream_size(stats, level_idx=5, key="frontier", size=42)
    runtime._record_stream_size(None, level_idx=6, key="frontier", size=0)
    assert stats == {
        "work_sizes_by_level": {
            "6": {"frontier": {"count": 4, "sum": 13, "min": 1, "max": 8, "ones": 2}},
            "5": {"frontier": {"count": 1, "sum": 42, "min": 42, "max": 42, "ones": 0}},
        }
    }


@pytest.mark.parametrize("nrhs", [1, 3])
def test_forward_frontier_reservation_preserves_complete_fit_and_leaf_budget(nrhs: int) -> None:
    levels: Any = tuple(
        SimpleNamespace(n_boxes=n, grid=SimpleNamespace(n_directions=d))
        for n, d in ((8, 16), (64, 4), (512, 2))
    )
    sizes = [runtime._level_group_bytes_per_box(level=level, nrhs=nrhs) for level in levels]
    full_bytes = [level.n_boxes * size for level, size in zip(levels, sizes, strict=True)]
    total = sum(full_bytes)
    for i, size in enumerate(sizes):
        remaining = sum(full_bytes[i:])
        cap = runtime._forward_frontier_box_cap(
            levels=levels, level_idx=i, leaf_level=2, nrhs=nrhs, bytes_budget=remaining
        )
        assert cap >= levels[i].n_boxes
        assert cap * size <= total
    # At the leaf all remaining capacity is usable; under a tiny budget the
    # pre-existing minimum of one box still applies.
    for budget, expected in ((sizes[-1] * 7, 7), (0, 1)):
        assert (
            runtime._forward_frontier_box_cap(
                levels=levels, level_idx=2, leaf_level=2, nrhs=nrhs, bytes_budget=budget
            )
            == expected
        )


def test_forward_frontier_reservation_prevents_greedy_leaf_starvation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The complete level-1 incoming state almost fills the available budget.
    # Use the actual traversal/compact schedules with cheap synthetic linear
    # directional operations; no CUDA or large allocations are needed.
    levels: Any = tuple(
        SimpleNamespace(
            n_boxes=n, grid=SimpleNamespace(n_directions=1), transfer_scratch_directions=0
        )
        for n in (1, 8, 64)
    )
    transfers = []
    for i in range(2):
        parents = np.arange(levels[i].n_boxes, dtype=np.int32)
        batches = {
            (j // 4, j // 2 % 2, j % 2): SimpleNamespace(
                src_indices=8 * parents + j, dst_indices=parents
            )
            for j in range(8)
        }
        transfers.append(
            SimpleNamespace(
                child_level=i + 1,
                parent_level=i,
                batches_by_shift=batches,
                map_down=None,
                phase_by_octant=dict.fromkeys(batches, None),
            )
        )
    hierarchy: Any = SimpleNamespace(
        levels=dict(enumerate(levels)),
        transfers={transfer.parent_level: transfer for transfer in transfers},
        hf_start_level=0,
        leaf_level=2,
        leaf_groups=(),
        boundary=None,
    )

    def far(**kwargs: Any) -> None:
        for ids, values in kwargs["chunks"]:
            values += (ids + 1)[:, None, None, None]

    def down(
        target: Any, rows: Any, source: Any, source_rows: Any, *_args: Any, **_kwargs: Any
    ) -> None:
        target[rows] = source[source_rows]

    monkeypatch.setattr(runtime, "_apply_same_level_far_streamed_chunk_group", far)
    monkeypatch.setattr(runtime, "_transfer_down_assign_complex128", down)
    monkeypatch.setattr(runtime, "_record_stream_pool_peak", lambda *_args, **_kwargs: None)
    budget = 10 * runtime._level_group_bytes_per_box(level=levels[0], nrhs=1)

    def apply(selected: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        result = np.empty((64, 2, 1, 1), dtype=np.complex128)
        visits = np.zeros(64, dtype=np.int32)
        stats: dict[str, Any] = {}

        def receive(values: Any, ids: Any) -> None:
            result[ids] = values
            visits[ids] += 1

        runtime._apply_sampled_far(
            hierarchy,
            np.zeros((64, 1, 1)),
            leaf_chunk_leaves=None,
            streamed_far_chunk_bytes_budget=100 * budget,
            streamed_far_frontier_bytes_budget=budget,
            workspace=None,
            cupy=_NumpyDevice(),
            stream_stats=stats,
            receive=receive,
            selected_leaves=selected,
        )
        expected_visits = np.ones(64, dtype=np.int32)
        if selected is not None:
            expected_visits.fill(0)
            expected_visits[selected] = 1
        np.testing.assert_array_equal(visits, expected_visits)
        assert stats["frontier_budget_peak_bytes"] <= budget
        return result, stats

    actual, balanced = apply()
    targets = np.asarray([0, 5, 21, 63], dtype=np.int32)
    selected, selected_stats = apply(targets)
    np.testing.assert_array_equal(selected[targets], actual[targets])
    assert selected_stats["work_sizes_by_level"]["2"]["incoming_frontier_boxes"]["sum"] == len(
        targets
    )

    def greedy(**kwargs: Any) -> int:
        return runtime._level_group_box_cap(
            level=kwargs["levels"][kwargs["level_idx"]],
            nrhs=kwargs["nrhs"],
            bytes_budget=kwargs["bytes_budget"],
        )

    monkeypatch.setattr(runtime, "_forward_frontier_box_cap", greedy)
    reference, old = apply()
    np.testing.assert_array_equal(actual, reference)
    expected = np.arange(64) + np.arange(64) // 8 + 3
    np.testing.assert_array_equal(actual[:, 0, 0, 0], expected)
    old_leaf = old["work_sizes_by_level"]["2"]["incoming_frontier_boxes"]
    new_leaf = balanced["work_sizes_by_level"]["2"]["incoming_frontier_boxes"]
    assert old_leaf["count"] == old_leaf["ones"] == 64
    assert new_leaf["count"] < old_leaf["count"] // 2
    assert old_leaf["sum"] == new_leaf["sum"] == 64


def test_intermediate_residency_is_charged_and_released_before_child_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    levels: Any = {
        idx: SimpleNamespace(n_boxes=n, grid=SimpleNamespace(n_directions=3))
        for idx, n in ((1, 2), (2, 1))
    }
    cache = {1: np.empty((2, 2, 3, 1), dtype=np.complex128)}
    resident_ref = weakref.ref(cache[1])
    payload = cache[1].nbytes
    incoming = np.zeros_like(cache[1])
    stats: dict[str, object] = {}
    visited: list[int] = []
    received: list[int] = []

    def far(**kwargs: Any) -> None:
        level = kwargs["level_idx"]
        visited.append(level)
        if level == 1:
            assert resident_ref() is kwargs["cached_outgoing"][1]
        else:
            assert resident_ref() is None

    def build_child(**kwargs: Any) -> np.ndarray:
        # Check actual Python ownership before the child allocation, not
        # merely that the cache dictionary no longer contains the level.
        assert resident_ref() is None
        return np.zeros((1, 2, 3, 1), dtype=np.complex128)

    monkeypatch.setattr(runtime, "_apply_same_level_far_streamed_chunk_group", far)
    monkeypatch.setattr(
        runtime,
        "_iter_child_chunk_specs_streamed",
        lambda **kw: iter([(2, np.array([0], dtype=np.int32), [])]),
    )
    monkeypatch.setattr(runtime, "_build_child_incoming_chunk_streamed", build_child)
    monkeypatch.setattr(runtime, "_record_stream_pool_peak", lambda *_: None)
    runtime._stream_incoming_frontier(
        levels=levels,
        transfer_by_parent={1: cast(Any, SimpleNamespace(child_level=2))},
        leaf_groups=(),
        leaf_boundary=cast(Any, None),
        leaf_chunk_leaves=None,
        cached_outgoing=cache,
        streamed_far_chunk_bytes_budget=payload,
        streamed_far_frontier_bytes_budget=2 * payload,
        frontier_bytes_in_flight=0,
        level_idx=1,
        leaf_level=2,
        frontier_chunks=[(np.arange(2, dtype=np.int32), incoming)],
        x_states=None,
        y_out=None,
        nrhs=1,
        cupy=np,
        stream_stats=stats,
        receive=lambda _values, ids: received.extend(ids.tolist()),
    )
    assert visited == [1, 2]
    assert received == [0]
    assert not cache and resident_ref() is None
    assert stats["frontier_budget_peak_bytes"] == 2 * payload
