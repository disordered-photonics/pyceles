"""Index schedule validation and repeated-apply dispatch contracts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import pyceles.core.operators.mlfmm_cupy as runtime

pytestmark = [pytest.mark.unit, pytest.mark.fake_gpu]


@pytest.mark.parametrize(
    ("src", "dst", "message"),
    [
        ([-1], [0], "src index out of bounds"),
        ([5], [0], "src index out of bounds"),
        ([0], [-1], "dst index out of bounds"),
        ([0], [3], "dst index out of bounds"),
        ([2**32], [0], "src index out of bounds"),
        ([0], [2**32], "dst index out of bounds"),
        ([1, 1], [0, 1], "uniqueness"),
        ([0, 1], [1, 1], "uniqueness"),
        ([0, 1], [1], "size mismatch"),
    ],
)
def test_upload_rejects_invalid_rectangular_schedule(
    src: list[int], dst: list[int], message: str
) -> None:
    class NoUpload:
        @staticmethod
        def asarray(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Invalid schedule reached upload")

    with pytest.raises(ValueError, match=message):
        runtime._upload_unique_index_batch(
            np.array(src, dtype=np.int64),
            np.array(dst, dtype=np.int64),
            cupy=NoUpload(),
            name="batch",
            n_source_rows=5,
            n_destination_rows=3,
        )


@pytest.mark.parametrize("bad", [-1, 2**31, 2**32])
def test_host_cache_packing_rejects_ids_before_narrowing(bad: int) -> None:
    with pytest.raises(ValueError, match="src index out of bounds"):
        runtime._copy_batches_host(
            {(0, 0, 0): (np.array([bad], dtype=np.int64), np.array([0], dtype=np.int64))}
        )


@pytest.mark.parametrize("empty", [False, True])
def test_upload_preserves_pair_order_and_int32_dtype(empty: bool) -> None:
    src = np.array([] if empty else [4, 0, 3], dtype=np.int64)
    dst = np.array([] if empty else [1, 2, 0], dtype=np.int64)
    batch = runtime._upload_unique_index_batch(
        src, dst, cupy=np, name="batch", n_source_rows=5, n_destination_rows=3
    )
    assert batch.src_indices.dtype == batch.dst_indices.dtype == np.dtype(np.int32)
    np.testing.assert_array_equal(batch.src_indices, src)
    np.testing.assert_array_equal(batch.dst_indices, dst)


class _NoReductions:
    def __getattr__(self, name: str) -> Any:
        if name in ("min", "max"):
            raise AssertionError("Validated execution must not reduce device indices")
        return getattr(np, name)


@pytest.mark.parametrize("kind", ["assign", "weighted", "gather"])
def test_validated_accumulation_skips_only_bounds_reductions(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    source = np.arange(24, dtype=np.complex128).reshape(4, 2, 3, 1)
    src = np.array([3, 1], dtype=np.int32)
    dst = np.array([2, 0], dtype=np.int32)
    weights = np.array([1j, 2, -3j], dtype=np.complex128)
    values = source[src]
    target = np.full((3, 2, 3, 1), 2 + 3j, dtype=np.complex128)
    launches: list[Any] = []

    def launch(_grid: Any, _block: Any, args: Any) -> None:
        launches.append(args)
        if kind == "assign":
            _, width, rows, data, out = args
            out.reshape(-1, width)[rows] = data.reshape(-1, width)
        elif kind == "weighted":
            _, ndir, nrhs, rows, data, w, out = args
            out.reshape(-1, 2, ndir, nrhs)[rows] += (
                data.reshape(-1, 2, ndir, nrhs) * w[None, None, :, None]
            )
        else:
            _, ndir, nrhs, source_rows, rows, data, w, out = args
            out.reshape(-1, 2, ndir, nrhs)[rows] += (
                data.reshape(-1, 2, ndir, nrhs)[source_rows] * w[None, None, :, None]
            )

    def apply(output: Any, rows: Any, *, cupy: Any, trusted: bool = False) -> None:
        kwargs = dict(cupy=cupy, indices_validated=trusted)
        if kind == "assign":
            runtime._assign_at_complex128(output, rows, values, **kwargs)
        elif kind == "weighted":
            runtime._weighted_add_at_complex128(output, rows, values, weights, **kwargs)
        else:
            runtime._weighted_gather_add_complex128(output, rows, source, src, weights, **kwargs)

    factory = {
        "assign": "_assign_unique_complex128_raw_kernel",
        "weighted": "_weighted_add_unique_complex128_raw_kernel",
        "gather": "_weighted_gather_add_unique_complex128_raw_kernel",
    }[kind]
    monkeypatch.setattr(runtime, factory, lambda: launch)
    expected = target.copy()
    apply(expected, dst, cupy=np)
    apply(target, dst, cupy=_NoReductions(), trusted=True)
    np.testing.assert_array_equal(target, expected)
    assert len(launches) == 2
    with pytest.raises(ValueError, match="out of bounds"):
        apply(target, np.array([3, 0], dtype=np.int32), cupy=np)
    with pytest.raises(ValueError):
        apply(target, np.array([0], dtype=np.int32), cupy=_NoReductions(), trusted=True)
    assert len(launches) == 2


@pytest.mark.parametrize("selection", [range(0), range(2, 5), range(10, 12), range(8), range(3, 4)])
@pytest.mark.parametrize("adjoint", [False, True])
def test_contiguous_filter_preserves_generic_pair_order(selection: range, adjoint: bool) -> None:
    class NoSearch:
        def __getattr__(self, name: str) -> Any:
            if name in ("searchsorted", "minimum"):
                raise AssertionError("Known contiguous range must not binary search")
            return getattr(np, name)

    src = np.array([3, 6, 0, 7, 2], dtype=np.int32)
    dst = np.array([2, 1, 5, 3, 0], dtype=np.int32)
    if adjoint:
        src, dst = dst, src
    expected = runtime._filter_batch_for_sorted_dst_ids(
        src_indices=src,
        dst_indices=dst,
        dst_ids_sorted=np.array(selection, dtype=np.int32),
        cupy=np,
    )
    actual = runtime._filter_batch_for_sorted_dst_ids(
        src_indices=src,
        dst_indices=dst,
        dst_ids_sorted=selection,
        cupy=NoSearch(),
    )
    if expected is None:
        assert actual is None
    else:
        assert actual is not None
        for got, want in zip(actual, expected, strict=True):
            assert got.dtype == np.dtype(np.int32)
            np.testing.assert_array_equal(got, want)


def test_upload_rejects_leaf_id_overflow_before_narrowing() -> None:
    from types import SimpleNamespace

    group: Any = SimpleNamespace(leaf_ids=np.array([2**32], dtype=np.int64))
    with pytest.raises(ValueError, match="leaf group ids index out of bounds"):
        runtime._upload_leaf_groups((group,), n_leaves=1, cupy=np)


@pytest.mark.parametrize("parent,child", [(-1, 0), (0, 2), (1, 1), (2, 3)])
def test_upload_rejects_nonadjacent_transfer(parent: int, child: int) -> None:
    from types import SimpleNamespace

    transfer: Any = SimpleNamespace(parent_level=parent, child_level=child)
    levels: Any = (None, None, None)
    with pytest.raises(ValueError, match="adjacent valid levels"):
        runtime._upload_transfer(transfer, levels=levels, cupy=np)


@pytest.mark.parametrize("leaf,edges", [(3, [0, 1]), (-1, [0, 1]), (2, [0, 0]), (2, [0])])
def test_upload_rejects_invalid_sampled_hierarchy(leaf: int, edges: list[int]) -> None:
    from types import SimpleNamespace

    hierarchy: Any = SimpleNamespace(
        levels=tuple(SimpleNamespace(level=i) for i in range(3)),
        hf_start_level=0,
        hf_end_level=leaf,
        leaf_level=leaf,
        transfers=tuple(SimpleNamespace(parent_level=i) for i in edges),
    )
    partition: Any = None
    with pytest.raises(ValueError, match="sampled hierarchy"):
        runtime._upload_multilevel(hierarchy, partition=partition, k=1, cupy=np)


def test_full_domain_filter_borrows_validated_pairs_without_device_work() -> None:
    class NoFilter:
        def __getattr__(self, name: str) -> Any:
            if name in ("nonzero", "searchsorted", "minimum"):
                raise AssertionError("Full-domain filter must not dispatch device work")
            return getattr(np, name)

    src = np.array([4, 1, 3], dtype=np.int32)
    dst = np.array([2, 0, 1], dtype=np.int32)
    src.setflags(write=False)
    dst.setflags(write=False)
    actual = runtime._filter_batch_for_sorted_dst_ids(
        src_indices=src,
        dst_indices=dst,
        dst_ids_sorted=range(3),
        n_destination_rows=3,
        cupy=NoFilter(),
    )
    assert actual is not None
    assert np.shares_memory(actual[0], src)
    assert np.shares_memory(actual[1], dst)
    np.testing.assert_array_equal(actual[0], src)
    np.testing.assert_array_equal(actual[1], dst)


def test_empty_same_level_far_does_not_build_outgoing(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    def unexpected(**_kwargs: Any) -> Any:
        raise AssertionError("Empty interaction level must not build directional states")

    monkeypatch.setattr(runtime, "_build_outgoing_subset_streamed", unexpected)
    monkeypatch.setattr(runtime, "_build_incoming_adjoint_subset_streamed", unexpected)
    monkeypatch.setattr(runtime, "_level_chunk_box_cap", unexpected)
    levels: Any = (SimpleNamespace(n_boxes=1, far_offset_batches={}),)
    target = np.ones((1, 2, 1, 1), dtype=np.complex128)
    chunks = [(np.array([0], dtype=np.int32), target)]
    common: Any = dict(
        levels=levels,
        transfer_by_parent={},
        leaf_groups=(),
        leaf_boundary=None,
        leaf_chunk_leaves=None,
        streamed_far_chunk_bytes_budget=1024,
        level_idx=0,
        leaf_level=0,
        x_states=target,
        nrhs=1,
        cupy=np,
        stream_stats=None,
    )
    runtime._apply_same_level_far_streamed_chunk_group(chunks=chunks, **common)
    runtime._apply_same_level_far_adjoint_streamed_chunk_group(source_chunks=chunks, **common)
    np.testing.assert_array_equal(target, 1)


@pytest.mark.parametrize("chunk_size", [4, 8])
def test_single_chunk_partition_skips_sort_and_readback(chunk_size: int) -> None:
    class NoPartition:
        def __getattr__(self, name: str) -> Any:
            if name in ("argsort", "unique", "asnumpy"):
                raise AssertionError("One chunk requires no partitioning or readback")
            return getattr(np, name)

    ids = np.array([0, 3, 5, 9], dtype=np.int32)
    queries = np.array([9, 0, 5], dtype=np.int32)
    rows = np.array([6, 10, 4, 10, 1, 10], dtype=np.int32)[::2]
    result = runtime._partition_local_pairs_by_compact_unique_chunks(
        unique_ids_sorted=ids,
        query_ids=queries,
        paired_rows=rows,
        chunk_size=chunk_size,
        cupy=NoPartition(),
    )
    assert list(result) == [0]
    local, paired = result[0]
    np.testing.assert_array_equal(ids[local], queries)
    np.testing.assert_array_equal(paired, rows)
    assert local.flags.c_contiguous and paired.flags.c_contiguous


@pytest.mark.parametrize("one_group", [False, True])
def test_leaf_partition_fast_paths_do_not_search(one_group: bool) -> None:
    class NoSearch:
        def __getattr__(self, name: str) -> Any:
            if name in ("searchsorted", "nonzero"):
                raise AssertionError("Known leaf partition must not require a membership search")
            return getattr(np, name)

    ids_by_group = ([0, 1, 2, 3, 4],) if one_group else ([0, 2], [1, 3, 4])
    groups = tuple(
        runtime.CuPyLeafApplyGroupData(
            occupancy=1,
            leaf_ids=np.array(ids, dtype=np.int32),
            particle_indices=None,
            pair_deltas=None,
        )
        for ids in ids_by_group
    )
    selected = (
        np.array([4, 7, 0, 7], dtype=np.int32)[::2][::-1]
        if one_group
        else np.arange(5, dtype=np.int32)
    )
    visits = np.zeros(selected.size, dtype=int)
    for group, rows, group_rows in runtime._iter_selected_leaf_group_rows(
        selected_ids=selected, leaf_groups=groups, cupy=NoSearch()
    ):
        np.testing.assert_array_equal(selected[rows], group.leaf_ids[group_rows])
        assert rows.flags.c_contiguous and group_rows.flags.c_contiguous
        visits[rows] += 1
    np.testing.assert_array_equal(visits, 1)


@pytest.mark.parametrize(
    "children", [([0, 1], [1, 2]), ([0, 1], [1]), ([0, 0], [1, 2]), ([0], [1])]
)
def test_transfer_rejects_nonpartition_child_schedule(
    children: tuple[list[int], list[int]],
) -> None:
    batches = {
        (i, 0, 0): (np.array(ids, dtype=np.int32), np.arange(len(ids), dtype=np.int32))
        for i, ids in enumerate(children)
    }
    with pytest.raises(ValueError, match="each child exactly once"):
        runtime._validate_transfer_child_coverage(batches, n_children=3)


def test_transfer_accepts_complete_child_partition() -> None:
    runtime._validate_transfer_child_coverage(
        {
            (0, 0, 0): (np.array([2, 0], dtype=np.int32), np.array([0, 1], dtype=np.int32)),
            (1, 0, 0): (np.array([1], dtype=np.int32), np.array([1], dtype=np.int32)),
        },
        n_children=3,
    )
