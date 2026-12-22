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
        ([1, 1], [0, 1], "strictly increasing"),
        ([0, 1], [1, 1], "strictly increasing"),
        ([0, 2, 1], [0, 1, 2], "strictly increasing"),
        ([0, 1, 2], [0, 2, 1], "strictly increasing"),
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
        runtime._upload_sorted_index_batch(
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
def test_upload_preserves_sorted_pairs_and_int32_dtype(empty: bool) -> None:
    src = np.array([] if empty else [0, 3, 4], dtype=np.int64)
    dst = np.array([] if empty else [0, 1, 2], dtype=np.int64)
    batch = runtime._upload_sorted_index_batch(
        src, dst, cupy=np, name="batch", n_source_rows=5, n_destination_rows=3
    )
    assert batch.src_indices.dtype == batch.dst_indices.dtype == np.dtype(np.int32)
    np.testing.assert_array_equal(batch.src_indices, src)
    np.testing.assert_array_equal(batch.dst_indices, dst)


def test_upload_accepts_strictly_increasing_schedule_rows() -> None:
    batch = runtime._upload_sorted_index_batch(
        np.array([0, 2, 4], dtype=np.int64),
        np.array([1, 3, 5], dtype=np.int64),
        cupy=np,
        name="batch",
        n_source_rows=6,
        n_destination_rows=6,
    )
    np.testing.assert_array_equal(batch.src_indices, [0, 2, 4])
    np.testing.assert_array_equal(batch.dst_indices, [1, 3, 5])


class _NoReductions:
    def __getattr__(self, name: str) -> Any:
        if name in ("min", "max"):
            raise AssertionError("Validated execution must not reduce device indices")
        return getattr(np, name)


@pytest.mark.parametrize("kind", ["assign", "weighted", "gather"])
def test_prepared_accumulation_needs_no_device_bounds_reductions(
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
            _, ndir, nrhs, _, source_rows, rows, data, w, out = args
            out.reshape(-1, 2, ndir, nrhs)[rows] += (
                data.reshape(-1, 2, ndir, nrhs)[source_rows] * w[None, None, :, None]
            )

    def apply(output: Any, rows: Any, *, cupy: Any) -> None:
        kwargs = dict(cupy=cupy)
        if kind == "assign":
            runtime._assign_at_complex128(output, rows, values, **kwargs)
        elif kind == "weighted":
            runtime._weighted_add_at_complex128(output, rows, values, weights, **kwargs)
        else:
            runtime._weighted_gather_add_complex128(
                output, rows, source, src, runtime.CuPyM2LWeights(weights), **kwargs
            )

    factory = {
        "assign": "_assign_unique_complex128_raw_kernel",
        "weighted": "_weighted_add_unique_complex128_raw_kernel",
        "gather": "_weighted_gather_add_unique_complex128_raw_kernel",
    }[kind]
    monkeypatch.setattr(runtime, factory, lambda *_: launch)
    expected = target.copy()
    if kind == "assign":
        expected[dst] = values
    else:
        expected[dst] += values * weights[None, None, :, None]
    apply(target, dst, cupy=_NoReductions())
    np.testing.assert_array_equal(target, expected)
    assert len(launches) == 1
    with pytest.raises(ValueError, match="C-contiguous complex128"):
        apply(target.astype(np.complex64), dst, cupy=_NoReductions())
    with pytest.raises(ValueError, match="C-contiguous complex128"):
        apply(target[::-1], dst, cupy=_NoReductions())
    with pytest.raises(ValueError):
        apply(target, np.array([0], dtype=np.int32), cupy=_NoReductions())
    assert len(launches) == 1


@pytest.mark.parametrize("selection", [range(0), range(2, 5), range(10, 12), range(8), range(3, 4)])
@pytest.mark.parametrize("adjoint", [False, True])
def test_contiguous_filter_preserves_sorted_batch_order(selection: range, adjoint: bool) -> None:
    class NoSearch:
        def __getattr__(self, name: str) -> Any:
            if name in ("searchsorted", "minimum"):
                raise AssertionError("Known contiguous range must not binary search")
            return getattr(np, name)

    src = np.array([0, 2, 4, 6, 8], dtype=np.int32)
    dst = np.array([0, 1, 2, 3, 4], dtype=np.int32)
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
    partition = runtime.CuPyMLFMMPartitionData(
        np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int32)
    )
    with pytest.raises(ValueError, match="leaf group ids index out of bounds"):
        runtime._upload_leaf_groups((group,), partition=partition, cupy=np)


@pytest.mark.parametrize("parent,child", [(1, 2), (2, 4), (3, 3), (4, 5)])
def test_upload_rejects_nonadjacent_transfer(parent: int, child: int) -> None:
    from types import SimpleNamespace

    transfer: Any = SimpleNamespace(parent_level=parent, child_level=child)
    levels: Any = dict.fromkeys(range(2, 5))
    with pytest.raises(ValueError, match="adjacent valid levels"):
        runtime._upload_transfer(transfer, levels=levels, cupy=np)


@pytest.mark.parametrize(
    "leaf,edges", [(5, [2, 3]), (-1, [2, 3]), (4, [2, 2]), (4, [2]), (4, [3, 2])]
)
def test_upload_rejects_invalid_sampled_hierarchy(leaf: int, edges: list[int]) -> None:
    from types import SimpleNamespace

    hierarchy: Any = SimpleNamespace(
        levels={i: SimpleNamespace(level=i) for i in range(2, 5)},
        leaf_level=leaf,
        transfers=tuple(SimpleNamespace(parent_level=i) for i in edges),
    )
    partition: Any = None
    with pytest.raises(ValueError, match="sampled hierarchy"):
        runtime._upload_sampled_hierarchy(hierarchy, partition=partition, k=1, cupy=np)


def test_full_domain_filter_borrows_validated_pairs_without_device_work() -> None:
    class NoFilter:
        def __getattr__(self, name: str) -> Any:
            if name in ("nonzero", "searchsorted", "minimum"):
                raise AssertionError("Full-domain filter must not dispatch device work")
            return getattr(np, name)

    src = np.array([1, 3, 4], dtype=np.int32)
    dst = np.array([0, 1, 2], dtype=np.int32)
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
    queries = np.array([0, 5, 9], dtype=np.int32)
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


def test_sorted_chunk_partition_skips_pair_sort() -> None:
    class NoPairSort:
        def __getattr__(self, name: str) -> Any:
            if name in ("argsort", "unique"):
                raise AssertionError("Increasing query rows need no pair sorting")
            if name == "asnumpy":
                return np.asarray
            return getattr(np, name)

    ids = np.array([0, 2, 4, 6, 8, 10], dtype=np.int32)
    queries = np.array([0, 4, 6, 10], dtype=np.int32)
    paired = np.array([3, 5, 7, 9], dtype=np.int32)
    partitions = runtime._partition_local_pairs_by_compact_unique_chunks(
        unique_ids_sorted=ids,
        query_ids=queries,
        paired_rows=paired,
        chunk_size=2,
        cupy=NoPairSort(),
    )
    actual: list[tuple[int, int]] = []
    for chunk, (local_rows, paired_rows) in partitions.items():
        actual.extend(
            zip((ids[2 * chunk + local_rows]).tolist(), paired_rows.tolist(), strict=True)
        )
    assert sorted(actual) == sorted(zip(queries.tolist(), paired.tolist(), strict=True))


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


@pytest.mark.parametrize(
    "offsets,particles,message",
    [
        ([0, 2, 2, 3], [0, 1, 2], "nonempty leaves"),
        ([0, 2, 4], [0, 1, 2], "offsets index out of bounds"),
        ([0, 2, 3], [0, 1, 1], "every particle exactly once"),
        ([0, 2, 3], [0, 1, 2**32], "indices index out of bounds"),
        ([0, 2, 2**32 + 3], [0, 1, 2], "offsets index out of bounds"),
    ],
)
def test_host_partition_rejects_malformed_packed_rows(offsets, particles, message):
    from types import SimpleNamespace

    cache: Any = SimpleNamespace(
        n_particles=3,
        leaf_particle_offsets=np.array(offsets, dtype=np.int64),
        leaf_particle_indices=np.array(particles, dtype=np.int64),
        near_positions_flat=np.zeros(9),
    )
    with pytest.raises(ValueError, match=message):
        runtime._partition_from_host_cache(cache)


@pytest.mark.parametrize("particles", [[1, 0], [0, 2], [0, 2**32]])
def test_leaf_groups_must_match_canonical_particle_rows(particles):
    from types import SimpleNamespace

    partition = runtime.CuPyMLFMMPartitionData(
        np.array([0, 2, 3], dtype=np.int32), np.array([0, 1, 2], dtype=np.int32)
    )
    group: Any = SimpleNamespace(
        occupancy=2,
        leaf_ids=np.array([0]),
        particle_indices=np.array([particles], dtype=np.int64),
        pair_deltas=np.zeros((1, 2, 3)),
    )
    with pytest.raises(ValueError, match=r"leaf group particle indices|Leaf group particles"):
        runtime._upload_leaf_groups((group,), partition=partition, cupy=np)


def test_valid_leaf_groups_match_packed_partition():
    from types import SimpleNamespace

    partition = runtime.CuPyMLFMMPartitionData(
        np.array([0, 2, 3], dtype=np.int32), np.array([0, 2, 1], dtype=np.int32)
    )
    groups: Any = (
        SimpleNamespace(
            occupancy=1,
            leaf_ids=np.array([1]),
            particle_indices=np.array([[1]]),
            pair_deltas=np.zeros((1, 1, 3)),
        ),
        SimpleNamespace(
            occupancy=2,
            leaf_ids=np.array([0]),
            particle_indices=np.array([[0, 2]]),
            pair_deltas=np.zeros((1, 2, 3)),
        ),
    )
    uploaded = runtime._upload_leaf_groups(groups, partition=partition, cupy=np)
    for group, original in zip(uploaded, groups, strict=True):
        np.testing.assert_array_equal(group.particle_indices, original.particle_indices)
        assert group.particle_indices.dtype == np.int32


@pytest.mark.parametrize(
    "source,target,message",
    [
        ([0], [1], "near dst index out of bounds"),
        ([2**32], [0], "near src index out of bounds"),
        ([0], [], "size mismatch"),
    ],
)
def test_near_schedule_rejects_bad_indices_before_upload(source, target, message):
    from types import SimpleNamespace

    partition = runtime.CuPyMLFMMPartitionData(
        np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int32)
    )
    cache: Any = SimpleNamespace(
        near_src_leaf_indices=np.array(source, dtype=np.int64),
        near_dst_leaf_indices=np.array(target, dtype=np.int64),
    )
    with pytest.raises(ValueError, match=message):
        runtime._upload_exact_near_pair_data_from_host_cache(cache, partition=partition, cupy=np)


@pytest.mark.parametrize("chunk_size", [2, 8])
def test_single_filtered_batch_is_already_the_compact_union(chunk_size):
    class NoUnion:
        def __getattr__(self, name: str) -> Any:
            if name in ("unique", "searchsorted", "argsort"):
                raise AssertionError("One monotone batch is already the compact union")
            if name == "asnumpy":
                return np.asarray
            return getattr(np, name)

    src = np.array([0, 3, 5, 9], dtype=np.int32)
    dst = np.array([0, 1, 2, 4], dtype=np.int32)
    src.flags.writeable = dst.flags.writeable = False
    union, schedules = runtime._build_compact_streamed_schedules(
        batches=(("offset", src, dst),),
        destination_id_groups=(range(5),),
        chunk_size=chunk_size,
        cupy=NoUnion(),
        n_destination_rows=5,
    )
    np.testing.assert_array_equal(union, src)
    assert np.shares_memory(union, src)
    [(tag, partitions)] = schedules[0]
    assert tag == "offset"
    for chunk, (rows, paired) in partitions.items():
        start = chunk * chunk_size
        stop = start + len(rows)
        np.testing.assert_array_equal(union[start + rows], src[start:stop])
        np.testing.assert_array_equal(paired, dst[start:stop])
    if chunk_size >= len(src):
        assert np.shares_memory(partitions[0][1], dst)


def test_grouped_upload_rejects_nonvector_indices() -> None:
    with pytest.raises(ValueError, match="1D index array"):
        runtime._upload_sorted_index_batch(
            np.array([[0, 1]]),
            np.array([0, 1]),
            cupy=np,
            name="batch",
            n_source_rows=2,
            n_destination_rows=2,
        )


@pytest.mark.parametrize("kind", ["missing", "extra", "matrix", "short"])
def test_sampled_vectors_match_schedule_keys_and_shape(kind: str) -> None:
    from types import SimpleNamespace

    offset = (2, 0, 0)
    grid = runtime.DirectionalGridShape(order=1, n_alpha=4, n_beta=2)
    vectors = {offset: np.ones(8, dtype=np.complex128)}
    if kind == "missing":
        vectors.clear()
    elif kind == "extra":
        vectors[(3, 0, 0)] = np.ones(8, dtype=np.complex128)
    elif kind == "matrix":
        vectors[offset] = np.ones((2, 4), dtype=np.complex128)
    else:
        vectors[offset] = np.ones(7, dtype=np.complex128)
    level: Any = SimpleNamespace(
        level=2,
        grid=grid,
        far_offset_batches={offset: (np.array([0]), np.array([1]))},
        offset_diagonals=vectors,
    )
    with pytest.raises(ValueError, match=r"keys must match|must have shape"):
        runtime._upload_level(level, cupy=np)


@pytest.mark.gpu
@pytest.mark.parametrize("reciprocal", [True, False])
@pytest.mark.parametrize("reverse_first", [False, True])
def test_m2l_weight_storage_preserves_both_offset_diagonals(
    cupy_runtime, reciprocal: bool, reverse_first: bool
) -> None:
    cupy, _ = cupy_runtime
    grid = runtime.DirectionalGridShape(order=1, n_alpha=4, n_beta=3)
    offset, opposite = (2, 0, 0), (-2, 0, 0)
    indices = np.arange(grid.n_directions, dtype=float)
    values = indices + 1j * (indices + 1) ** 2
    reverse = np.roll(values.reshape(4, 3)[:, ::-1], 2, axis=0).reshape(-1)
    if not reciprocal:
        reverse = reverse.copy()
        reverse[1] += 0.25 + 0.5j
    diagonals = {offset: values, opposite: reverse}
    if reverse_first:
        diagonals = dict(reversed(tuple(diagonals.items())))
    host = runtime.CuPyHostLevelData(
        level=2,
        n_boxes=2,
        translator_order=1,
        grid=grid,
        far_offset_batches={
            offset: (np.array([0]), np.array([1])),
            opposite: (np.array([1]), np.array([0])),
        },
        offset_diagonals=diagonals,
    )
    weights = runtime._upload_level(host, cupy=cupy).offset_diagonals
    assert (weights[offset].values is weights[opposite].values) == reciprocal
    rows = cupy.array([0], dtype=cupy.int32)
    shape = (1, 2, grid.n_directions, 2)
    for key, diagonal in diagonals.items():
        for conjugate in (False, True):
            target = cupy.zeros(shape, dtype=cupy.complex128)
            runtime._weighted_gather_add_complex128(
                target,
                rows,
                cupy.ones_like(target),
                rows,
                weights[key],
                cupy=cupy,
                conjugate_weights=conjugate,
            )
            expected = diagonal.conj() if conjugate else diagonal
            np.testing.assert_array_equal(
                cupy.asnumpy(target), np.broadcast_to(expected[None, None, :, None], shape)
            )


@pytest.mark.parametrize("kind", ["directions", "basis"])
def test_leaf_boundary_rejects_malformed_native_array_shape(kind: str) -> None:
    grid = runtime.DirectionalGridShape(order=1, n_alpha=4, n_beta=2)
    directions = np.ones((8, 2 if kind == "directions" else 3))
    basis = np.ones((2, 8, 5 if kind == "basis" else 6), dtype=np.complex128)
    with pytest.raises(ValueError, match=f"leaf {kind}"):
        runtime._upload_leaf_boundary(
            grid=grid, source_order=1, basis=basis, directions=directions, k=1, cupy=np
        )


def test_leaf_boundary_rejects_noncanonical_circular_basis() -> None:
    grid = runtime.DirectionalGridShape(order=1, n_alpha=4, n_beta=2)
    # Correct shape, but the second polarization block of c- has the wrong sign.
    basis = np.ones((2, 8, 6), dtype=np.complex128)
    with pytest.raises(ValueError, match="circular polarization symmetry"):
        runtime._upload_leaf_boundary(
            grid=grid, source_order=1, basis=basis, directions=np.ones((8, 3)), k=1, cupy=np
        )


@pytest.mark.parametrize("receive", [False, True])
def test_paired_leaf_kernels_reject_odd_mode_width(receive: bool) -> None:
    from pyceles.core.operators import mlfmm_leaf_cupy

    # Shape-consistent but not two complete polarization blocks. Reject on
    # host metadata before an empty launch or the native half-mode loop.
    states = np.empty((1, 5, 1), dtype=np.complex128)
    fields = np.empty((1, 2, 8, 1), dtype=np.complex128)
    rows = np.zeros(0, dtype=np.int32)
    kwargs: dict[str, Any] = dict(
        group_rows=rows,
        indices=rows[:, None],
        deltas=np.empty((0, 3)),
        occupancy=1,
        basis=np.empty((2, 8, 5), dtype=np.complex128),
        directions=np.empty((8, 3)),
        k=1,
        cupy=np,
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        if receive:
            mlfmm_leaf_cupy.receive_particle_directions(
                fields, incoming_rows=rows, out=states, **kwargs
            )
        else:
            mlfmm_leaf_cupy.emit_particle_directions(states, target_rows=rows, out=fields, **kwargs)


@pytest.mark.parametrize("nrhs", [1, 3])
@pytest.mark.parametrize("case", ["fit", "source", "fresh", "single", "stack", "ledger"])
def test_leaf_cache_reservation_respects_budget_boundaries(nrhs: int, case: str) -> None:
    from types import SimpleNamespace

    row_bytes = 8 * 2 * np.dtype(np.complex128).itemsize * nrhs
    payload = 64 * row_bytes
    # One array remains for streaming. A three-array chunk fits 21 rows.
    largest = 21 * row_bytes
    source = 2 * payload - int(case == "source")
    fresh = payload + largest - int(case == "fresh")
    leaf: Any = SimpleNamespace(
        n_boxes=64,
        grid=runtime.DirectionalGridShape(order=1, n_alpha=4, n_beta=2),
        transfer_scratch_directions=0,
    )
    # A parent row fits, but the stack requires 3 * (21 + 1) > 64.
    parent: Any = SimpleNamespace(
        n_boxes=8,
        grid=runtime.DirectionalGridShape(order=1, n_alpha=84 if case == "stack" else 4, n_beta=2),
        transfer_scratch_directions=0,
    )
    hierarchy: Any = SimpleNamespace(
        leaf_level=3,
        hf_start_level=3 if case == "single" else 2,
        levels={3: leaf} if case == "single" else {2: parent, 3: leaf},
    )
    plan = runtime._StreamedFarMemoryPlan(
        device_limit_bytes=8 * payload,
        active_used_bytes_before_far=payload,
        stream_transient_budget_bytes=3 * payload - int(case == "ledger"),
        frontier_bytes_budget=payload,
        source_outgoing_bytes_budget=source,
        unmodeled_temp_reserve_bytes=4 * payload,
        pool_limit_bytes=8 * payload,
        pool_limit_applied=False,
        source_outgoing_budget_clipped=False,
        largest_single_allocation_bytes=payload,
        guaranteed_fresh_allocation_bytes=fresh,
    )
    resolved = runtime._reserve_outgoing_level(
        plan, hierarchy=hierarchy, nrhs=nrhs, explicit_source_budget=None
    )
    if case != "fit":
        assert resolved is plan
        return
    assert resolved.leaf_outgoing_bytes == payload
    assert resolved.source_outgoing_bytes_budget + resolved.leaf_outgoing_bytes == source
    assert resolved.frontier_bytes_budget == plan.frontier_bytes_budget
    assert resolved.largest_single_allocation_bytes == payload
    assert resolved.guaranteed_fresh_allocation_bytes == fresh


@pytest.mark.parametrize("nrhs", [1, 3])
def test_intermediate_reuse_preserves_source_and_fits_frontier(nrhs: int) -> None:
    from types import SimpleNamespace

    row = 8 * 2 * np.dtype(np.complex128).itemsize * nrhs
    hierarchy: Any = SimpleNamespace(
        hf_start_level=2,
        leaf_level=5,
        levels={
            idx: SimpleNamespace(
                n_boxes=count,
                grid=runtime.DirectionalGridShape(order=1, n_alpha=4, n_beta=2),
                transfer_scratch_directions=0,
            )
            for idx, count in enumerate((2, 4, 8, 128), start=2)
        },
    )

    def choose(frontier: int, fresh: int, *, explicit: bool = False) -> int | None:
        plan = runtime._StreamedFarMemoryPlan(
            device_limit_bytes=128 * row,
            active_used_bytes_before_far=32 * row,
            stream_transient_budget_bytes=frontier + 32 * row,
            frontier_bytes_budget=frontier,
            source_outgoing_bytes_budget=32 * row,
            unmodeled_temp_reserve_bytes=64 * row - frontier,
            pool_limit_bytes=0,
            pool_limit_applied=False,
            source_outgoing_budget_clipped=False,
            largest_single_allocation_bytes=10 * row,
            guaranteed_fresh_allocation_bytes=fresh,
        )
        resolved = runtime._reserve_outgoing_level(
            plan,
            hierarchy=hierarchy,
            nrhs=nrhs,
            explicit_source_budget=32 * row if explicit else None,
        )
        assert resolved.source_outgoing_bytes_budget == plan.source_outgoing_bytes_budget
        assert resolved.frontier_bytes_budget == frontier
        assert resolved.leaf_outgoing_bytes == 0
        idx = resolved.resident_level
        if idx is None:
            assert resolved.frontier_reuse_bytes == 0
        else:
            assert resolved.frontier_reuse_bytes == hierarchy.levels[idx].n_boxes * row
            # The selection proof must agree with the actual frontier-cap
            # policy at every ancestor, not just at the resident level.
            remaining = frontier
            for depth in range(hierarchy.hf_start_level, idx + 1):
                current = hierarchy.levels[depth]
                cap = runtime._forward_frontier_box_cap(
                    levels=hierarchy.levels,
                    level_idx=depth,
                    leaf_level=hierarchy.leaf_level,
                    nrhs=nrhs,
                    bytes_budget=remaining,
                )
                assert cap >= current.n_boxes
                remaining -= runtime._level_directional_bytes(current, nrhs)
            assert remaining >= resolved.frontier_reuse_bytes
        return idx

    # Two ancestors, plus incoming and outgoing rows at the chosen level.
    assert choose(22 * row, 18 * row) == 4
    assert choose(22 * row - 1, 18 * row) == 3
    assert choose(22 * row, 18 * row - 1) == 3
    assert choose(10 * row - 1, 18 * row) is None
    assert choose(22 * row, 14 * row - 1) is None
    assert choose(22 * row, 18 * row, explicit=True) is None


@pytest.mark.parametrize("raw_free_mib", [512, 4096, 5120])
def test_streamed_memory_budget_accounts_for_driver_free_memory(raw_free_mib: int) -> None:
    mib = 1024**2
    snapshot = runtime.CuPyAllocatorSnapshot(
        raw_free_bytes=raw_free_mib * mib,
        raw_total_bytes=8192 * mib,
        pool_used_bytes=2048 * mib,
        pool_total_bytes=3072 * mib,
        pool_free_bytes=1024 * mib,
        pool_limit_bytes=7680 * mib,
        effective_device_limit_bytes=7680 * mib,
        active_headroom_bytes=5632 * mib,
        guaranteed_fresh_allocation_bytes=min(raw_free_mib, 4608) * mib,
        pool_limit_applied=False,
        pool_trimmed_to_limit=False,
        pool_trimmed_for_fragmentation=False,
    )
    plan = runtime._streamed_far_memory_plan(
        snapshot=snapshot,
        explicit_source_budget=None,
        hf_start_incoming_bytes=128 * mib,
        full_level_incoming_bytes=4096 * mib,
    )
    available = min(5632, raw_free_mib + 1024) * mib
    assert plan.stream_transient_budget_bytes + plan.unmodeled_temp_reserve_bytes == available
    assert (
        plan.source_outgoing_bytes_budget + plan.frontier_bytes_budget
        <= plan.stream_transient_budget_bytes
    )


def test_leaf_cache_diagnostics_distinguish_views_and_gathers(monkeypatch) -> None:
    cached = np.arange(36, dtype=np.complex128).reshape(6, 2, 3, 1)
    stats: dict[str, object] = {}
    peaks: list[bool] = []
    monkeypatch.setattr(runtime, "_record_stream_pool_peak", lambda *_: peaks.append(True))
    kwargs: dict[str, Any] = dict(
        levels={},
        transfer_by_parent={},
        leaf_groups=(),
        leaf_boundary=None,
        leaf_chunk_leaves=None,
        cached_outgoing={3: cached},
        streamed_far_chunk_bytes_budget=0,
        outgoing_bytes_in_flight=0,
        level_idx=3,
        leaf_level=3,
        x_states=None,
        nrhs=1,
        cupy=np,
        stream_stats=stats,
    )
    view = runtime._build_outgoing_subset_streamed(
        box_ids_sorted=range(1, 4), build_reason="parent_transfer", **kwargs
    )
    gathered = runtime._build_outgoing_subset_streamed(
        box_ids_sorted=np.array([0, 5]), build_reason="same_level_far", **kwargs
    )
    assert np.shares_memory(view, cached)
    assert not np.shares_memory(gathered, cached)
    np.testing.assert_array_equal(view, cached[1:4])
    np.testing.assert_array_equal(gathered, cached[[0, 5]])
    sizes: Any = stats["work_sizes_by_level"]
    level = sizes["3"]
    assert level["leaf_cache_hit_boxes"]["sum"] == 5
    assert level["leaf_cache_hit_boxes_parent_transfer"]["sum"] == 3
    assert level["leaf_cache_hit_boxes_same_level_far"]["sum"] == 2
    assert level["leaf_cache_gather_boxes"]["sum"] == 2
    assert "outgoing_build_boxes" not in level
    assert peaks == [True]


@pytest.mark.parametrize("kind", ["phase", "phase_keys", "factor"])
def test_transfer_upload_checks_parent_phase_and_both_grid_axes(kind: str) -> None:
    from types import SimpleNamespace

    shift = (0, 0, 0)
    parent = runtime.DirectionalGridShape(order=1, n_alpha=4, n_beta=2)
    child = runtime.DirectionalGridShape(order=2, n_alpha=6, n_beta=3)
    # The malformed azimuth/polar factors below preserve the flattened
    # source/target sizes but exchange their angular axes.
    a_shape = (1, 3) if kind == "factor" else (2, 3)
    b_shape = (4, 3) if kind == "factor" else (2, 3)
    phases = {shift: np.ones(8)}
    if kind != "phase_keys":
        phases[(1, 1, 1)] = np.ones(18 if kind == "phase" else 8)
    transfer: Any = SimpleNamespace(
        parent_level=0,
        child_level=1,
        batches_by_shift={shift: (np.array([0]), np.array([0]))},
        phase_by_octant=phases,
        interpolation=runtime.DirectionalTransfer(
            np.ones(a_shape), np.ones(a_shape), np.ones(b_shape), np.ones(b_shape)
        ),
    )
    levels: Any = {
        0: SimpleNamespace(n_boxes=1, grid=parent),
        1: SimpleNamespace(n_boxes=1, grid=child),
    }
    with pytest.raises(
        ValueError, match=r"must have shape|keys must match|both adjacent angular grids"
    ):
        runtime._upload_transfer(transfer, levels=levels, cupy=np)


def test_device_runtime_and_near_workspace_use_prepared_metadata() -> None:
    from types import SimpleNamespace

    near: Any = SimpleNamespace(
        positions=np.zeros(9),
        near_dtype=np.dtype(np.complex64),
        dst_leaf_indices=np.array([0], dtype=np.int32),
    )
    boundary: Any = SimpleNamespace(k=1.5 + 0.1j)
    level: Any = SimpleNamespace(n_boxes=2)
    hierarchy = runtime.CuPyMLFMMSampledData(
        source_order=1,
        boundary=boundary,
        levels={2: level},
        transfers={},
        leaf_level=2,
        leaf_groups=(),
    )
    prepared = runtime.CuPyMLFMMPreparedData(near_pairs=near, hierarchy=hierarchy)
    coupling = runtime.CuPyMLFMMCouplingOperator(prepared_data=prepared)
    assert coupling.lmax == 1
    assert coupling.k == boundary.k
    assert prepared.stage == "single_level"
    assert hierarchy.hf_start_level == 2
    assert hierarchy.n_leaves == 2
    assert coupling.n_particles == 3
    assert coupling.near_dtype == np.dtype(np.complex64)
    assert coupling.dtype == np.dtype(np.complex128)
    workspace = runtime._ensure_exact_near_workspace(
        prepared, n_particles=3, nm=6, nrhs=2, cache={}, cupy=np
    )
    assert workspace.y_states.shape == (3, 6, 2)
    assert workspace.y_states.dtype == np.dtype(np.complex64)


def test_host_partition_requires_flat_native_positions():
    from types import SimpleNamespace

    cache: Any = SimpleNamespace(
        n_particles=1,
        leaf_particle_offsets=np.array([0, 1]),
        leaf_particle_indices=np.array([0]),
        near_positions_flat=np.zeros((1, 3)),
    )
    with pytest.raises(ValueError, match="flat array"):
        runtime._partition_from_host_cache(cache)


def test_reciprocal_batches_share_validated_device_index_storage() -> None:
    class UploadCopy:
        int32 = np.int32
        copies = 0

        def asarray(self, values: Any, *, dtype: Any) -> Any:
            self.copies += 1
            return np.array(values, dtype=dtype, copy=True)

    src = np.array([0, 2], dtype=np.int32)
    dst = np.array([1, 3], dtype=np.int32)
    host = runtime._copy_batches_host({(2, 0, 0): (src, dst), (-2, 0, 0): (dst, src)})
    cupy = UploadCopy()
    uploaded = runtime._upload_offset_batches(
        host, cupy=cupy, name="reciprocal", n_source_rows=4, n_destination_rows=4
    )
    first, second = uploaded.values()
    assert cupy.copies == 2
    assert first.src_indices is second.dst_indices
    assert first.dst_indices is second.src_indices
    with pytest.raises(ValueError, match="index out of bounds"):
        runtime._upload_offset_batches(
            host, cupy=cupy, name="reciprocal", n_source_rows=3, n_destination_rows=4
        )

    # Do not silently repair a malformed independently stored opposite batch.
    host[(-2, 0, 0)] = (dst[::-1].copy(), src.copy())
    with pytest.raises(ValueError, match="strictly increasing"):
        runtime._upload_offset_batches(
            host, cupy=cupy, name="reciprocal", n_source_rows=4, n_destination_rows=4
        )
