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


@pytest.mark.parametrize("kind", ["add", "weighted", "gather"])
def test_validated_accumulation_skips_only_bounds_reductions(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    source = np.arange(24, dtype=np.complex128).reshape(4, 2, 3, 1)
    src = np.array([3, 1], dtype=np.int32)
    dst = np.array([2, 0], dtype=np.int32)
    weights = np.array([1j, 2, -3j], dtype=np.complex128)
    values = source[src]
    target = np.zeros((3, 2, 3, 1), dtype=np.complex128)
    launches: list[Any] = []

    def launch(_grid: Any, _block: Any, args: Any) -> None:
        launches.append(args)
        if kind == "add":
            _, width, rows, data, out = args
            out.reshape(-1, width)[rows] += data.reshape(-1, width)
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
        if kind == "add":
            runtime._add_at_complex128(output, rows, values, **kwargs)
        elif kind == "weighted":
            runtime._weighted_add_at_complex128(output, rows, values, weights, **kwargs)
        else:
            runtime._weighted_gather_add_complex128(output, rows, source, src, weights, **kwargs)

    factory = {
        "add": "_add_unique_complex128_raw_kernel",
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
    kwargs = dict(src_indices=src, dst_indices=dst)
    expected = runtime._filter_batch_for_sorted_dst_ids(
        **kwargs, dst_ids_sorted=np.array(selection, dtype=np.int32), cupy=np
    )
    actual = runtime._filter_batch_for_sorted_dst_ids(
        **kwargs, dst_ids_sorted=selection, cupy=NoSearch()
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
