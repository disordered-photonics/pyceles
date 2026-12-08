"""Direct boundaries retain schedules and allocate only the states they use."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import pyceles.core.operators.mlfmm_cupy as runtime

pytestmark = [pytest.mark.unit, pytest.mark.fake_gpu]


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


@pytest.mark.parametrize("available_bytes", [500, 1000])
def test_depth_two_receiver_reserves_only_angular_states(
    monkeypatch: pytest.MonkeyPatch, available_bytes: int
) -> None:
    allocations: list[tuple[int, ...]] = []

    def allocate(shape: tuple[int, ...], *, dtype: Any) -> np.ndarray:
        allocations.append(shape)
        return np.empty(shape, dtype=dtype)

    cupy: Any = SimpleNamespace(
        complex128=np.complex128, int32=np.int32, empty=allocate, arange=np.arange
    )
    single: Any = SimpleNamespace(
        n_leaves=2,
        boundary=SimpleNamespace(grid=SimpleNamespace(n_directions=3)),
        leaf_groups=(),
        far_offset_batches={},
    )
    prepared: Any = SimpleNamespace(single_level=single)
    monkeypatch.setattr(runtime, "cupy_allocator_snapshot", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(runtime, "cupy_guarded_available_bytes", lambda _snapshot: available_bytes)
    monkeypatch.setattr(runtime, "_emit_selected_leaves", lambda _states, **kwargs: kwargs["out"])
    received: list[tuple[np.ndarray, np.ndarray]] = []

    def receive(incoming: np.ndarray, ids: np.ndarray) -> None:
        received.append((incoming, ids))

    def apply() -> Any:
        return runtime._apply_single_level_far(
            prepared,
            np.empty((100, 6, 2), dtype=np.complex128),
            leaf_chunk_leaves=None,
            workspace=None,
            cupy=cupy,
            receive=receive,
        )

    # Two angular arrays need 768 bytes. A source-shaped particle accumulator
    # would exceed either budget; a rectangular receiver already owns its result.
    if available_bytes == 500:
        with pytest.raises(MemoryError, match="guarded device headroom"):
            apply()
        assert not allocations
        assert not received
    else:
        assert apply() is None
        assert allocations == [(2, 2, 3, 2), (2, 2, 3, 2)]
        assert len(received) == 1
        np.testing.assert_array_equal(received[0][1], [0, 1])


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
