"""Production numerical-plan contracts; independent physical reference below."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pyceles.core.lattice import RectangularLattice2D
from pyceles.core.periodic import PeriodicOptions, PeriodicSpec
from pyceles.core.periodic import ewald_policy as policy
from pyceles.core.periodic.ewald import (
    EwaldShellWorkspace,
    ewald_self_correction,
    ewald_structural_sums_2d_batch,
)
from pyceles.core.periodic.scalar import structural_sum_m_normalization
from pyceles.core.periodic.shells import PeriodicEwaldConvergenceError
from pyceles.core.periodic.structural import direct_structural_sums_2d


def _evaluate_probe(
    group: policy._Group,
    workspace: EwaldShellWorkspace,
    order: int,
    shells: policy._OptionalCounts,
    *,
    rtol: float,
    max_shells: int,
    tail_start: policy._Counts | None = None,
) -> policy._Probe:
    """Independent per-source control: observe the ordinary fixed/adaptive evaluator."""
    source = np.asarray(group[0], dtype=float)
    destinations = np.asarray(group[1], dtype=float)
    mass = np.zeros((len(destinations), order + 1), dtype=float)
    tails = np.zeros((2, *mass.shape), dtype=float)
    counts = [-1, -1]

    def observe(kind: str, shell: int, inc: np.ndarray) -> None:
        axis = 0 if kind == "real" else 1
        if axis == 1 and np.any(workspace.reciprocal_shell(shell).rayleigh_zero):
            raise FloatingPointError("Exact Rayleigh/Wood threshold in automatic Ewald probe")
        counts[axis] = shell
        norm = policy._degree_norm(inc)
        mass[:] += norm
        if tail_start is not None and shell > tail_start[axis]:
            tails[axis] += norm

    with np.errstate(all="ignore"):
        total = ewald_structural_sums_2d_batch(
            lmax_struct=(order + 1) // 2,
            structural_order=order,
            k=workspace.k,
            lattice=workspace.lattice,
            k_parallel=workspace.k_parallel,
            source=source,
            destinations=destinations,
            eta=workspace.eta,
            real_shells=shells[0],
            reciprocal_shells=shells[1],
            shell_tolerance=rtol,
            max_shells=max_shells,
            dtype=np.complex128,
            workspace=workspace,
            _observe_shell=observe,
        )
        # The first row is the regular self image. Apply precisely the same
        # central correction as the operator (including its contribution mass).
        correction = structural_sum_m_normalization(0) * ewald_self_correction(
            workspace.k, workspace.eta
        )
        total[0, 0, order] += correction
        mass[0, 0] += abs(correction)
        scale = rtol * (0.01 + policy._degree_norm(total))
        roundoff = float(np.max(policy._ROUNDOFF_FACTOR * mass / scale))
        real_tail = float(np.max(tails[0] / scale))
        reciprocal_tail = float(np.max(tails[1] / scale))
    if not (
        np.all(np.isfinite(total))
        and np.all(np.isfinite(mass))
        and np.all(np.isfinite(scale))
        and np.all(np.isfinite(tails))
        and all(math.isfinite(x) for x in (roundoff, real_tail, reciprocal_tail))
        and min(counts) >= 0
    ):
        raise FloatingPointError("Nonfinite Ewald conditioning probe")
    return policy._Probe(total, (counts[0], counts[1]), roundoff, (real_tail, reciprocal_tail))


def test_mixed_difference_scales_large_finite_degrees():
    a = np.full((1, 1, 32), complex(1e308, 1e308), dtype=np.complex128)
    b = a * 0.5
    assert policy._mixed_difference(a, b, 1.0) == pytest.approx(0.5)


def test_probe_groups_use_actual_source_point_band_and_self():
    sources = np.array([[0, 0, 0], [100, 40, 1000]], dtype=float)
    targets = np.array([[6, 5, 0], [12, 5, 1e-6], [18, 5, 1001], [6, 6, 500]])
    groups = policy._representative_groups(
        positions=sources,
        destinations=targets,
        lattice=RectangularLattice2D(300, 400),
        max_vertical_offset=2,
    )
    assert {source for source, _ in groups} == set(map(tuple, sources))
    for source, rows in groups:
        assert rows[0] == source
        assert all(abs(row[2] - source[2]) <= 2 for row in rows)
        assert all(row in set(map(tuple, targets)) for row in rows[1:])
    assert (12.0, 5.0, 1e-6) in groups[0][1]
    assert (18.0, 5.0, 1001.0) in groups[1][1]
    # In a tall two-particle system only the self rows are in the band.
    self_only = policy._representative_groups(
        positions=sources,
        destinations=None,
        lattice=RectangularLattice2D(300, 400),
        max_vertical_offset=2,
    )
    assert all(rows == (source,) for source, rows in self_only)


def test_fully_explicit_plan_bypasses_probes(monkeypatch):
    def reject(**kwargs):
        raise AssertionError("Fully explicit discretization must not run a probe")

    monkeypatch.setattr(policy, "_representative_groups", reject)
    plan = policy.resolve_ewald_plan(
        periodic=PeriodicSpec(
            RectangularLattice2D(500, 600),
            PeriodicOptions(
                eta=0.002,
                real_shells=0,
                reciprocal_shells=50,
                max_shells=1,
            ),
        ),
        k=0.01,
        k_parallel=np.zeros(2),
        positions=np.zeros((1, 3)),
        structural_order=3,
    )
    assert plan == policy.EwaldPlan(0.002, 0, 50, 3)


def test_core_cache_clear_releases_ewald_plans(monkeypatch):
    from pyceles.core import clear_caches

    expected = policy.EwaldPlan(0.002, 2, 3, 1)
    monkeypatch.setattr(policy, "_resolve_candidate", lambda **kwargs: (expected, ()))
    policy._resolve_plan_cached(
        groups=(),
        lattice=RectangularLattice2D(500, 600),
        k=0.01,
        k_parallel=(0.0, 0.0),
        order=1,
        eta=0.002,
        explicit=(None, None),
        rtol=1e-10,
        max_shells=32,
    )
    assert policy._resolve_plan_cached.cache_info().currsize
    clear_caches()
    assert policy._resolve_plan_cached.cache_info().currsize == 0


def test_automatic_probe_rejects_exact_reciprocal_pole():
    origin = (0.0, 0.0, 0.0)
    workspace = EwaldShellWorkspace(
        RectangularLattice2D(5, 6),
        1.0,
        np.array([1.0, 0.0]),
        1.0,
    )
    with pytest.raises(FloatingPointError, match="Rayleigh/Wood"):
        policy._ProbeHistory(
            ((origin, (origin,)),), workspace, 0, rtol=1e-10, max_shells=32
        ).evaluate((1, 1))


def _candidate_kwargs():
    origin = (0.0, 0.0, 0.0)
    return dict(
        groups=((origin, (origin,)), ((1.0, 0.0, 0.0), ((1.0, 0.0, 0.0),))),
        lattice=RectangularLattice2D(500, 600),
        k=0.01,
        k_parallel=(0.0, 0.0),
        order=3,
        eta=0.002,
        explicit=(None, None),
        rtol=1e-10,
        max_shells=32,
    )


def _mock_candidate_probe(monkeypatch, probe):
    class History:
        def __init__(self, groups, workspace, order, **kw):
            self.groups = groups
            self.workspace = workspace
            self.order = order
            self.kw = kw

        def evaluate(self, shells, tail_start=None):
            return [
                probe(group, self.workspace, self.order, shells, tail_start=tail_start, **self.kw)
                for group in self.groups
            ]

    monkeypatch.setattr(policy, "_ProbeHistory", History)


def test_candidate_resolves_independent_tails_across_all_groups(monkeypatch):
    seen = []
    total = np.ones((1, 4, 7), dtype=complex)

    def probe(group, workspace, order, shells, *, rtol, max_shells, tail_start=None):
        assert order == 3
        if shells == (None, None):
            counts = (2, 3) if group[0][0] == 0 else (4, 2)
            return policy._Probe(total, counts, 0.0, (0.0, 0.0))
        if tail_start is not None and group[0][0] == 0:
            seen.append((tail_start, shells))
        tail = 1.0 if tail_start is not None and shells[0] <= 5 else 0.0
        return policy._Probe(total, shells, 0.0, (tail, 0.0))

    _mock_candidate_probe(monkeypatch, probe)
    monkeypatch.setattr(policy, "_PADDING", (1, 1))
    plan, _ = policy._resolve_candidate(**_candidate_kwargs())
    assert seen == [((4, 3), (5, 4)), ((5, 3), (6, 4)), ((6, 4), (7, 5))]
    assert plan.shells == (5, 3)
    with pytest.raises(PeriodicEwaldConvergenceError, match="padding exceeds"):
        policy._resolve_candidate(**{**_candidate_kwargs(), "max_shells": 6})


def test_candidate_preserves_one_explicit_window(monkeypatch):
    total = np.ones((1, 4, 7), dtype=complex)

    def probe(group, workspace, order, shells, *, rtol, max_shells, tail_start=None):
        assert shells[0] == 50
        if tail_start is not None:
            assert tail_start[0] == 50
        return policy._Probe(total, (50, 3 if shells[1] is None else shells[1]), 0.0, (0.0, 0.0))

    _mock_candidate_probe(monkeypatch, probe)
    plan, _ = policy._resolve_candidate(**{**_candidate_kwargs(), "explicit": (50, None)})
    assert plan.shells == (50, 3)


def test_candidate_returns_certified_window_and_its_own_probe_values(monkeypatch):
    def probe(group, workspace, order, shells, *, rtol, max_shells, tail_start=None):
        counts = (3, 4) if shells == (None, None) else shells
        total = np.full((1, 4, 7), counts[0] + 1j * counts[1])
        return policy._Probe(total, counts, 0.0, (0.0, 0.0))

    _mock_candidate_probe(monkeypatch, probe)
    monkeypatch.setattr(policy, "_mixed_difference", lambda a, b, rtol: 0.0)
    plan, values = policy._resolve_candidate(**_candidate_kwargs())
    assert plan.shells == (3, 4)
    assert all(np.all(value == 3 + 4j) for value in values)


def test_candidate_checks_change_across_both_padding_bands(monkeypatch):
    def probe(group, workspace, order, shells, *, rtol, max_shells, tail_start=None):
        counts = (3, 3) if shells == (None, None) else shells
        total = np.full((1, 4, 7), counts[0], dtype=complex)
        return policy._Probe(total, counts, 0.0, (0.0, 0.0))

    def difference(a, b, rtol):
        # Each successive band passes, but the first pair together does not.
        return 0.4 if a.flat[0].real == 3 and b.flat[0].real == 5 else 0.2

    _mock_candidate_probe(monkeypatch, probe)
    monkeypatch.setattr(policy, "_mixed_difference", difference)
    monkeypatch.setattr(policy, "_PADDING", (1, 1))
    plan, _ = policy._resolve_candidate(**_candidate_kwargs())
    assert plan.shells == (5, 5)


def test_candidate_rejects_mass_even_with_quiet_tails(monkeypatch):
    total = np.ones((1, 4, 7), dtype=complex)

    def probe(group, workspace, order, shells, *, rtol, max_shells, tail_start=None):
        counts = (3 if shells[0] is None else shells[0], 3 if shells[1] is None else shells[1])
        return policy._Probe(total, counts, 0.26, (0.0, 0.0))

    _mock_candidate_probe(monkeypatch, probe)
    with pytest.raises(FloatingPointError, match="conditioning margin"):
        policy._resolve_candidate(**_candidate_kwargs())


@pytest.mark.parametrize("height", [100.0, 1e15])
def test_batched_fixed_probes_preserve_individual_results(height):
    groups = (
        ((10.0, 20.0, height), ((10.0, 20.0, height), (50.0, 30.0, height + 0.125))),
        ((-30.0, 10.0, height), ((-30.0, 10.0, height), (10.0, -40.0, height + 2.0))),
    )
    workspace = EwaldShellWorkspace(
        RectangularLattice2D(430, 470), 0.011 + 0.0001j, np.array([0.0012, -0.0007]), 0.02
    )
    separate = [
        _evaluate_probe(group, workspace, 3, (3, 4), rtol=1e-10, max_shells=32, tail_start=(2, 3))
        for group in groups
    ]
    batched = policy._ProbeHistory(groups, workspace, 3, rtol=1e-10, max_shells=32).evaluate(
        (3, 4), (2, 3)
    )
    for actual, expected in zip(batched, separate, strict=True):
        np.testing.assert_allclose(actual.total, expected.total, rtol=2e-13, atol=1e-13)
        assert actual.counts == expected.counts
    assert max(p.roundoff for p in batched) == pytest.approx(max(p.roundoff for p in separate))
    for axis in (0, 1):
        assert max(p.tails[axis] for p in batched) == pytest.approx(
            max(p.tails[axis] for p in separate)
        )


def test_adaptive_probe_matches_same_fixed_shells():
    group = ((0.0, 0.0, 0.0), ((0.0, 0.0, 0.0), (60.0, 17.0, 20.0)))
    workspace = EwaldShellWorkspace(
        RectangularLattice2D(430, 470), 0.011 + 0.001j, np.array([0.0012, -0.0007]), 0.02
    )
    pilot = _evaluate_probe(group, workspace, 3, (None, None), rtol=1e-10, max_shells=32)
    fixed = _evaluate_probe(group, workspace, 3, pilot.counts, rtol=1e-10, max_shells=32)
    np.testing.assert_array_equal(pilot.total, fixed.total)


def test_ladder_never_bridges_rejected_split_and_uses_cost(monkeypatch):
    # The outer neighbours are deliberately rejected too.
    monkeypatch.setattr(policy, "default_ewald_eta", lambda _: 1.0)
    monkeypatch.setattr(policy, "_candidate_ewald_etas", lambda **kw: (1.0, 2.0, 3.0))
    fail_middle = True
    total = np.ones((1, 4, 7), complex)

    def candidate(**kwargs):
        eta = kwargs["eta"]
        if eta not in (1.0, 2.0, 3.0) or (eta == 2.0 and fail_middle):
            raise FloatingPointError("Poor conditioning")
        n = {1.0: 6, 2.0: 4, 3.0: 5}[eta]
        return policy.EwaldPlan(eta, n, n, kwargs["order"]), (total, total)

    monkeypatch.setattr(policy, "_resolve_candidate", candidate)
    kwargs = {**_candidate_kwargs(), "eta": None}
    policy._resolve_plan_cached.cache_clear()
    try:
        with pytest.raises(PeriodicEwaldConvergenceError, match="adjacent conditioned splits"):
            policy._resolve_plan_cached(**kwargs)
        fail_middle = False
        assert policy._resolve_plan_cached(**kwargs).eta == 2.0
    finally:
        policy._resolve_plan_cached.cache_clear()


@pytest.mark.parametrize("score, expected_eta", [(0.20, 1.0), (0.30, 2.0)])
def test_ladder_requires_cross_split_agreement_before_minimizing_cost(
    monkeypatch, score, expected_eta
):
    monkeypatch.setattr(policy, "default_ewald_eta", lambda _: 1.0)
    monkeypatch.setattr(policy, "_candidate_ewald_etas", lambda **kw: (1.0, 2.0, 3.0))

    def candidate(**kwargs):
        eta = kwargs["eta"]
        if eta not in (1.0, 2.0, 3.0):
            raise FloatingPointError("Outside feasible interval")
        total = np.zeros((1, 4, 7), dtype=complex)
        total[0, 0, 3] = 1.0 + (score * 1.01 * kwargs["rtol"] if eta == 1.0 else 0.0)
        # The cheapest candidate passes its own checks but may disagree with
        # its neighbour. The two more expensive candidates always agree.
        shells = int(eta) + 1
        return policy.EwaldPlan(eta, shells, shells, kwargs["order"]), (total, total)

    monkeypatch.setattr(policy, "_resolve_candidate", candidate)
    policy._resolve_plan_cached.cache_clear()
    try:
        plan = policy._resolve_plan_cached(**{**_candidate_kwargs(), "eta": None})
        assert plan.eta == expected_eta
    finally:
        policy._resolve_plan_cached.cache_clear()


def test_ladder_refines_around_isolated_passing_split(monkeypatch):
    monkeypatch.setattr(policy, "default_ewald_eta", lambda _: 1.0)
    monkeypatch.setattr(policy, "_candidate_ewald_etas", lambda **kw: (1.0, 2.0, 4.0))
    total = np.ones((1, 4, 7), complex)

    def candidate(**kwargs):
        eta = kwargs["eta"]
        if not 1.9 <= eta <= 3.0:
            raise FloatingPointError("Outside feasible interval")
        return policy.EwaldPlan(eta, 4, 4, kwargs["order"]), (total,)

    monkeypatch.setattr(policy, "_resolve_candidate", candidate)
    policy._resolve_plan_cached.cache_clear()
    try:
        plan = policy._resolve_plan_cached(**{**_candidate_kwargs(), "eta": None})
        assert plan.eta == 2.0
    finally:
        policy._resolve_plan_cached.cache_clear()


def test_plan_cache_uses_geometry_degree_and_complete_policy(monkeypatch):
    calls = []

    def candidate(**kwargs):
        calls.append(kwargs)
        return policy.EwaldPlan(kwargs["eta"], 4, 8, kwargs["order"]), ()

    monkeypatch.setattr(policy, "_resolve_candidate", candidate)
    periodic = PeriodicSpec(RectangularLattice2D(500, 600), PeriodicOptions(eta=0.002))
    kwargs: dict[str, Any] = dict(
        periodic=periodic,
        k=0.01,
        k_parallel=np.zeros(2),
        positions=np.array([[0, 0, 0], [30, 40, 10]]),
        structural_order=3,
    )
    policy._resolve_plan_cached.cache_clear()
    try:
        first = policy.resolve_ewald_plan(**kwargs)
        assert (
            policy.resolve_ewald_plan(**{**kwargs, "positions": kwargs["positions"].copy()})
            is first
        )
        assert len(calls) == 1
        assert policy.resolve_ewald_plan(**{**kwargs, "structural_order": 4}).structural_order == 4
        assert len(calls) == 2
        policy.resolve_ewald_plan(**{**kwargs, "destinations": np.array([[90, 90, 90]])})
        assert len(calls) == 3
    finally:
        policy._resolve_plan_cached.cache_clear()


@pytest.mark.parametrize("host_imag", [0.0, 0.001])
def test_observer_preserves_tables_and_uses_full_odd_degree(host_imag):
    group = ((0.0, 0.0, 0.0), ((0.0, 0.0, 0.0), (60.0, 17.0, 20.0)))
    workspace = EwaldShellWorkspace(
        RectangularLattice2D(430, 470), 0.011 + 1j * host_imag, np.array([0.0012, -0.0007]), 0.02
    )
    observed = _evaluate_probe(
        group, workspace, 3, (3, 4), rtol=1e-10, max_shells=32, tail_start=(2, 3)
    )
    from pyceles.core.periodic.ewald import (
        _add_self_correction_to_batched_sums,
        ewald_structural_sums_2d_batch,
    )

    expected = ewald_structural_sums_2d_batch(
        lmax_struct=2,
        structural_order=3,
        k=workspace.k,
        lattice=workspace.lattice,
        k_parallel=workspace.k_parallel,
        eta=workspace.eta,
        source=np.asarray(group[0]),
        destinations=np.asarray(group[1]),
        real_shells=3,
        reciprocal_shells=4,
    )
    _add_self_correction_to_batched_sums(
        expected, local_destination_index=0, k=workspace.k, eta=workspace.eta
    )
    np.testing.assert_array_equal(observed.total, expected)
    assert observed.counts == (3, 4)
    assert all(np.isfinite(observed.tails))


@pytest.mark.reference
@pytest.mark.parametrize("order", [6, 12])
def test_hardened_plan_against_heldout_absorbing_direct_images(order):
    # Recreate the recorded synthetic training/held-out geometry. The original
    # historical 31-pair dataset is not available in the repository.
    offsets = np.random.default_rng(20261214).uniform(-1400.0, 1400.0, (31, 3))
    offsets[:10, 2] = 0.0
    offsets[10:20, 2] = np.linspace(-0.02, 0.02, 10)
    offsets[20:, 2] = np.linspace(-400.0, 400.0, 11)
    offsets[0] = [120.0, 30.0, 0.0]
    lattice = RectangularLattice2D(3000, 3000)
    k = 2 * np.pi / 632.8 + 0.001j
    kp = np.zeros(2)
    origin = (0.0, 0.0, 0.0)
    plan = policy.resolve_ewald_plan(
        periodic=PeriodicSpec(lattice, PeriodicOptions(max_shells=48)),
        k=k,
        k_parallel=kp,
        positions=np.zeros((1, 3)),
        destinations=offsets[[0, 3, 7]],
        structural_order=order,
    )
    rows = (origin, tuple(offsets[9]), tuple(offsets[14]), tuple(offsets[25]))
    result = _evaluate_probe(
        (origin, rows),
        EwaldShellWorkspace(lattice, k, kp, plan.eta),
        order,
        plan.shells,
        rtol=1e-10,
        max_shells=48,
    ).total

    def reference(window):
        return np.stack(
            [
                direct_structural_sums_2d(
                    lmax=order // 2,
                    structural_order=order,
                    k=k,
                    lattice=lattice,
                    k_parallel=kp,
                    source=np.zeros(3),
                    destination=np.asarray(row),
                    window=window,
                    exclude_zero_shift=(i == 0),
                )
                for i, row in enumerate(rows)
            ]
        )

    small, large = reference(12), reference(18)
    # The independent reference must pass its own window check first.
    assert policy._mixed_difference(small, large, 1e-10) < 0.05
    assert policy._mixed_difference(result, large, 1e-10) <= 1.0


def test_resolver_deduplicates_self_only_preflight_groups(monkeypatch):
    seen = []

    def resolve(**kwargs):
        seen.append(kwargs["groups"])
        return policy.EwaldPlan(0.002, 4, 8, kwargs["order"])

    monkeypatch.setattr(policy, "_resolve_plan_cached", resolve)
    periodic = PeriodicSpec(RectangularLattice2D(500, 600), PeriodicOptions())
    positions = np.array([[0, 0, 0], [20, 0, 1000], [40, 0, 2000]], dtype=float)
    kwargs: dict[str, Any] = dict(
        periodic=periodic,
        k=0.01,
        k_parallel=np.zeros(2),
        structural_order=3,
        max_vertical_offset=10.0,
    )
    policy.resolve_ewald_plan(**kwargs, positions=positions)
    assert len(seen[-1]) == 1
    assert seen[-1][0][1] == (seen[-1][0][0],)
    positions[1, 2] = 5.0
    policy.resolve_ewald_plan(**kwargs, positions=positions)
    assert len(seen[-1]) == 2
    assert all(len(rows) == 2 for _, rows in seen[-1])


def test_self_only_probe_deduplication_preserves_qualified_tables():
    lattice = RectangularLattice2D(600, 650)
    positions = np.array(
        [[0, 0, 0], [100, 50, 10], [25, 0, 1000], [35, 0, 2000], [45, 0, 3000]],
        dtype=float,
    )
    groups = policy._representative_groups(
        positions=positions, destinations=None, lattice=lattice, max_vertical_offset=200
    )
    reduced = tuple(group for group in groups if len(group[1]) > 1)
    k, q = 2 * np.pi / 550, np.zeros(2)
    common = dict(
        lattice=lattice,
        k=k,
        k_parallel=(0.0, 0.0),
        order=4,
        eta=None,
        explicit=(None, None),
        rtol=1e-10,
        max_shells=32,
    )
    full_plan = policy._resolve_plan_cached(groups=groups, **common)
    reduced_plan = policy._resolve_plan_cached(groups=reduced, **common)
    for group in groups:
        tables = []
        for plan in (full_plan, reduced_plan):
            workspace = EwaldShellWorkspace(lattice, k, q, plan.eta)
            tables.append(
                _evaluate_probe(group, workspace, 4, plan.shells, rtol=1e-10, max_shells=32).total
            )
        assert policy._mixed_difference(tables[0], tables[1], 1e-10) < 0.25


def test_same_plane_vectors_are_workspace_owned_by_shell_and_order():
    workspace = EwaldShellWorkspace(
        RectangularLattice2D(430, 470), 0.011 + 0.0001j, np.array([0.0012, -0.0007]), 0.02
    )
    first = workspace.same_plane_coefficients(2, 3)
    assert workspace.same_plane_coefficients(2, 3) is first
    assert workspace.same_plane_coefficients(2, 2) is not first
    assert workspace.same_plane_coefficients(1, 3) is not first
    assert len(first) == 10
    assert all((degree - abs(m)) % 2 == 0 for degree, m, _ in first)


@pytest.mark.parametrize("imag", [0.0, 0.0001])
def test_history_reuses_shells_and_preserves_per_source_pilots(monkeypatch, imag):
    groups = (
        ((10.0, 20.0, 1e15), ((10.0, 20.0, 1e15), (50.0, 30.0, 1e15 + 0.125))),
        ((-30.0, 10.0, 40.0), ((-30.0, 10.0, 40.0), (870.0, -440.0, 42.0))),
    )
    workspace = EwaldShellWorkspace(
        RectangularLattice2D(430, 470), 0.011 + 1j * imag, np.array([0.0012, -0.0007]), 0.02
    )
    separate = [
        _evaluate_probe(group, workspace, 3, (None, None), rtol=1e-10, max_shells=32)
        for group in groups
    ]
    history = policy._ProbeHistory(groups, workspace, 3, rtol=1e-10, max_shells=32)
    calls: dict[str, list[int]] = {"real": [], "reciprocal": []}
    for kind in calls:
        owner = getattr(history, kind)
        original = owner.evaluate_shell

        def counted(shell, kind=kind, original=original):
            calls[kind].append(shell)
            return original(shell)

        monkeypatch.setattr(owner, "evaluate_shell", counted)
    pilots = history.evaluate((None, None))
    for actual, expected in zip(pilots, separate, strict=True):
        assert actual.counts == expected.counts
        np.testing.assert_allclose(actual.total, expected.total, rtol=2e-13, atol=1e-13)
        assert actual.roundoff == pytest.approx(expected.roundoff)
    r = max(p.counts[0] for p in pilots)
    g = max(p.counts[1] for p in pilots)
    padded = (r + 2, g + 4)
    first = history.evaluate(padded, (r, g))
    again = history.evaluate(padded, (r, g))
    for actual, expected, group in zip(first, again, groups, strict=True):
        np.testing.assert_array_equal(actual.total, expected.total)
        control = _evaluate_probe(
            group, workspace, 3, padded, rtol=1e-10, max_shells=32, tail_start=(r, g)
        )
        np.testing.assert_allclose(actual.total, control.total, rtol=2e-13, atol=1e-13)
        assert actual.tails == pytest.approx(control.tails)
    history.evaluate((r, g))
    assert calls == {"real": list(range(padded[0] + 1)), "reciprocal": list(range(padded[1] + 1))}
