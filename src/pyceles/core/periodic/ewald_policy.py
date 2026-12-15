"""One FP64 setup policy for periodic Ewald structural evaluation.

The observed shell masses are empirical screens, not forward error bounds:
within-shell cancellation, special functions, and unsampled pairs are not
certified.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from typing import cast

import numpy as np

from pyceles.core.lattice import RectangularLattice2D

from .ewald import (
    EwaldShellWorkspace,
    _canonicalize_lateral_displacements,
    _prepare_pair_shells,
    default_ewald_eta,
    ewald_self_correction,
)
from .scalar import same_plane_z_mask, structural_sum_m_normalization
from .shells import (
    PeriodicEwaldConvergenceError,
    accumulate_lattice_shell_series,
    make_lattice_shell_control,
)
from .types import PeriodicSpec

Array = np.ndarray
_Point = tuple[float, float, float]
_Group = tuple[_Point, tuple[_Point, ...]]
_Counts = tuple[int, int]
_OptionalCounts = tuple[int | None, int | None]

# Shared verification margin; independent real/reciprocal tails get half each.
_MARGIN = 0.25
_ROUNDOFF_FACTOR = 32.0 * np.finfo(float).eps / 2.0
_PADDING = (2, 4)


_ETA_PROBE_GROWTH = math.sqrt(2.0)
_ETA_PROBE_MAX_K_FACTOR = 0.35


def _candidate_ewald_etas(
    *, canonical_eta: float, k: complex, max_steps: int = 16
) -> tuple[float, ...]:
    """Return the bounded eta ladder used by the automatic safety preflight.

    The ladder is deterministic and ordered from the canonical split towards
    a wavelength-scaled ceiling. The resolved-plan policy tests neighbouring
    candidates at the full requested scalar degree.
    """
    canonical = float(canonical_eta)
    if not np.isfinite(canonical) or canonical <= 0.0:
        raise ValueError(f"`canonical_eta` must be finite and positive. Got {canonical_eta!r}.")
    eta_ceiling = max(canonical, _ETA_PROBE_MAX_K_FACTOR * abs(complex(k)))
    candidates = [canonical]
    eta = canonical
    for _ in range(max(1, int(max_steps))):
        eta_next = eta * _ETA_PROBE_GROWTH
        if eta_next >= eta_ceiling:
            if eta_ceiling > candidates[-1] * (1.0 + 1.0e-12):
                candidates.append(eta_ceiling)
            break
        candidates.append(float(eta_next))
        eta = float(eta_next)
    return tuple(candidates)


@dataclass(frozen=True)
class EwaldPlan:
    """Resolved finite-window discretization at the exact requested degree."""

    eta: float
    real_shells: int
    reciprocal_shells: int
    structural_order: int

    @property
    def shells(self) -> _Counts:
        return self.real_shells, self.reciprocal_shells


def _point_key(row: Array) -> _Point:
    return float(row[0]), float(row[1]), float(row[2])


def _representative_groups(
    *,
    positions: Array,
    destinations: Array | None,
    lattice: RectangularLattice2D,
    max_vertical_offset: float | None,
) -> tuple[_Group, ...]:
    """Sample actual source/target pairs, not clipped synthetic displacements.

    At most fifteen height/lateral quantile sources plus closest-height
    representatives; a bounded number of target rows per source. Only actual
    exact-band pairs enter Rayleigh probes. Include the regular self row even
    for a single-particle cell. Work is O(N log N + N_sources_sampled*N_targets)
    and never materializes the pair graph.
    """
    src = np.asarray(positions, dtype=float).reshape(-1, 3)
    dst = src if destinations is None else np.asarray(destinations, dtype=float).reshape(-1, 3)
    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(dst)):
        raise ValueError("Ewald probe geometry must be finite")
    limit = math.inf if max_vertical_offset is None else float(max_vertical_offset)
    if max_vertical_offset is not None and (not math.isfinite(limit) or limit < 0):
        raise ValueError("Ewald probe vertical limit must be finite and nonnegative")
    if not len(src):
        # No physical pair domain, but the regular self image is well-defined.
        return (((0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),)),)
    periods = np.asarray([lattice.ax, lattice.ay])
    canonical = src.copy()
    canonical[:, :2] %= periods
    selected: dict[int, None] = {}
    for axis in (2, 0, 1):
        indices = np.argsort(canonical[:, axis], kind="stable")
        for quantile in (0.0, 0.5, 1.0, 0.25, 0.75):
            selected[int(indices[round(quantile * (len(src) - 1))])] = None
    if len(dst):
        # Ensure the closest nonzero height gaps are not missed by source
        # quantiles, in particular for nearly coplanar interfaces.
        heights = np.sort(dst[:, 2])
        for sign in (-1, 1):
            index = np.searchsorted(heights, src[:, 2], side="left" if sign < 0 else "right")
            if sign < 0:
                index -= 1
            valid = (index >= 0) & (index < len(heights))
            valid_rows = np.flatnonzero(valid)
            gaps = np.abs(heights[index[valid_rows]] - src[valid_rows, 2])
            if gaps.size:
                best = int(np.argmin(gaps))
                if gaps[best] <= limit:
                    selected[int(valid_rows[best])] = None
    groups: dict[_Group, None] = {}
    for source_id in selected:
        source = src[source_id]
        delta = dst - source
        delta[:, :2], _ = _canonicalize_lateral_displacements(delta[:, :2], lattice)
        dz = delta[:, 2]
        # The evaluator handles coincident regular self separately. Do not
        # manufacture a near-self offset or clip an out-of-band displacement.
        eligible = np.flatnonzero((np.abs(dz) <= limit) & np.any(delta != 0, axis=1))
        # Rank by physical distance without squaring large Cartesian components.
        lateral = np.hypot(delta[:, 0], delta[:, 1])
        radius = np.hypot(lateral, dz)
        rows: dict[int, None] = {}

        def add(ids: Array, key: Array, selected_rows: dict[int, None] = rows) -> None:
            if ids.size:
                selected_rows[int(ids[np.argmin(key[ids])])] = None

        add(eligible, radius)
        add(eligible, -radius)
        add(eligible, lateral)
        add(eligible, -lateral)
        same = eligible[dz[eligible] == 0]
        add(same, radius)
        add(same, -radius)
        for sign in (-1, 1):
            shifted = eligible[sign * dz[eligible] > 0]
            add(shifted, np.abs(dz))
            add(shifted, -np.abs(dz))
            add(shifted, radius)
        key = _point_key(source)
        groups[(key, (key, *(_point_key(dst[row]) for row in rows)))] = None
    return tuple(groups)


def _degree_norm(values: Array) -> Array:
    scale = np.maximum(np.max(np.abs(values.real), axis=-1), np.max(np.abs(values.imag), axis=-1))
    safe = np.where(scale == 0, 1.0, scale)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        return np.asarray(
            scale
            * np.sqrt(
                np.sum(
                    (values.real / safe[..., None]) ** 2 + (values.imag / safe[..., None]) ** 2,
                    axis=-1,
                )
            )
        )


def _mixed_difference(a: Array, b: Array, rtol: float) -> float:
    """Max degree-local mixed difference; normalize before subtraction/norms."""
    scale = np.maximum.reduce(
        (
            np.max(np.abs(a.real), axis=-1),
            np.max(np.abs(a.imag), axis=-1),
            np.max(np.abs(b.real), axis=-1),
            np.max(np.abs(b.imag), axis=-1),
            np.ones(a.shape[:-1]),
        )
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        lhs, rhs = a / scale[..., None], b / scale[..., None]
        error = _degree_norm(lhs - rhs) / (
            0.01 * rtol / scale + rtol * np.maximum(_degree_norm(lhs), _degree_norm(rhs))
        )
    return float(np.max(error)) if np.all(np.isfinite(error)) else math.inf


@dataclass(frozen=True)
class _Probe:
    total: Array
    counts: _Counts
    roundoff: float
    tails: tuple[float, float]


@dataclass
class _ShellHistory:
    """One eta's observed increments; extend lazily, never reevaluate a shell."""

    evaluate_shell: Callable[[int], Array]
    increments: list[Array] = field(default_factory=list)
    masses: list[Array] = field(default_factory=list)

    def increment(self, shell: int) -> Array:
        while len(self.increments) <= shell:
            index = len(self.increments)
            inc = self.evaluate_shell(index)
            self.increments.append(inc)
            self.masses.append(_degree_norm(inc))
        return self.increments[shell]

    def total(self, count: int, rows: Array) -> Array:
        self.increment(count)
        total = np.zeros_like(self.increments[0][rows])
        for inc in self.increments[: count + 1]:
            total += inc[rows]
        return cast(Array, total)

    def mass(self, count: int, rows: Array, start: int = 0) -> Array:
        self.increment(count)
        total = np.zeros_like(self.masses[0][rows])
        for norm in self.masses[start : count + 1]:
            total += norm[rows]
        return cast(Array, total)

    def pilot(self, rows: Array, *, kind: str, minimum: int, rtol: float, max_shells: int) -> int:
        """Preserve the existing adaptive criterion separately for each source."""
        last = -1

        def observe(shell: int) -> Array:
            nonlocal last
            last = shell
            return cast(Array, self.increment(shell)[rows])

        control = make_lattice_shell_control(
            shells=None,
            max_shells=max_shells,
            shell_tolerance=rtol,
            name=f"{kind}_shells",
            min_converged_shell=minimum,
        )
        accumulate_lattice_shell_series(
            control=control,
            name=f"{kind}_shells",
            zero=np.zeros_like(self.increment(0)[rows]),
            evaluate_shell=observe,
        )
        return last


class _ProbeHistory:
    """One representative pair batch for one candidate split.

    Each source retains its own adaptive stopping test and mixed-tolerance
    scores. Only the expensive pair/shell evaluation is shared. The regular
    self row is evaluated once; its correction is applied after Bloch restore.
    """

    def __init__(
        self,
        groups: tuple[_Group, ...],
        workspace: EwaldShellWorkspace,
        order: int,
        *,
        rtol: float,
        max_shells: int,
    ) -> None:
        relative: list[_Point] = [(0.0, 0.0, 0.0)]
        plane: list[bool] = [True]
        self.rows: list[Array] = []
        for source, destinations in groups:
            points = np.asarray(destinations[1:], dtype=float).reshape(-1, 3)
            start = len(relative)
            relative.extend(_point_key(row) for row in np.asarray(source) - points)
            plane.extend(same_plane_z_mask(workspace.k, source[2], points[:, 2]).tolist())
            self.rows.append(np.r_[0, np.arange(start, len(relative), dtype=np.intp)])
        self.prepared = _prepare_pair_shells(
            relative=np.asarray(relative),
            same_plane=np.asarray(plane),
            order=order,
            workspace=workspace,
        )
        prepared = self.prepared
        self.real = _ShellHistory(prepared.real)

        # Do not close over self: a rejected candidate must release its shell
        # history immediately, not leave a cycle for the GC.
        def reciprocal(shell: int) -> Array:
            if np.any(workspace.reciprocal_shell(shell).rayleigh_zero):
                raise FloatingPointError("Exact Rayleigh/Wood threshold in automatic Ewald probe")
            return prepared.reciprocal(shell)

        self.reciprocal = _ShellHistory(reciprocal)
        self.minimum_reciprocal = workspace.minimum_reciprocal_shell_for_propagating_orders(
            rayleigh_margin=1e-12
        )
        self.order = order
        self.rtol = rtol
        self.max_shells = max_shells
        self.correction = structural_sum_m_normalization(0) * ewald_self_correction(
            workspace.k, workspace.eta
        )

    def _probe(self, rows: Array, counts: _Counts, tail_start: _Counts | None) -> _Probe:
        r, g = counts
        real = self.real.total(r, rows)
        reciprocal = self.reciprocal.total(g, rows)
        total = reciprocal + real
        phase = self.prepared.bloch_phase
        if phase is not None:
            total *= phase[rows, None, None]
        total[0, 0, self.order] += self.correction
        mass = self.reciprocal.mass(g, rows) + self.real.mass(r, rows)
        mass[0, 0] += abs(self.correction)
        scale = self.rtol * (0.01 + _degree_norm(total))
        roundoff = float(np.max(_ROUNDOFF_FACTOR * mass / scale))
        tails = (
            (0.0, 0.0)
            if tail_start is None
            else (
                float(np.max(self.real.mass(r, rows, tail_start[0] + 1) / scale)),
                float(np.max(self.reciprocal.mass(g, rows, tail_start[1] + 1) / scale)),
            )
        )
        if not (
            np.all(np.isfinite(total))
            and np.all(np.isfinite(mass))
            and np.all(np.isfinite(scale))
            and math.isfinite(roundoff)
            and all(math.isfinite(x) for x in tails)
        ):
            raise FloatingPointError("Nonfinite Ewald conditioning probe")
        return _Probe(total, counts, roundoff, tails)

    def evaluate(self, shells: _OptionalCounts, tail_start: _Counts | None = None) -> list[_Probe]:
        results = []
        with np.errstate(all="ignore"):
            for rows in self.rows:
                r, g = shells
                # The low-level evaluator tests reciprocal before real space.
                if g is None:
                    g = self.reciprocal.pilot(
                        rows,
                        kind="reciprocal",
                        minimum=self.minimum_reciprocal,
                        rtol=self.rtol,
                        max_shells=self.max_shells,
                    )
                if r is None:
                    r = self.real.pilot(
                        rows,
                        kind="real",
                        minimum=0,
                        rtol=self.rtol,
                        max_shells=self.max_shells,
                    )
                results.append(self._probe(rows, (r, g), tail_start))
        return results


def _resolve_candidate(
    *,
    groups: tuple[_Group, ...],
    lattice: RectangularLattice2D,
    k: complex,
    k_parallel: tuple[float, float],
    eta: float,
    order: int,
    explicit: _OptionalCounts,
    rtol: float,
    max_shells: int,
) -> tuple[EwaldPlan, tuple[Array, ...]]:
    """Adaptive pilots followed by two independently quiet padding bands."""
    workspace = EwaldShellWorkspace(lattice, k, np.asarray(k_parallel), eta)
    if explicit[1] is not None and explicit[
        1
    ] < workspace.minimum_reciprocal_shell_for_propagating_orders(rayleigh_margin=1e-12):
        raise PeriodicEwaldConvergenceError(
            "Explicit reciprocal window omits propagating orders during automatic preparation"
        )

    history = _ProbeHistory(groups, workspace, order, rtol=rtol, max_shells=max_shells)
    evaluate = history.evaluate

    pilots = evaluate(explicit)
    base = (max(p.counts[0] for p in pilots), max(p.counts[1] for p in pilots))
    auto = tuple(n is None for n in explicit)
    if not any(auto):
        final = pilots
    else:
        first_quiet: _Counts | None = None
        while True:
            padded = tuple(
                n + step if automatic else n
                for n, step, automatic in zip(base, _PADDING, auto, strict=True)
            )
            if any(automatic and n > max_shells for n, automatic in zip(padded, auto, strict=True)):
                raise PeriodicEwaldConvergenceError("Independent Ewald padding exceeds max_shells")
            padded_counts = (padded[0], padded[1])
            initial = evaluate(base)
            final = evaluate(padded_counts, base)
            # Never hide a bad split by allowing the two shell series to
            # cancel one another's omitted contributions.
            sides = tuple(
                not automatic or max(p.tails[i] for p in final) <= _MARGIN / 2
                for i, automatic in enumerate(auto)
            )
            change = max(
                _mixed_difference(a.total, b.total, rtol)
                for a, b in zip(initial, final, strict=True)
            )
            quiet = all(sides) and change <= _MARGIN
            if quiet:
                if first_quiet is None:
                    first_quiet = base
                else:
                    certified = evaluate(first_quiet)
                    # Verification extends the observed history, not the
                    # production discretization. Reconstruct the certified
                    # prefix cheaply and compare it with both bands combined.
                    full_change = max(
                        _mixed_difference(a.total, b.total, rtol)
                        for a, b in zip(certified, final, strict=True)
                    )
                    if full_change <= _MARGIN:
                        if max(p.roundoff for p in final) > _MARGIN:
                            raise FloatingPointError(
                                "Ewald shell contribution mass exceeds conditioning margin"
                            )
                        base, final = first_quiet, certified
                        break
                    first_quiet = None
            else:
                first_quiet = None
            if all(sides) and not quiet:
                raise FloatingPointError("Ewald sums disagree despite quiet observed tails")
            base = (
                padded_counts[0] if quiet or not sides[0] else base[0],
                padded_counts[1] if quiet or not sides[1] else base[1],
            )
    if max(p.roundoff for p in final) > _MARGIN:
        raise FloatingPointError("Ewald shell contribution mass exceeds conditioning margin")
    return EwaldPlan(eta, base[0], base[1], order), tuple(p.total for p in final)


@lru_cache(maxsize=64)
def _resolve_plan_cached(
    *,
    groups: tuple[_Group, ...],
    lattice: RectangularLattice2D,
    k: complex,
    k_parallel: tuple[float, float],
    order: int,
    eta: float | None,
    explicit: _OptionalCounts,
    rtol: float,
    max_shells: int,
) -> EwaldPlan:
    if eta is not None:
        # An explicit eta remains authoritative. Missing counts still need
        # qualification; a failure cannot silently substitute a different eta.
        try:
            return _resolve_candidate(
                groups=groups,
                lattice=lattice,
                k=k,
                k_parallel=k_parallel,
                eta=eta,
                order=order,
                explicit=explicit,
                rtol=rtol,
                max_shells=max_shells,
            )[0]
        except (ArithmeticError, ValueError, PeriodicEwaldConvergenceError) as exc:
            raise PeriodicEwaldConvergenceError(
                f"Could not resolve automatic Ewald shell counts at explicit eta={eta:.6g}: {exc}. "
                "Increase max_shells or validate an explicit complete discretization."
            ) from exc
    canonical = default_ewald_eta(lattice)
    ladder = _candidate_ewald_etas(canonical_eta=canonical, k=k)
    # The canonical small-cell case must have a neighbour too. Keep the
    # wavelength-based ladder, plus one lower and upper candidate as in research.
    candidates = (canonical / math.sqrt(2.0), *ladder, ladder[-1] * math.sqrt(2.0))
    failures: list[str] = []

    def cost(plan: EwaldPlan) -> tuple[int, float]:
        return (sum((2 * n + 1) ** 2 for n in plan.shells), plan.eta)

    def evaluate(split: float) -> tuple[EwaldPlan, tuple[Array, ...]] | None:
        try:
            return _resolve_candidate(
                groups=groups,
                lattice=lattice,
                k=k,
                k_parallel=k_parallel,
                eta=split,
                order=order,
                explicit=explicit,
                rtol=rtol,
                max_shells=max_shells,
            )
        except (ArithmeticError, ValueError, PeriodicEwaldConvergenceError) as exc:
            failures.append(f"{split:.6g}: {exc}")
            return None

    trials = [(split, evaluate(split)) for split in candidates]

    def select() -> EwaldPlan | None:
        eligible: list[EwaldPlan] = []
        for (_, left), (_, right) in pairwise(trials):
            if left is None or right is None:
                continue
            difference = max(
                _mixed_difference(a, b, rtol) for a, b in zip(left[1], right[1], strict=True)
            )
            if difference <= _MARGIN:
                eligible.extend((left[0], right[0]))
            else:
                failures.append(
                    f"{left[0].eta:.6g}/{right[0].eta:.6g}: cross-split score {difference:.3g}"
                )
        return min(eligible, key=cost) if eligible else None

    best = select()
    if best is None:
        # A narrow feasible interval can fall between coarse ladder entries.
        # Retain every failed split so cross-split checks never bridge it.
        extra = [
            (math.sqrt(a[0] * b[0]), evaluate(math.sqrt(a[0] * b[0]))) for a, b in pairwise(trials)
        ]
        trials = sorted([*trials, *extra], key=lambda item: item[0])
        best = select()
    if best is None:
        detail = "; ".join(failures) or "no adjacent passing candidates"
        raise PeriodicEwaldConvergenceError(
            "Automatic Ewald preparation could not resolve adjacent conditioned splits "
            f"at structural_order={order}, shell_tolerance={rtol:.3e}, max_shells={max_shells}. "
            "Increase max_shells or validate an explicit eta and shell windows. "
            f"Probe diagnostics: {detail}"
        )
    return best


def resolve_ewald_plan(
    *,
    periodic: PeriodicSpec,
    k: complex,
    k_parallel: Array,
    positions: Array,
    structural_order: int,
    destinations: Array | None = None,
    max_vertical_offset: float | None = None,
) -> EwaldPlan:
    """Resolve one immutable plan from actual source and receiving geometries.

    A fully explicit eta and windows bypass screening, preserving expert
    truncation choices. Otherwise auto parameters must qualify within the cap.
    Results are memoized by compact geometry probes and exact scalar degree.
    """
    order = int(structural_order)
    if order != structural_order or order < 0:
        raise ValueError("structural_order must be a nonnegative integer")
    options = periodic.options
    eta = options.eta
    explicit = (options.real_shells, options.reciprocal_shells)
    if eta is not None and explicit[0] is not None and explicit[1] is not None:
        return EwaldPlan(float(eta), explicit[0], explicit[1], order)
    if max_vertical_offset is None and options.method == "rayleigh":
        max_vertical_offset = (
            float(options.rayleigh_z_cut)
            if options.rayleigh_z_cut is not None
            else 2.0 * math.pi / complex(k).real
        )
    kp = np.asarray(k_parallel, dtype=float).reshape(2)
    groups = _representative_groups(
        positions=positions,
        destinations=destinations,
        lattice=periodic.lattice,
        max_vertical_offset=max_vertical_offset,
    )
    # Every group already includes the identical regular self image. A source
    # with no sampled nonself targets adds no numerical information. In a
    # sparse Rayleigh band this can eliminate many complete shell sweeps.
    groups = tuple(group for group in groups if len(group[1]) > 1) or groups[:1]
    return _resolve_plan_cached(
        groups=groups,
        lattice=periodic.lattice,
        k=complex(k),
        k_parallel=(float(kp[0]), float(kp[1])),
        order=order,
        eta=None if eta is None else float(eta),
        explicit=explicit,
        rtol=float(options.shell_tolerance),
        max_shells=int(options.max_shells),
    )


def clear_caches() -> None:
    """Release cached Ewald plans and their sampled geometry."""
    _resolve_plan_cached.cache_clear()
