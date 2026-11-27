from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from pyceles._optional import asnumpy
from pyceles.core.indexing import n_modes
from pyceles.core.operators.coupling_pairwise import PairwiseCouplingOperator
from pyceles.core.operators.coupling_pairwise_cupy import CuPyPairwiseCouplingOperator
from pyceles.core.operators.mlfmm import (
    MLFMMCouplingOperator,
    MLFMMLevelOperators,
    MLFMMOptions,
    MLFMMTransferOperators,
    apply_multilevel_mlfmm,
    apply_single_level_mlfmm,
    box_order_rokhlin_like,
    build_multilevel_mlfmm_operators,
    build_single_level_mlfmm_operators,
    estimate_rokhlin_order,
    prepare_mlfmm_coupling,
    resolve_mlfmm_plan,
)
from pyceles.core.operators.mlfmm_cupy import (
    CuPyLeafTranslationTablesData,
    CuPyMLFMMCouplingOperator,
    _launch_leaf_otf_aggregate_fused,
    _leaf_otf_receive_shared_bytes,
    _leaf_otf_receive_threads,
    _leaf_otf_translation_shared_bytes,
    build_mlfmm_cupy_host_cache,
    prepare_mlfmm_cupy_coupling,
)
from pyceles.core.operators.mlfmm_directional import (
    MLFMMDirectionalStructuredTransforms,
    box_outgoing_to_directional,
    directional_anterpolation,
    directional_interpolation,
    directional_to_box_regular,
    directional_transforms,
)
from pyceles.core.operators.mlfmm_partition import MLFMMBox, build_uniform_mlfmm_partition
from pyceles.core.translation import (
    RadialLUT,
    translation_ab5_table,
    translation_block,
    translation_block_rect,
)


@dataclass(frozen=True)
class _TransferScaffold:
    levels: tuple[MLFMMLevelOperators, ...]
    transfer: MLFMMTransferOperators
    child_level: int
    parent_level: int
    leaf_level: int


def _single_level_fixture() -> tuple[np.ndarray, np.ndarray, int, float]:
    positions = np.array(
        [
            [-900.0, -900.0, -900.0],
            [-870.0, -860.0, -930.0],
            [-900.0, -900.0, 900.0],
            [-860.0, -930.0, 870.0],
            [900.0, 900.0, -900.0],
            [870.0, 930.0, -860.0],
            [900.0, 900.0, 900.0],
            [930.0, 870.0, 860.0],
        ],
        dtype=float,
    )
    radii = np.full((positions.shape[0],), 80.0, dtype=float)
    return positions, radii, 3, 2.0 * np.pi / 550.0


def _adjoint_hierarchy_fixture() -> tuple[np.ndarray, np.ndarray, float]:
    """Small occupied leaves that exercise depths 2, 3, and 4."""

    corners = np.asarray(
        [
            [x, y, z]
            for x in (-1000.0, 1000.0)
            for y in (-1000.0, 1000.0)
            for z in (-1000.0, 1000.0)
        ],
        dtype=float,
    )
    positions = np.vstack((corners, corners + np.array([1.0, 1.0, 1.0])))
    radii = np.full((positions.shape[0],), 1.0, dtype=float)
    return positions, radii, 2.0 * np.pi / 550.0


@pytest.mark.parametrize("lut_lmax", (0, 1, 3))
def test_cupy_host_cache_packs_near_radials_at_source_order(lut_lmax: int) -> None:
    """Host packing must match the CUDA kernel stride, independently of LUT order."""
    positions, radii, k = _adjoint_hierarchy_fixture()
    radial_lut = RadialLUT(lmax=lut_lmax, k=k, r_max=5000.0, dr=5.0)
    coupling = prepare_mlfmm_coupling(
        lmax=1,
        k=k,
        positions=positions,
        particle_circumscribing_radii=radii,
        radial_lut=radial_lut,
        options=MLFMMOptions(
            max_leaf_particles=1,
            max_depth=2,
            accuracy_level=1,
            order_additive=0,
        ),
        leaf_map_backend="cupy",
        build_leaf_maps=False,
    )
    assert isinstance(coupling, MLFMMCouplingOperator)
    if lut_lmax < coupling.lmax:
        with pytest.raises(ValueError, match="radial table must cover the source order"):
            build_mlfmm_cupy_host_cache(coupling)
        return

    cache = build_mlfmm_cupy_host_cache(coupling)
    reference = RadialLUT(lmax=1, k=k, r_max=5000.0, dr=5.0)
    shape = (reference.r_grid.size, 2 * coupling.lmax + 1)
    np.testing.assert_array_equal(cache.near_lut_re.reshape(shape), reference.h.real.T)
    np.testing.assert_array_equal(cache.near_lut_im.reshape(shape), reference.h.imag.T)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("method", ["pairwise", "mlfmm"])
def test_gpu_coupling_with_higher_order_lut_matches_numpy_actions(cupy_runtime, method, dtype):
    cupy, _ = cupy_runtime
    positions, radii, k = _adjoint_hierarchy_fixture()
    # A third occupant of one root child gives a genuine sampled level with
    # occupancy 2, without changing the small exact-near diagnostic pairs.
    positions = np.vstack((positions, positions[:1] + np.array([400.0, 200.0, 300.0])))
    radii = np.r_[radii, 1.0]
    lut = RadialLUT(lmax=3, k=k, r_max=5000.0, dr=5.0)
    device_coupling: CuPyMLFMMCouplingOperator | CuPyPairwiseCouplingOperator
    if method == "mlfmm":
        coupling = prepare_mlfmm_coupling(
            lmax=1,
            k=k,
            positions=positions,
            particle_circumscribing_radii=radii,
            radial_lut=lut,
            dtype=dtype,
            options=MLFMMOptions(max_leaf_particles=2, max_depth=2),
            build_leaf_maps=False,
        )
        assert isinstance(coupling, MLFMMCouplingOperator)
        device_coupling = prepare_mlfmm_cupy_coupling(coupling)
    else:
        coupling = PairwiseCouplingOperator(
            lmax=1,
            k=k,
            positions=positions,
            ab5=translation_ab5_table(1, dtype=dtype),
            radial_lut=lut,
            dtype=np.dtype(dtype),
        )
        device_coupling = CuPyPairwiseCouplingOperator(
            lmax=1, k=k, positions=positions, ab5=None, radial_lut=lut, dtype=np.dtype(dtype)
        )
    rng = np.random.default_rng(21)
    values = (
        rng.normal(size=6 * len(positions)) + 1j * rng.normal(size=6 * len(positions))
    ).astype(dtype)
    device_values = cupy.asarray(values)
    for name in ("apply", "apply_adjoint"):
        expected = getattr(coupling, name)(values)
        actual = asnumpy(getattr(device_coupling, name)(device_values))
        tolerance = 5e-6 if dtype == np.complex64 else 2e-12
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < tolerance


@pytest.mark.parametrize("max_depth", (2, 3, 4))
@pytest.mark.parametrize("build_leaf_maps", (True, False))
def test_mlfmm_adjoint_matches_inner_product_across_hierarchy_depths(
    max_depth: int,
    build_leaf_maps: bool,
) -> None:
    """The exact-near plus sampled-far MLFMM map has a valid Hermitian adjoint."""

    positions, radii, k = _adjoint_hierarchy_fixture()
    radial_lut = RadialLUT(lmax=8, k=k, r_max=5000.0, dr=5.0, dtype=np.complex128)
    coupling = prepare_mlfmm_coupling(
        lmax=1,
        k=k,
        positions=positions,
        particle_circumscribing_radii=radii,
        radial_lut=radial_lut,
        options=MLFMMOptions(
            max_leaf_particles=1,
            max_depth=max_depth,
            accuracy_level=1,
            order_additive=0,
        ),
        cache_translation_blocks=True,
        build_leaf_maps=build_leaf_maps,
    )
    assert isinstance(coupling, MLFMMCouplingOperator)
    assert coupling.resolved_plan.selected_depth == max_depth
    rng = np.random.default_rng(20260912 + max_depth + int(build_leaf_maps))
    n_unknowns = positions.shape[0] * n_modes(1)
    x = rng.standard_normal(n_unknowns) + 1j * rng.standard_normal(n_unknowns)
    y = rng.standard_normal(n_unknowns) + 1j * rng.standard_normal(n_unknowns)

    lhs = np.vdot(coupling.apply(x), y)
    rhs = np.vdot(x, coupling.apply_adjoint(y))
    np.testing.assert_allclose(lhs, rhs, rtol=5e-12, atol=5e-12)


def test_mlfmm_staging_uses_structured_directional_transforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both host hierarchy builders use the compact directional representation."""

    positions, radii, lmax, k = _single_level_fixture()
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=1,
    )

    def _zero_translator(delta, *, directions, **kwargs):
        del delta, kwargs
        return np.zeros((np.asarray(directions).shape[0],), dtype=np.complex128)

    monkeypatch.setattr(
        "pyceles.core.operators.mlfmm._sampled_rokhlin_translator", _zero_translator
    )

    operators = build_single_level_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        box_order=64,
        leaf_map_backend="cupy",
        build_leaf_maps=False,
    )

    assert isinstance(operators.directional, MLFMMDirectionalStructuredTransforms)
    structured_bytes = int(
        operators.directional.fth_beta.nbytes
        + operators.directional.fph_beta.nbytes
        + operators.directional.m_of_scalar.nbytes
    )
    dense_bytes = int(
        2
        * operators.directional.grid.directions.shape[0]
        * operators.directional.fth_beta.shape[1]
        * np.dtype(np.complex128).itemsize
    )
    assert structured_bytes < dense_bytes // 50

    multilevel_partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=2,
    )
    multilevel = build_multilevel_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=multilevel_partition,
        box_order=64,
        leaf_map_backend="cupy",
        build_leaf_maps=False,
    )
    assert all(
        isinstance(level.directional, MLFMMDirectionalStructuredTransforms)
        for level in multilevel.levels
    )

    numpy = build_single_level_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        box_order=12,
        leaf_map_backend="numpy",
        build_leaf_maps=False,
    )
    assert isinstance(numpy.directional, MLFMMDirectionalStructuredTransforms)


def _multilevel_fixture() -> tuple[np.ndarray, np.ndarray, int, float]:
    positions = np.array(
        [
            [-300.0, -300.0, -300.0],
            [-300.0, -300.0, 300.0],
            [-300.0, 300.0, -300.0],
            [-300.0, 300.0, 300.0],
            [300.0, -300.0, -300.0],
            [300.0, -300.0, 300.0],
            [300.0, 300.0, -300.0],
            [300.0, 300.0, 300.0],
        ],
        dtype=float,
    )
    radii = np.full((positions.shape[0],), 15.0, dtype=float)
    return positions, radii, 1, 2.0 * np.pi / 550.0


def _resolved_multilevel_stage_fixture() -> tuple[np.ndarray, np.ndarray, int, float]:
    corner_centers = np.array(
        [
            [-300.0, -300.0, -300.0],
            [-300.0, -300.0, 300.0],
            [-300.0, 300.0, -300.0],
            [-300.0, 300.0, 300.0],
            [300.0, -300.0, -300.0],
            [300.0, -300.0, 300.0],
            [300.0, 300.0, -300.0],
            [300.0, 300.0, 300.0],
        ],
        dtype=float,
    )
    intra_corner_offsets = np.array(
        [
            [-40.0, -40.0, -40.0],
            [40.0, 40.0, 40.0],
        ],
        dtype=float,
    )
    positions = np.vstack([center + intra_corner_offsets for center in corner_centers])
    radii = np.full((positions.shape[0],), 10.0, dtype=float)
    return positions, radii, 1, 2.0 * np.pi / 550.0


def _transfer_fixture() -> tuple[np.ndarray, np.ndarray, int, float]:
    positions = np.array(
        [
            [-980.0, -860.0, -920.0],
            [-940.0, -820.0, 900.0],
            [-900.0, 840.0, -880.0],
            [-960.0, 900.0, 940.0],
            [920.0, -840.0, -900.0],
            [980.0, -900.0, 920.0],
            [880.0, 820.0, -940.0],
            [940.0, 900.0, 960.0],
        ],
        dtype=float,
    )
    radii = np.full((positions.shape[0],), 100.0, dtype=float)
    return positions, radii, 3, 2.0 * np.pi / 550.0


@pytest.fixture(scope="module")
def transfer_scaffold():
    positions, radii, lmax, k = _transfer_fixture()
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=2,
    )
    operators = build_multilevel_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        box_order=11,
    )
    child_level = int(operators.leaf_level)
    parent_level = int(child_level - 1)
    levels = list(operators.levels)
    for level_idx in (parent_level, child_level):
        level = levels[level_idx]
        levels[level_idx] = MLFMMLevelOperators(
            level=int(level.level),
            coords=level.coords,
            centers=level.centers,
            parent_indices=level.parent_indices,
            children=level.children,
            box_order=int(level.box_order),
            translator_order=int(level.translator_order),
            grid_order=int(level.grid_order),
            directional=directional_transforms(
                int(level.box_order), grid_order=int(level.grid_order)
            ),
            far_offset_batches=level.far_offset_batches,
            offset_diagonals=level.offset_diagonals,
        )
    child = levels[child_level]
    parent = levels[parent_level]
    interpolation = directional_interpolation(child.grid_order, parent.grid_order)
    anterpolation = directional_anterpolation(child.grid_order, parent.grid_order)
    grouped: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for child_idx, parent_idx_raw in enumerate(child.parent_indices):
        parent_idx = int(parent_idx_raw)
        shift = (
            int(child.coords[child_idx, 0] - 2 * parent.coords[parent_idx, 0]),
            int(child.coords[child_idx, 1] - 2 * parent.coords[parent_idx, 1]),
            int(child.coords[child_idx, 2] - 2 * parent.coords[parent_idx, 2]),
        )
        grouped.setdefault(shift, []).append((int(child_idx), parent_idx))
    batches = {
        shift: (
            np.asarray([pair[0] for pair in pairs], dtype=np.int64),
            np.asarray([pair[1] for pair in pairs], dtype=np.int64),
        )
        for shift, pairs in grouped.items()
    }
    phase_up: dict[tuple[int, int, int], np.ndarray] = {}
    phase_down: dict[tuple[int, int, int], np.ndarray] = {}
    for shift, (child_indices, parent_indices) in batches.items():
        delta = np.asarray(
            parent.centers[int(parent_indices[0])] - child.centers[int(child_indices[0])],
            dtype=float,
        )
        phase_up[shift] = np.asarray(
            np.exp(1j * complex(k) * (parent.directional.grid.directions @ delta)),
            dtype=np.complex128,
        )
        phase_down[shift] = np.asarray(
            np.exp(1j * complex(k) * (parent.directional.grid.directions @ (-delta))),
            dtype=np.complex128,
        )
    scaffold = _TransferScaffold(
        levels=tuple(levels),
        transfer=MLFMMTransferOperators(
            child_level=child_level,
            parent_level=parent_level,
            interpolation=interpolation,
            anterpolation=anterpolation,
            batches_by_shift=batches,
            phase_up_by_shift=phase_up,
            phase_down_by_shift=phase_down,
        ),
        child_level=child_level,
        parent_level=parent_level,
        leaf_level=int(operators.leaf_level),
    )
    return scaffold, k


def _full_exact_apply(
    *,
    lmax: int,
    k: float,
    positions: np.ndarray,
    x: np.ndarray,
    radial_lut: RadialLUT | None,
) -> np.ndarray:
    nm = n_modes(lmax)
    arr = np.asarray(x, dtype=np.complex128).reshape(positions.shape[0], nm)
    y = np.zeros_like(arr, dtype=np.complex128)
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)
    for i in range(positions.shape[0]):
        for j in range(positions.shape[0]):
            if i == j:
                continue
            y[i] += (
                translation_block(
                    lmax,
                    k,
                    np.asarray(positions[i] - positions[j], dtype=float),
                    ab5=ab5,
                    radial_lut=radial_lut,
                )
                @ arr[j]
            )
    return y.reshape(-1)


def _near_exact_apply(
    *,
    lmax: int,
    k: float,
    positions: np.ndarray,
    x: np.ndarray,
    radial_lut: RadialLUT | None,
    near_pairs: tuple[tuple[int, int], ...],
    leaves: tuple[MLFMMBox, ...],
) -> np.ndarray:
    nm = n_modes(lmax)
    arr = np.asarray(x, dtype=np.complex128).reshape(positions.shape[0], nm)
    y = np.zeros_like(arr, dtype=np.complex128)
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)
    for a, b in near_pairs:
        leaf_a = leaves[a]
        leaf_b = leaves[b]
        if a == b:
            for i in leaf_a.particle_indices:
                for j in leaf_a.particle_indices:
                    if int(i) == int(j):
                        continue
                    y[int(i)] += (
                        translation_block(
                            lmax,
                            k,
                            np.asarray(positions[int(i)] - positions[int(j)], dtype=float),
                            ab5=ab5,
                            radial_lut=radial_lut,
                        )
                        @ arr[int(j)]
                    )
            continue
        for i in leaf_a.particle_indices:
            for j in leaf_b.particle_indices:
                y[int(i)] += (
                    translation_block(
                        lmax,
                        k,
                        np.asarray(positions[int(i)] - positions[int(j)], dtype=float),
                        ab5=ab5,
                        radial_lut=radial_lut,
                    )
                    @ arr[int(j)]
                )
                y[int(j)] += (
                    translation_block(
                        lmax,
                        k,
                        np.asarray(positions[int(j)] - positions[int(i)], dtype=float),
                        ab5=ab5,
                        radial_lut=radial_lut,
                    )
                    @ arr[int(i)]
                )
    return y.reshape(-1)


def test_single_level_exact_near_matches_pairwise_near_subset() -> None:
    positions, radii, lmax, k = _single_level_fixture()
    nm = n_modes(lmax)
    rng = np.random.default_rng(4)
    x = rng.standard_normal(positions.shape[0] * nm) + 1j * rng.standard_normal(
        positions.shape[0] * nm
    )
    plan = resolve_mlfmm_plan(
        positions,
        particle_circumscribing_radii=radii,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=2),
    )
    lut = RadialLUT(
        lmax=12,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    operators = build_single_level_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        radial_lut=lut,
        box_order=6,
        translator_order=6,
    )

    y_near, _y_far = apply_single_level_mlfmm(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        operators=operators,
        radial_lut=lut,
    )
    y_near_exact = _near_exact_apply(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        radial_lut=lut,
        near_pairs=plan.partition.leaf_near_pairs,
        leaves=plan.partition.leaves,
    )
    np.testing.assert_allclose(y_near, y_near_exact, rtol=1.0e-12, atol=1.0e-12)


def test_single_level_grouped_far_apply_is_finite() -> None:
    positions, radii, lmax, k = _single_level_fixture()
    nm = n_modes(lmax)
    rng = np.random.default_rng(5)
    x = rng.standard_normal(positions.shape[0] * nm) + 1j * rng.standard_normal(
        positions.shape[0] * nm
    )
    plan = resolve_mlfmm_plan(
        positions,
        particle_circumscribing_radii=radii,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=2),
    )
    operators = build_single_level_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        radial_lut=None,
        box_order=6,
        translator_order=6,
    )

    _y_near, y_far = apply_single_level_mlfmm(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        operators=operators,
        radial_lut=None,
    )
    assert y_far.shape == x.shape
    assert np.all(np.isfinite(y_far))


def test_multilevel_build_produces_sensible_levels_and_offset_batches() -> None:
    positions, radii, lmax, k = _multilevel_fixture()
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=3,
    )
    operators = build_multilevel_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        radial_lut=None,
        box_order=4,
    )

    assert operators.leaf_level == 3
    assert operators.hf_start_level == 2
    assert operators.hf_end_level == 3
    assert [level.coords.shape[0] for level in operators.levels] == [1, 8, 8, 8]
    assert len(operators.transfers) == 1
    assert all(
        len(level.far_offset_batches) == 0 for level in operators.levels[: operators.hf_start_level]
    )
    assert any(len(level.far_offset_batches) > 0 for level in operators.levels[2:])


def test_multilevel_retains_coarse_far_ownership_for_short_wavelength() -> None:
    positions, radii, lmax, _k = _multilevel_fixture()
    k_small_wavelength = 2.0 * np.pi / 150.0
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=4,
    )
    operators = build_multilevel_mlfmm_operators(
        lmax=lmax,
        k=k_small_wavelength,
        positions=positions,
        partition=partition,
        radial_lut=None,
        box_order=4,
    )

    assert operators.hf_start_level == 2
    assert operators.hf_end_level == 4
    assert any(len(level.far_offset_batches) > 0 for level in operators.levels[2:])


@pytest.mark.parametrize("depth", [2, 3, 4])
@pytest.mark.parametrize("geometry", ["line", "cloud"])
def test_multilevel_owns_each_directed_particle_pair_exactly_once(
    depth: int, geometry: str
) -> None:
    # The test checks ownership, independently of approximation and Krylov error.
    positions = np.zeros((17, 3))
    positions[:, 0] = np.linspace(-300.0, 300.0, len(positions))
    if geometry == "cloud":
        positions = np.random.default_rng(20261017).uniform(-300, 300, (41, 3))
    partition = build_uniform_mlfmm_partition(
        positions, particle_circumscribing_radii=np.ones(len(positions)), depth=depth
    )
    operators = build_multilevel_mlfmm_operators(
        lmax=1,
        k=2.0 * np.pi / 550.0,
        positions=positions,
        partition=partition,
        box_order=4,
        build_leaf_maps=False,
    )
    assert operators.hf_start_level == 2
    assert operators.hf_end_level == depth

    counts = np.zeros((len(positions), len(positions)), dtype=int)
    for left, right in partition.leaf_near_pairs:
        particles_left = partition.leaves[left].particle_indices
        particles_right = partition.leaves[right].particle_indices
        counts[np.ix_(particles_right, particles_left)] += 1
        if left != right:
            counts[np.ix_(particles_left, particles_right)] += 1
    for level in operators.levels[2:]:
        assert level.far_offset_batches
        particles_by_cell = {
            box.grid_index: box.particle_indices for box in partition.occupied_levels[level.level]
        }
        for source_boxes, target_boxes in level.far_offset_batches.values():
            for source_box, target_box in zip(source_boxes, target_boxes, strict=True):
                particles_source = particles_by_cell[tuple(level.coords[source_box])]
                particles_target = particles_by_cell[tuple(level.coords[target_box])]
                counts[np.ix_(particles_target, particles_source)] += 1
    # Self pairs belong to one near block; its action excludes the singular
    # self interaction. Checking them also catches spurious far self pairs.
    np.testing.assert_array_equal(counts, 1)


@pytest.mark.parametrize("depth", [2, 3])
def test_unrepresentable_sampled_translator_is_rejected_before_leaf_maps(monkeypatch, depth):
    from pyceles.core.operators import mlfmm

    positions = np.zeros((17, 3))
    positions[:, 0] = np.linspace(-0.5, 0.5, len(positions))
    partition = build_uniform_mlfmm_partition(
        positions, particle_circumscribing_radii=np.zeros(len(positions)), depth=depth
    )

    def unexpected_leaf_maps(**kwargs):
        pytest.fail("Catastrophic translators must be rejected before preparing leaf maps")

    monkeypatch.setattr(mlfmm, "_build_numpy_leaf_apply_groups_dense", unexpected_leaf_maps)
    builder = build_single_level_mlfmm_operators if depth == 2 else build_multilevel_mlfmm_operators
    with pytest.raises(ValueError, match="dynamic range"):
        builder(lmax=1, k=1.1, positions=positions, partition=partition, box_order=13)


def test_single_level_full_apply_stays_in_expected_small_fixture_ballpark() -> None:
    positions, radii, lmax, k = _single_level_fixture()
    nm = n_modes(lmax)
    rng = np.random.default_rng(6)
    x = rng.standard_normal(positions.shape[0] * nm) + 1j * rng.standard_normal(
        positions.shape[0] * nm
    )
    plan = resolve_mlfmm_plan(
        positions,
        particle_circumscribing_radii=radii,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=2),
    )
    lut = RadialLUT(
        lmax=12,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    operators = build_single_level_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        radial_lut=lut,
        box_order=6,
        translator_order=6,
    )
    y_near, y_far = apply_single_level_mlfmm(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        operators=operators,
        radial_lut=lut,
    )
    y_exact = _full_exact_apply(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        radial_lut=lut,
    )
    rel = np.linalg.norm((y_near + y_far) - y_exact) / np.linalg.norm(y_exact)
    assert rel < 1.5


def test_multilevel_apply_runs_and_produces_finite_output() -> None:
    positions, radii, lmax, k = _multilevel_fixture()
    nm = n_modes(lmax)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(positions.shape[0] * nm) + 1j * rng.standard_normal(
        positions.shape[0] * nm
    )
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=3,
    )
    operators = build_multilevel_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        radial_lut=None,
        box_order=4,
    )
    y_near, y_far = apply_multilevel_mlfmm(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        operators=operators,
        radial_lut=None,
    )
    assert y_near.shape == x.shape
    assert y_far.shape == x.shape
    assert np.all(np.isfinite(y_near))
    assert np.all(np.isfinite(y_far))


def test_single_level_otf_leaf_apply_matches_grouped_dense() -> None:
    positions, radii, lmax, k = _single_level_fixture()
    nm = n_modes(lmax)
    rng = np.random.default_rng(17)
    x = rng.standard_normal(positions.shape[0] * nm) + 1j * rng.standard_normal(
        positions.shape[0] * nm
    )
    plan = resolve_mlfmm_plan(
        positions,
        particle_circumscribing_radii=radii,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=2),
    )
    lut = RadialLUT(
        lmax=12,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    dense = build_single_level_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        radial_lut=lut,
        box_order=6,
        translator_order=6,
        build_leaf_maps=True,
    )
    otf = build_single_level_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        radial_lut=lut,
        box_order=6,
        translator_order=6,
        build_leaf_maps=False,
    )

    y_near_dense, y_far_dense = apply_single_level_mlfmm(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        operators=dense,
        radial_lut=lut,
    )
    y_near_otf, y_far_otf = apply_single_level_mlfmm(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        operators=otf,
        radial_lut=lut,
    )

    np.testing.assert_allclose(y_near_otf, y_near_dense, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(y_far_otf, y_far_dense, rtol=1.0e-12, atol=1.0e-12)


def test_multilevel_otf_leaf_apply_matches_grouped_dense() -> None:
    positions, radii, lmax, k = _multilevel_fixture()
    nm = n_modes(lmax)
    rng = np.random.default_rng(18)
    x = rng.standard_normal(positions.shape[0] * nm) + 1j * rng.standard_normal(
        positions.shape[0] * nm
    )
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=3,
    )
    dense = build_multilevel_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        radial_lut=None,
        box_order=4,
        build_leaf_maps=True,
    )
    otf = build_multilevel_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        radial_lut=None,
        box_order=4,
        build_leaf_maps=False,
    )

    y_near_dense, y_far_dense = apply_multilevel_mlfmm(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        operators=dense,
        radial_lut=None,
    )
    y_near_otf, y_far_otf = apply_multilevel_mlfmm(
        lmax=lmax,
        k=k,
        positions=positions,
        x=x,
        operators=otf,
        radial_lut=None,
    )

    np.testing.assert_allclose(y_near_otf, y_near_dense, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(y_far_otf, y_far_dense, rtol=1.0e-12, atol=1.0e-12)


def test_mlfmm_populate_warms_exact_leaf_near_cache_directly() -> None:
    positions, radii, lmax, k = _single_level_fixture()
    plan = resolve_mlfmm_plan(
        positions,
        particle_circumscribing_radii=radii,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=2),
    )
    radial_lut = RadialLUT(
        lmax=12,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    single_level = build_single_level_mlfmm_operators(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        radial_lut=radial_lut,
        box_order=6,
        translator_order=6,
        accuracy_level=3,
        order_additive=2,
        dtype=np.complex128,
    )
    coupling = MLFMMCouplingOperator(
        lmax=lmax,
        k=k,
        positions=np.asarray(positions, dtype=float),
        radial_lut=radial_lut,
        resolved_plan=plan,
        dtype=np.dtype(np.complex128),
        cache_translation_blocks=True,
        single_level=single_level,
    )

    assert isinstance(coupling, MLFMMCouplingOperator)
    assert coupling._exact_block_cache == {}
    coupling.populate()

    assert coupling._exact_block_cache is not None
    assert len(coupling._exact_block_cache) > 0


@pytest.mark.parametrize(
    "accuracy, minimum",
    list(enumerate((3, 8, 13, 19, 24, 30, 35, 41), start=1)),
)
def test_mlfmm_order_estimate_extrapolates_small_box_floor(
    accuracy: int,
    minimum: int,
) -> None:
    assert estimate_rokhlin_order(0.0, accuracy=accuracy) == minimum


def test_mlfmm_order_refinement_is_not_limited_by_empirical_floor() -> None:
    assert estimate_rokhlin_order(0.0, accuracy=8) == 41
    assert estimate_rokhlin_order(27.0, accuracy=8) == 48
    assert estimate_rokhlin_order(27.0, accuracy=12) > 48
    assert (
        box_order_rokhlin_like(particle_lmax=3, k=1.0, box_half_size=13.5, accuracy=8, additive=20)
        == 68
    )
    with pytest.raises(ValueError, match="accuracy must be >= 1"):
        estimate_rokhlin_order(27.0, accuracy=0)


def test_mlfmm_options_expose_box_order_policy_controls() -> None:
    positions, radii, lmax, k = _single_level_fixture()
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=2,
    )
    leaf_half_size = float(partition.leaves[0].half_size)

    baseline = box_order_rokhlin_like(
        particle_lmax=lmax,
        k=k,
        box_half_size=leaf_half_size,
    )
    stricter = box_order_rokhlin_like(
        particle_lmax=lmax,
        k=k,
        box_half_size=leaf_half_size,
        accuracy=4,
        additive=4,
    )

    assert stricter > baseline


def test_mlfmm_resolved_plan_summary_uses_canonical_vocabulary() -> None:
    positions, radii, _lmax, _k = _single_level_fixture()
    plan = resolve_mlfmm_plan(
        positions,
        particle_circumscribing_radii=radii,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=2),
    )

    summary = plan.summary()

    assert summary == {
        "stage": str(plan.stage),
        "selected_depth": int(plan.selected_depth),
        "depth_from_occupancy": int(plan.depth_from_occupancy),
        "depth_from_size_floor": int(plan.depth_from_size_floor),
        "occupied_leaf_count": int(plan.occupied_leaf_count),
        "max_particles_per_leaf": int(plan.max_particles_per_leaf),
        "root_side_length": float(plan.root_side_length),
        "leaf_side_length": float(plan.leaf_side_length),
        "max_global_radius": float(plan.max_global_radius),
    }


def test_mlfmm_coupling_hierarchy_diagnostics_align_with_cupy_vocabulary() -> None:
    positions, radii, lmax, k = _resolved_multilevel_stage_fixture()
    radial_lut = RadialLUT(
        lmax=12,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    coupling = prepare_mlfmm_coupling(
        lmax=lmax,
        k=k,
        positions=positions,
        particle_circumscribing_radii=radii,
        radial_lut=radial_lut,
        options=MLFMMOptions(
            max_leaf_particles=1,
            max_depth=4,
            accuracy_level=1,
            order_additive=0,
        ),
        dtype=np.complex128,
    )

    assert isinstance(coupling, MLFMMCouplingOperator)
    assert str(coupling.resolved_plan.stage) == "multilevel"
    assert coupling.multilevel is not None
    multilevel = coupling.multilevel

    plan_summary = coupling.plan_summary()
    hierarchy = coupling.hierarchy_diagnostics()

    assert plan_summary == coupling.resolved_plan.summary()
    assert hierarchy["stage"] == "multilevel"
    assert hierarchy["leaf_level"] == int(multilevel.leaf_level)
    assert hierarchy["hf_start_level"] == int(multilevel.hf_start_level)
    assert hierarchy["hf_end_level"] == int(multilevel.hf_end_level)

    transfer_edges = hierarchy["transfer_edges"]
    assert isinstance(transfer_edges, list)
    assert len(transfer_edges) == len(multilevel.transfers)

    levels_diag = hierarchy["levels"]
    assert isinstance(levels_diag, dict)
    assert levels_diag["n_levels"] == len(multilevel.levels)
    assert levels_diag["translator_orders"] == [
        int(level.translator_order) for level in multilevel.levels
    ]
    assert levels_diag["grid_orders"] == [int(level.grid_order) for level in multilevel.levels]
    assert levels_diag["direction_counts"] == sorted(
        {int(level.directional.grid.directions.shape[0]) for level in multilevel.levels}
    )

    level_rows = levels_diag["levels"]
    assert isinstance(level_rows, list)
    assert len(level_rows) == len(multilevel.levels)
    assert level_rows[-1]["level"] == int(multilevel.leaf_level)
    assert level_rows[-1]["n_boxes"] == int(multilevel.levels[-1].coords.shape[0])


def test_mlfmm_coupling_memory_diagnostics_report_leaf_modes() -> None:
    positions, radii, lmax, k = _resolved_multilevel_stage_fixture()
    radial_lut = RadialLUT(
        lmax=12,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    dense = prepare_mlfmm_coupling(
        lmax=lmax,
        k=k,
        positions=positions,
        particle_circumscribing_radii=radii,
        radial_lut=radial_lut,
        options=MLFMMOptions(
            max_leaf_particles=1,
            max_depth=4,
            accuracy_level=1,
            order_additive=0,
        ),
        dtype=np.complex128,
        build_leaf_maps=True,
    )
    otf = prepare_mlfmm_coupling(
        lmax=lmax,
        k=k,
        positions=positions,
        particle_circumscribing_radii=radii,
        radial_lut=radial_lut,
        options=MLFMMOptions(
            max_leaf_particles=1,
            max_depth=4,
            accuracy_level=1,
            order_additive=0,
        ),
        dtype=np.complex128,
        build_leaf_maps=False,
    )

    assert isinstance(dense, MLFMMCouplingOperator)
    assert isinstance(otf, MLFMMCouplingOperator)

    dense_diag = dense.memory_diagnostics()
    otf_diag = otf.memory_diagnostics()

    assert dense_diag["stage"] == "multilevel"
    assert otf_diag["stage"] == "multilevel"
    assert dense_diag["plan_summary"] == otf_diag["plan_summary"]

    dense_leaf = dense_diag["leaf_apply"]
    otf_leaf = otf_diag["leaf_apply"]
    assert isinstance(dense_leaf, dict)
    assert isinstance(otf_leaf, dict)
    assert dense_leaf["mode"] == "dense"
    assert otf_leaf["mode"] == "on_the_fly"
    assert dense_leaf["group_count"] == otf_leaf["group_count"]
    assert dense_leaf["aggregation_bytes"] > 0
    assert dense_leaf["pair_delta_bytes"] == 0
    assert otf_leaf["aggregation_bytes"] == 0
    assert otf_leaf["pair_delta_bytes"] > 0

    dense_ws = dense_diag["workspace_bytes"]
    otf_ws = otf_diag["workspace_bytes"]
    assert isinstance(dense_ws, dict)
    assert isinstance(otf_ws, dict)
    assert dense_ws["full_far_hierarchy_bytes"] == otf_ws["full_far_hierarchy_bytes"]
    assert dense_ws["near_total_bytes_estimate"] == otf_ws["near_total_bytes_estimate"]


def test_multilevel_transfer_anterpolation_is_interpolation_transpose() -> None:
    matrix = directional_interpolation(14, 14).matrix
    anterpolation = directional_anterpolation(14, 14)
    rng = np.random.default_rng(15)
    u = rng.standard_normal(matrix.shape[1]) + 1j * rng.standard_normal(matrix.shape[1])
    v = rng.standard_normal(matrix.shape[0]) + 1j * rng.standard_normal(matrix.shape[0])
    lhs = np.vdot(matrix @ u, v)
    rhs = np.vdot(u, anterpolation.matrix @ v)
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-12, atol=1.0e-12)


def test_directional_receive_adjoint_factors_match_canonical_basis() -> None:
    transforms = directional_transforms(8, grid_order=8)
    np.testing.assert_array_equal(transforms.Fth_adj, transforms.Fth.conj().T)
    np.testing.assert_array_equal(transforms.Fph_adj, transforms.Fph.conj().T)


@pytest.mark.reference
@pytest.mark.slow
def test_multilevel_upward_transfer_matches_exact_recenter_oracle(transfer_scaffold) -> None:
    scaffold, k = transfer_scaffold
    transfer = scaffold.transfer
    shift = sorted(transfer.batches_by_shift)[0]
    child_idx_batch, parent_idx_batch = transfer.batches_by_shift[shift]
    child_idx = int(child_idx_batch[0])
    parent_idx = int(parent_idx_batch[0])
    child_level = scaffold.levels[scaffold.child_level]
    parent_level = scaffold.levels[scaffold.parent_level]

    rng = np.random.default_rng(123)
    child_box_state = rng.standard_normal(
        n_modes(child_level.box_order)
    ) + 1j * rng.standard_normal(n_modes(child_level.box_order))
    child_channels = np.vstack(
        box_outgoing_to_directional(child_level.directional, child_box_state)
    )
    child_reindexed = child_channels[:, child_level.directional.grid.reflection_permutation]
    parent_reindexed = child_reindexed @ transfer.interpolation.matrix.T
    parent_channels = parent_reindexed[:, parent_level.directional.grid.reflection_permutation]
    sampled_parent_channels = (
        parent_channels
        * np.asarray(transfer.phase_up_by_shift[shift], dtype=np.complex128)[None, :]
    )

    delta = np.asarray(
        parent_level.centers[parent_idx] - child_level.centers[child_idx], dtype=float
    )
    exact_parent_state = translation_block_rect(
        parent_level.box_order,
        child_level.box_order,
        k,
        delta,
        ab5=translation_ab5_table(
            max(parent_level.box_order, child_level.box_order), dtype=np.complex128
        ),
        family="interior",
    ) @ np.asarray(child_box_state, dtype=np.complex128)
    exact_parent_channels = np.vstack(
        box_outgoing_to_directional(parent_level.directional, exact_parent_state)
    )
    rel = np.linalg.norm(sampled_parent_channels - exact_parent_channels) / np.linalg.norm(
        exact_parent_channels
    )
    assert rel < 0.80


@pytest.mark.reference
@pytest.mark.slow
def test_multilevel_downward_transfer_matches_exact_recenter_oracle(transfer_scaffold) -> None:
    scaffold, k = transfer_scaffold
    transfer = scaffold.transfer
    shift = sorted(transfer.batches_by_shift)[0]
    child_idx_batch, parent_idx_batch = transfer.batches_by_shift[shift]
    child_idx = int(child_idx_batch[0])
    parent_idx = int(parent_idx_batch[0])
    child_level = scaffold.levels[scaffold.child_level]
    parent_level = scaffold.levels[scaffold.parent_level]

    rng = np.random.default_rng(321)
    parent_channels = rng.standard_normal(
        (2, parent_level.directional.grid.directions.shape[0])
    ) + 1j * rng.standard_normal((2, parent_level.directional.grid.directions.shape[0]))
    shifted = (
        parent_channels
        * np.asarray(transfer.phase_down_by_shift[shift], dtype=np.complex128)[None, :]
    )
    shifted_reindexed = shifted[:, parent_level.directional.grid.reflection_permutation]
    child_reindexed = shifted_reindexed @ transfer.anterpolation.matrix.T
    child_channels = child_reindexed[:, child_level.directional.grid.reflection_permutation]
    sampled_child_state = directional_to_box_regular(
        child_level.directional,
        child_channels[0],
        child_channels[1],
    )

    delta = np.asarray(
        child_level.centers[child_idx] - parent_level.centers[parent_idx], dtype=float
    )
    parent_state = directional_to_box_regular(
        parent_level.directional,
        parent_channels[0],
        parent_channels[1],
    )
    exact_child_state = translation_block_rect(
        child_level.box_order,
        parent_level.box_order,
        k,
        delta,
        ab5=translation_ab5_table(
            max(child_level.box_order, parent_level.box_order), dtype=np.complex128
        ),
        family="interior",
    ) @ np.asarray(parent_state, dtype=np.complex128)
    rel = np.linalg.norm(sampled_child_state - exact_child_state) / np.linalg.norm(
        exact_child_state
    )
    assert rel < 0.50


def test_leaf_receive_shared_memory_falls_back_to_four_warps_at_order_50() -> None:
    """A high-order receive fits by shrinking reduction scratch only."""

    limit = 0xC000
    assert _leaf_otf_receive_shared_bytes(50, 256) == 0xC3F8
    assert _leaf_otf_receive_shared_bytes(50, 128) == 0xBBF8
    assert _leaf_otf_receive_shared_bytes(50, 64) == 0xB7F8
    assert (
        _leaf_otf_receive_threads(
            full_order=50,
            max_threads_per_block=1024,
            shared_mem_per_block=limit,
        )
        == 128
    )


def test_leaf_receive_shared_memory_rejects_order_above_static_limit() -> None:
    """Fail before launch when even one warp cannot fit the static translation tables."""

    with pytest.raises(ValueError, match="static shared-memory limit"):
        _leaf_otf_receive_threads(
            full_order=52,
            max_threads_per_block=1024,
            shared_mem_per_block=0xC000,
        )


@pytest.mark.fake_gpu
def test_leaf_aggregation_rejects_oversized_tables_before_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Order 52 exceeds 48 KiB without receive reduction scratch as well."""
    assert _leaf_otf_translation_shared_bytes(52) == 0xC1A8
    runtime = SimpleNamespace(
        getDevice=lambda: 0,
        getDeviceProperties=lambda device: {"sharedMemPerBlock": 0xC000},
    )
    cupy = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))
    monkeypatch.setattr(
        "pyceles.core.operators.mlfmm_cupy._leaf_otf_aggregate_fused_raw_kernel",
        lambda *args, **kwargs: pytest.fail("oversized tables reached CUDA compilation"),
    )
    with pytest.raises(ValueError, match=r"aggregation.*required=49576.*available=49152"):
        _launch_leaf_otf_aggregate_fused(
            pair_deltas=None,
            particle_indices=None,
            row_indices=np.zeros(1),
            target_rows=None,
            x_states=None,
            out=None,
            tables=cast(CuPyLeafTranslationTablesData, SimpleNamespace(full_order=52)),
            occupancy=1,
            box_nm=1,
            nmodes=1,
            nrhs=1,
            cupy=cupy,
        )


def test_leaf_recurrence_removes_order_51_shared_memory_barrier() -> None:
    assert _leaf_otf_translation_shared_bytes(51) == 47808
    assert _leaf_otf_receive_shared_bytes(51, 64) == 48832
    assert (
        _leaf_otf_receive_threads(
            full_order=51, max_threads_per_block=1024, shared_mem_per_block=49152
        )
        == 64
    )
