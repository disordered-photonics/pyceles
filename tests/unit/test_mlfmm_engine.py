from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from pyceles._optional import asnumpy
from pyceles.core.geometry_bounds import conservative_set_diameter
from pyceles.core.indexing import n_modes
from pyceles.core.operators.coupling_pairwise import PairwiseCouplingOperator
from pyceles.core.operators.coupling_pairwise_cupy import CuPyPairwiseCouplingOperator
from pyceles.core.operators.mlfmm import (
    MLFMMCouplingOperator,
    MLFMMOptions,
    _opposite_octant,
    apply_sampled_mlfmm,
    build_sampled_mlfmm_hierarchy,
    estimate_rokhlin_order,
    prepare_mlfmm_coupling,
    resolve_mlfmm_plan,
    translation_order_rokhlin_like,
)
from pyceles.core.operators.mlfmm_cupy import (
    CuPyMLFMMCouplingOperator,
    build_mlfmm_cupy_host_cache,
    prepare_mlfmm_cupy_coupling,
)
from pyceles.core.operators.mlfmm_directional import (
    box_outgoing_to_directional,
    directional_to_box_regular,
    directional_transfer,
    directional_transforms,
    structured_directional_transforms,
)
from pyceles.core.operators.mlfmm_partition import (
    MLFMMBox,
    build_uniform_mlfmm_partition,
    root_cube,
    uniform_box_coords,
)
from pyceles.core.operators.mlfmm_transfer import apply_directional_transfer
from pyceles.core.particles import Sphere
from pyceles.core.translation import (
    RadialLUT,
    translate_coefficients,
    translation_ab5_table,
    translation_block,
)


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


@pytest.mark.parametrize("depth", (2, 3))
def test_prepare_matvec_sizes_mlfmm_radials_after_partition(
    monkeypatch, sampled_mlfmm_positions, depth: int
) -> None:
    import pyceles.core.operators.prepare as preparation

    def unexpected_eager_lut(*args, **kwargs):
        raise AssertionError("MLFMM radial tables belong to the resolved near partition.")

    monkeypatch.setattr(preparation, "RadialLUT", unexpected_eager_lut)
    positions = sampled_mlfmm_positions(depth)
    particles = [Sphere(tuple(position), 0.04, 1.7) for position in positions]
    prepared = preparation.prepare_matvec(
        lmax=1,
        k=1.3,
        particles=particles,
        radial_lut_dr=0.01,
        operator_dtype=np.complex64,
        coupling_backend="mlfmm",
        mlfmm_options=MLFMMOptions(
            max_leaf_particles=2, max_depth=depth, accuracy_level=1, order_additive=0
        ),
    )
    coupling = prepared.coupling
    assert isinstance(coupling, MLFMMCouplingOperator)
    assert coupling.resolved_plan.selected_depth == depth
    lut = coupling.radial_lut
    assert lut.max_degree == 2
    assert lut.dtype == np.dtype(np.complex128)
    assert lut.dr == 0.01
    assert lut.r_grid[-1] < conservative_set_diameter(positions)
    partition = coupling.resolved_plan.partition
    queries = 0
    for first, second in partition.leaf_near_pairs:
        for i in partition.leaves[first].particle_indices:
            for j in partition.leaves[second].particle_indices:
                if i != j:
                    distance = np.linalg.norm(positions[i] - positions[j])
                    assert distance <= lut.r_grid[-1]
                    queries += 1
    assert queries > 0


def test_mlfmm_direct_fallback_with_one_particle_needs_no_radial_table(monkeypatch) -> None:
    import pyceles.core.operators.mlfmm as mlfmm

    def unexpected_radial_lut(*args, **kwargs):
        raise AssertionError("A single particle has no outgoing coupling query.")

    monkeypatch.setattr(mlfmm, "RadialLUT", unexpected_radial_lut)
    coupling = prepare_mlfmm_coupling(
        lmax=3,
        k=1.3,
        positions=np.zeros((1, 3)),
        particle_circumscribing_radii=np.array([0.1]),
    )
    assert isinstance(coupling, PairwiseCouplingOperator)
    assert coupling.radial_lut is None
    assert coupling.ab5 is None


def test_mlfmm_explicit_radial_policy_is_preserved_and_unambiguous(monkeypatch) -> None:
    import pyceles.core.operators.mlfmm_cupy as device
    import pyceles.core.operators.mlfmm_reception_cupy as receiving

    def unexpected_device_import():
        raise AssertionError("Unsupported radial policy must fail before device preparation.")

    monkeypatch.setattr(device, "import_cupy", unexpected_device_import)
    monkeypatch.setattr(receiving, "import_cupy", unexpected_device_import)
    positions, radii, k = _adjoint_hierarchy_fixture()
    lut = RadialLUT(6, k, 5000.0, 1.0, interpolation="nearest", dtype=np.complex64)
    options = MLFMMOptions(max_leaf_particles=1, max_depth=2, accuracy_level=1)
    with pytest.raises(ValueError, match="either radial_lut or radial_lut_dr"):
        prepare_mlfmm_coupling(
            lmax=1,
            k=k,
            positions=positions,
            particle_circumscribing_radii=radii,
            options=options,
            radial_lut=lut,
            radial_lut_dr=0.0,
        )
    coupling = prepare_mlfmm_coupling(
        lmax=1,
        k=k,
        positions=positions,
        particle_circumscribing_radii=radii,
        options=options,
        radial_lut=lut,
    )
    assert isinstance(coupling, MLFMMCouplingOperator)
    assert coupling.radial_lut.dtype == np.dtype(np.complex128)
    assert coupling.radial_lut.max_degree == lut.max_degree
    assert coupling.radial_lut.interpolation == "nearest"
    assert coupling.radial_lut.dr == lut.dr
    np.testing.assert_array_equal(coupling.radial_lut.r_grid, lut.r_grid)
    for prepare in (
        build_mlfmm_cupy_host_cache,
        prepare_mlfmm_cupy_coupling,
        device.prepare_mlfmm_cupy_data,
    ):
        with pytest.raises(ValueError, match="requires linear radial-table interpolation"):
            prepare(coupling)
    with pytest.raises(ValueError, match="requires linear radial-table interpolation"):
        receiving.CuPyMLFMMRegularReception(
            coupling.hierarchy,
            lmax_out=2,
            compute_dtype=coupling.near_dtype,
            accum_dtype=np.complex128,
            radial_lut=coupling.radial_lut,
        )


@pytest.mark.parametrize("lut_lmax", (0, 1, 3))
def test_cupy_host_cache_packs_near_radials_at_source_order(lut_lmax: int) -> None:
    """Host packing must match the CUDA kernel stride, independently of LUT order."""
    positions, radii, k = _adjoint_hierarchy_fixture()
    radial_lut = RadialLUT(max_degree=2 * lut_lmax, k=k, r_max=5000.0, dr=1.0)

    def prepare():
        return prepare_mlfmm_coupling(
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
        )

    if lut_lmax < 1:
        with pytest.raises(ValueError, match="radial table must cover the requested order"):
            prepare()
        return
    coupling = prepare()
    assert isinstance(coupling, MLFMMCouplingOperator)

    cache = build_mlfmm_cupy_host_cache(coupling)
    reference = RadialLUT(max_degree=2, k=k, r_max=5000.0, dr=1.0)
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
    lut = RadialLUT(max_degree=6, k=k, r_max=5000.0, dr=1.0)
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
            lmax=1,
            k=k,
            positions=positions,
            radial_lut=lut.with_storage(max_degree=2, dtype=dtype),
            dtype=np.dtype(dtype),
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
def test_mlfmm_adjoint_matches_inner_product_across_hierarchy_depths(
    max_depth: int,
) -> None:
    """The exact-near plus sampled-far MLFMM map has a valid Hermitian adjoint."""

    positions, radii, k = _adjoint_hierarchy_fixture()
    radial_lut = RadialLUT(max_degree=16, k=k, r_max=5000.0, dr=1.0, dtype=np.complex128)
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
    )
    assert isinstance(coupling, MLFMMCouplingOperator)
    assert coupling.resolved_plan.selected_depth == max_depth
    rng = np.random.default_rng(20260912 + max_depth)
    n_unknowns = positions.shape[0] * n_modes(1)
    x = rng.standard_normal(n_unknowns) + 1j * rng.standard_normal(n_unknowns)
    y = rng.standard_normal(n_unknowns) + 1j * rng.standard_normal(n_unknowns)

    lhs = np.vdot(coupling.apply(x), y)
    rhs = np.vdot(x, coupling.apply_adjoint(y))
    np.testing.assert_allclose(lhs, rhs, rtol=5e-12, atol=5e-12)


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
def transfer_operators():
    positions, radii, lmax, k = _transfer_fixture()
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=3,
    )
    operators = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
    )
    return operators, lmax, k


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
        max_degree=24,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    operators = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        translator_order=6,
    )

    y_near, _y_far = apply_sampled_mlfmm(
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
    operators = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        translator_order=6,
    )

    y_near, y_far = apply_sampled_mlfmm(
        x=x,
        operators=operators,
        radial_lut=None,
        near_dtype=np.complex64,
    )
    assert y_near.dtype == np.dtype(np.complex64)
    assert y_far.shape == x.shape
    assert y_far.dtype == np.dtype(np.complex128)
    assert np.all(np.isfinite(y_far))


def test_multilevel_build_produces_sensible_levels_and_offset_batches() -> None:
    positions, radii, lmax, k = _multilevel_fixture()
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=3,
    )
    operators = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        translator_order=4,
    )

    assert operators.leaf_level == 3
    assert operators.hf_start_level == 2
    assert tuple(operators.levels) == (2, 3)
    assert [len(level.coords) for level in operators.levels.values()] == [8, 8]
    assert len(operators.transfers) == 1
    assert any(len(level.far_offset_batches) > 0 for level in operators.levels.values())


def test_multilevel_retains_coarse_far_ownership_for_short_wavelength() -> None:
    positions, radii, lmax, _k = _multilevel_fixture()
    k_small_wavelength = 2.0 * np.pi / 150.0
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=4,
    )
    operators = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k_small_wavelength,
        positions=positions,
        partition=partition,
        translator_order=4,
    )

    assert operators.hf_start_level == 2
    assert operators.leaf_level == 4
    assert any(len(level.far_offset_batches) > 0 for level in operators.levels.values())


def test_boundary_aligned_particle_cells_are_independent_of_length_units() -> None:
    # Before padding, every point lies on a subdivision plane.
    positions = np.zeros((17, 3))
    positions[:, 0] = np.linspace(-1, 1, len(positions))

    def cells(points: np.ndarray) -> np.ndarray:
        center, half_size = root_cube(points)
        return uniform_box_coords(points, root_center=center, root_half_size=half_size, depth=4)

    reference = cells(positions)
    for scale in (1e-9, 1e9):
        np.testing.assert_array_equal(cells(positions * scale), reference)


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
    operators = build_sampled_mlfmm_hierarchy(
        lmax=1,
        k=2.0 * np.pi / 550.0,
        positions=positions,
        partition=partition,
        translator_order=4,
    )
    assert operators.hf_start_level == 2
    assert operators.leaf_level == depth

    counts = np.zeros((len(positions), len(positions)), dtype=int)
    for left, right in partition.leaf_near_pairs:
        particles_left = partition.leaves[left].particle_indices
        particles_right = partition.leaves[right].particle_indices
        counts[np.ix_(particles_right, particles_left)] += 1
        if left != right:
            counts[np.ix_(particles_left, particles_right)] += 1
    for level in operators.levels.values():
        assert level.far_offset_batches
        # Independently map particle positions to this level instead of using
        # the sampled hierarchy's leaf-derived ancestor coordinates.
        particle_cells = uniform_box_coords(
            positions,
            root_center=partition.root_center,
            root_half_size=partition.root_half_size,
            depth=level.level,
        )
        particles_by_cell = {
            tuple(cell): np.flatnonzero(np.all(particle_cells == cell, axis=1))
            for cell in np.unique(particle_cells, axis=0)
        }
        for source_boxes, target_boxes in level.far_offset_batches.values():
            assert np.all(source_boxes[1:] > source_boxes[:-1])
            assert np.all(target_boxes[1:] > target_boxes[:-1])
            for source_box, target_box in zip(source_boxes, target_boxes, strict=True):
                particles_source = particles_by_cell[tuple(level.coords[source_box])]
                particles_target = particles_by_cell[tuple(level.coords[target_box])]
                counts[np.ix_(particles_target, particles_source)] += 1
    for transfer in operators.transfers:
        child_batches = []
        for child_ids, parent_ids in transfer.batches_by_shift.values():
            assert np.all(child_ids[1:] > child_ids[:-1])
            assert np.all(parent_ids[1:] > parent_ids[:-1])
            child_batches.append(child_ids)
        np.testing.assert_array_equal(
            np.sort(np.concatenate(child_batches)),
            np.arange(len(operators.levels[transfer.child_level].coords)),
        )
    # Self pairs belong to one near block; its action excludes the singular
    # self interaction. Checking them also catches spurious far self pairs.
    np.testing.assert_array_equal(counts, 1)


def test_single_level_offset_batches_are_strictly_increasing() -> None:
    positions = np.random.default_rng(20261210).uniform(-300.0, 300.0, (80, 3))
    partition = build_uniform_mlfmm_partition(
        positions, particle_circumscribing_radii=np.ones(len(positions)), depth=2
    )
    operators = build_sampled_mlfmm_hierarchy(
        lmax=1,
        k=2.0 * np.pi / 550.0,
        positions=positions,
        partition=partition,
        translator_order=4,
    )
    assert not operators.transfers
    far = operators.levels[2].far_offset_batches
    assert far
    for source_ids, destination_ids in far.values():
        assert np.all(source_ids[1:] > source_ids[:-1])
        assert np.all(destination_ids[1:] > destination_ids[:-1])


def test_far_offset_schedule_handles_coordinates_beyond_packed_range():
    from pyceles.core.operators.mlfmm import _far_offset_batches

    shift = 2**40
    coords = np.array(
        [
            [0, 0, 0],
            [1, 1, 1],
            [2, 1, 0],
            [3, 0, 0],
            [shift, shift, shift],
            [shift, shift, shift + 2],
            [shift + 1, shift, shift + 3],
        ],
        dtype=np.int64,
    )
    expected: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for source, src in enumerate(coords):
        for target, dst in enumerate(coords):
            delta = dst - src
            if np.max(abs(delta)) > 1 and np.max(abs(dst // 2 - src // 2)) <= 1:
                x, y, z = (int(value) for value in delta)
                expected.setdefault((x, y, z), []).append((source, target))
    actual = _far_offset_batches(coords)
    assert actual.keys() == expected.keys()
    for offset, (sources, targets) in actual.items():
        np.testing.assert_array_equal(np.column_stack((sources, targets)), expected[offset])


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("malformed", ["ids", "coordinates"])
def test_sampled_builder_rejects_noncanonical_leaf_order(depth, malformed):
    from dataclasses import replace

    positions = np.array([[-3.0, -3.0, -3.0], [3.0, 3.0, 3.0]])
    partition = build_uniform_mlfmm_partition(
        positions, particle_circumscribing_radii=np.full(2, 0.1), depth=depth
    )
    first, second = partition.leaves
    leaves = (
        (second, first)
        if malformed == "ids"
        else (
            replace(first, grid_index=second.grid_index),
            replace(second, grid_index=first.grid_index),
        )
    )
    with pytest.raises(ValueError, match="increasing coordinate order"):
        build_sampled_mlfmm_hierarchy(
            lmax=1,
            k=1.0,
            positions=positions,
            partition=replace(partition, leaves=leaves),
            translator_order=2,
        )


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("depth", [2, 4])
def test_resident_propagation_matches_explicit_level_accumulation(adjoint, depth):
    """Compare the compact recurrence to an explicit all-level construction."""
    from pyceles.core.operators.mlfmm import _propagate_sampled_directions

    rng = np.random.default_rng(763)
    positions = rng.uniform(-3, 3, (31, 3))
    partition = build_uniform_mlfmm_partition(
        positions, particle_circumscribing_radii=np.full(len(positions), 0.01), depth=depth
    )
    operators = build_sampled_mlfmm_hierarchy(
        lmax=1, k=1.1 + 0.08j, positions=positions, partition=partition, translator_order=3
    )
    shapes = {
        level.level: (len(level.coords), 2, len(level.grid.directions), 2)
        for level in operators.levels.values()
    }
    leaf = rng.normal(size=shapes[depth]) + 1j * rng.normal(size=shapes[depth])
    saved = leaf.copy()
    leaf.setflags(write=False)
    outgoing = {level: np.zeros(shape, dtype=np.complex128) for level, shape in shapes.items()}
    outgoing[depth] = leaf
    incoming = {level: np.zeros(shape, dtype=np.complex128) for level, shape in shapes.items()}
    for transfer in reversed(operators.transfers):
        mapping = transfer.anterpolation.transpose() if adjoint else transfer.interpolation
        for shift, (children, parents) in transfer.batches_by_shift.items():
            phase = (
                transfer.phase_by_octant[_opposite_octant(shift)].conj()
                if adjoint
                else transfer.phase_by_octant[shift]
            )
            mapped = apply_directional_transfer(outgoing[transfer.child_level][children], mapping)
            np.add.at(outgoing[transfer.parent_level], parents, mapped * phase[None, None, :, None])
    for level in operators.levels.values():
        for offset, (source, target) in level.far_offset_batches.items():
            diagonal = level.offset_diagonals[offset]
            if adjoint:
                source, target = target, source
                diagonal = diagonal.conj()
            np.add.at(
                incoming[level.level],
                target,
                outgoing[level.level][source] * diagonal[None, None, :, None],
            )
    for transfer in operators.transfers:
        mapping = transfer.interpolation.transpose() if adjoint else transfer.anterpolation
        for shift, (children, parents) in transfer.batches_by_shift.items():
            phase = (
                transfer.phase_by_octant[shift].conj()
                if adjoint
                else transfer.phase_by_octant[_opposite_octant(shift)]
            )
            shifted = incoming[transfer.parent_level][parents] * phase[None, None, :, None]
            np.add.at(
                incoming[transfer.child_level],
                children,
                apply_directional_transfer(shifted, mapping),
            )
    actual = _propagate_sampled_directions(leaf, operators, adjoint=adjoint)
    np.testing.assert_allclose(actual, incoming[depth], rtol=2e-12, atol=2e-12)
    np.testing.assert_array_equal(leaf, saved)


@pytest.mark.parametrize("out_dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("near_dtype", [np.complex64, np.complex128])
def test_numpy_near_far_combination_owns_output_and_keeps_wide_sum(out_dtype, near_dtype):
    from pyceles.core.operators.mlfmm import _combine_near_far_outputs

    near = np.array([1e8 + 1e8j, -1e8 + 1e8j], dtype=near_dtype)
    far = np.array([-1e8 + 1 - (1e8 + 2) * 1j, 1e8 + 3 - (1e8 - 4) * 1j])
    actual = _combine_near_far_outputs(near, far, out_dtype=np.dtype(out_dtype))
    expected = (near.astype(np.complex128) + far).astype(out_dtype)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.dtype(out_dtype)
    assert not np.shares_memory(actual, near)
    assert not np.shares_memory(actual, far)
    near.fill(0)
    far.fill(0)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("depth", [2, 3])
def test_unrepresentable_sampled_translator_is_rejected_before_particle_basis(monkeypatch, depth):
    from pyceles.core.operators import mlfmm

    positions = np.zeros((17, 3))
    positions[:, 0] = np.linspace(-0.5, 0.5, len(positions))
    partition = build_uniform_mlfmm_partition(
        positions, particle_circumscribing_radii=np.zeros(len(positions)), depth=depth
    )

    def unexpected_particle_basis(*args, **kwargs):
        pytest.fail("Catastrophic translators must be rejected before preparing particle patterns")

    monkeypatch.setattr(mlfmm, "sampled_particle_basis", unexpected_particle_basis)
    with pytest.raises(ValueError, match="dynamic range"):
        build_sampled_mlfmm_hierarchy(
            lmax=1, k=1.1, positions=positions, partition=partition, translator_order=13
        )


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
        max_degree=24,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    operators = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        translator_order=6,
    )
    y_near, y_far = apply_sampled_mlfmm(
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
    operators = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=partition,
        translator_order=4,
    )
    y_near, y_far = apply_sampled_mlfmm(
        x=x,
        operators=operators,
        radial_lut=None,
    )
    assert y_near.shape == x.shape
    assert y_far.shape == x.shape
    assert y_far.dtype == np.dtype(np.complex128)
    assert np.all(np.isfinite(y_near))
    assert np.all(np.isfinite(y_far))


def test_mlfmm_populate_warms_exact_leaf_near_cache_directly() -> None:
    positions, radii, lmax, k = _single_level_fixture()
    plan = resolve_mlfmm_plan(
        positions,
        particle_circumscribing_radii=radii,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=2),
    )
    radial_lut = RadialLUT(
        max_degree=24,
        k=k,
        r_max=float(np.max(np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2))),
        dr=5.0,
    )
    single_level = build_sampled_mlfmm_hierarchy(
        lmax=lmax,
        k=k,
        positions=positions,
        partition=plan.partition,
        translator_order=6,
    )
    coupling = MLFMMCouplingOperator(
        hierarchy=single_level,
        radial_lut=radial_lut,
        resolved_plan=plan,
        dtype=np.dtype(np.complex128),
        cache_translation_blocks=True,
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
def test_mlfmm_order_estimate_uses_linear_small_box_floor(
    accuracy: int,
    minimum: int,
) -> None:
    assert estimate_rokhlin_order(0.0, accuracy=accuracy) == minimum


def test_mlfmm_order_refinement_is_not_limited_by_empirical_floor() -> None:
    assert estimate_rokhlin_order(0.0, accuracy=8) == 41
    assert estimate_rokhlin_order(27.0, accuracy=8) == 48
    assert estimate_rokhlin_order(27.0, accuracy=12) > 48
    assert (
        translation_order_rokhlin_like(
            particle_lmax=3, k=1.0, box_half_size=13.5 / np.sqrt(2), accuracy=8, additive=20
        )
        == 68
    )
    with pytest.raises(ValueError, match="accuracy must be >= 1"):
        estimate_rokhlin_order(27.0, accuracy=0)


def test_mlfmm_options_expose_translation_order_policy_controls() -> None:
    positions, radii, lmax, k = _single_level_fixture()
    partition = build_uniform_mlfmm_partition(
        positions,
        particle_circumscribing_radii=radii,
        depth=2,
    )
    leaf_half_size = float(partition.leaves[0].half_size)

    baseline = translation_order_rokhlin_like(
        particle_lmax=lmax,
        k=k,
        box_half_size=leaf_half_size,
    )
    stricter = translation_order_rokhlin_like(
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
        max_degree=24,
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
    multilevel = coupling.hierarchy

    plan_summary = coupling.plan_summary()
    hierarchy = coupling.hierarchy_diagnostics()

    assert plan_summary == coupling.resolved_plan.summary()
    assert hierarchy["stage"] == "multilevel"
    assert hierarchy["leaf_level"] == int(multilevel.leaf_level)
    assert hierarchy["hf_start_level"] == int(multilevel.hf_start_level)

    transfer_edges = hierarchy["transfer_edges"]
    assert isinstance(transfer_edges, list)
    assert len(transfer_edges) == len(multilevel.transfers)

    levels_diag = hierarchy["levels"]
    assert isinstance(levels_diag, dict)
    assert levels_diag["n_levels"] == len(multilevel.levels)
    assert levels_diag["translator_orders"] == [
        int(level.translator_order) for level in multilevel.levels.values()
    ]
    assert levels_diag["grid_orders"] == [
        int(level.grid.order) for level in multilevel.levels.values()
    ]
    assert levels_diag["direction_counts"] == sorted(
        {int(level.grid.directions.shape[0]) for level in multilevel.levels.values()}
    )

    level_rows = levels_diag["levels"]
    assert isinstance(level_rows, list)
    assert len(level_rows) == len(multilevel.levels)
    assert level_rows[-1]["level"] == int(multilevel.leaf_level)
    assert level_rows[-1]["n_boxes"] == int(
        multilevel.levels[multilevel.leaf_level].coords.shape[0]
    )

    memory = coupling.memory_diagnostics()
    workspace = memory["workspace_bytes"]
    assert isinstance(workspace, dict)
    active = multilevel.levels.values()
    level_bytes = [len(level.coords) * 2 * len(level.grid.directions) * 16 for level in active]
    assert workspace["outgoing_hierarchy_bytes"] == sum(level_bytes)
    assert workspace["incoming_adjacent_levels_peak_bytes"] == max(
        level_bytes[0], *(a + b for a, b in pairwise(level_bytes))
    )
    assert workspace["resident_directional_peak_bytes_estimate"] == max(
        sum(level_bytes) + level_bytes[0],
        *(
            sum(level_bytes[i:]) + level_bytes[i - 1] + level_bytes[i]
            for i in range(1, len(level_bytes))
        ),
    )
    prepared = memory["prepared_bytes"]
    assert isinstance(prepared, dict)
    assert prepared["particle_basis_bytes"] == multilevel.particle_basis.nbytes
    leaf_data = memory["leaf_apply"]
    assert isinstance(leaf_data, dict)
    assert leaf_data["group_count"] == len(multilevel.leaf_groups)
    assert leaf_data["pair_delta_bytes"] == positions.shape[0] * 3 * np.dtype(float).itemsize
    # Geometry is shared by forward/adjoint reception. Transposed spectral
    # factors must not be accounted for as a second prepared allocation.
    unique_maps = {id(edge.interpolation): edge.interpolation for edge in multilevel.transfers}
    assert prepared["transfer_map_bytes"] == sum(mapping.nbytes for mapping in unique_maps.values())


def test_multilevel_transfer_anterpolation_is_interpolation_transpose() -> None:
    matrix = directional_transfer(14, 14).to_dense()
    anterpolation = directional_transfer(14, 14).transpose()
    rng = np.random.default_rng(15)
    u = rng.standard_normal(matrix.shape[1]) + 1j * rng.standard_normal(matrix.shape[1])
    v = rng.standard_normal(matrix.shape[0]) + 1j * rng.standard_normal(matrix.shape[0])
    lhs = np.vdot(matrix @ u, v)
    rhs = np.vdot(u, anterpolation.to_dense() @ v)
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-12, atol=1.0e-12)


def test_directional_receive_adjoint_factors_match_canonical_basis() -> None:
    transforms = directional_transforms(8, grid_order=8)
    np.testing.assert_array_equal(transforms.Fth_adj, transforms.Fth.conj().T)
    np.testing.assert_array_equal(transforms.Fph_adj, transforms.Fph.conj().T)


def _relative_box_center(operators, level, idx):
    # Independent centre formula relative to the root's lower corner.
    side = operators.partition.root_side_length / (1 << level.level)
    return (level.coords[idx] + 0.5) * side


@pytest.mark.reference
def test_multilevel_upward_transfer_matches_exact_recenter_oracle(transfer_operators) -> None:
    operators, lmax, k = transfer_operators
    transfer = operators.transfers[0]
    shift = sorted(transfer.batches_by_shift)[0]
    child_idx_batch, parent_idx_batch = transfer.batches_by_shift[shift]
    child_idx = int(child_idx_batch[0])
    parent_idx = int(parent_idx_batch[0])
    child_level = operators.levels[transfer.child_level]
    parent_level = operators.levels[transfer.parent_level]
    child_basis = structured_directional_transforms(
        child_level.translator_order, grid_order=child_level.grid.order
    )
    parent_basis = structured_directional_transforms(
        parent_level.translator_order, grid_order=parent_level.grid.order
    )

    rng = np.random.default_rng(123)
    # Leave room for the angular content introduced by recentering the source.
    source_state = rng.standard_normal(n_modes(lmax)) + 1j * rng.standard_normal(n_modes(lmax))
    child_box_state = translate_coefficients(
        source_state,
        lmax_in=lmax,
        lmax_out=child_level.translator_order,
        k=k,
        displacement=np.zeros(3),
        family="interior",
    )
    child_channels = np.vstack(box_outgoing_to_directional(child_basis, child_box_state))
    parent_channels = apply_directional_transfer(child_channels[..., None], transfer.interpolation)[
        ..., 0
    ]
    sampled_parent_channels = parent_channels * transfer.phase_by_octant[shift][None, :]

    delta = np.asarray(
        _relative_box_center(operators, parent_level, parent_idx)
        - _relative_box_center(operators, child_level, child_idx),
        dtype=float,
    )
    exact_parent_state = translate_coefficients(
        source_state,
        lmax_in=lmax,
        lmax_out=parent_level.translator_order,
        k=k,
        displacement=delta,
        family="interior",
    )
    exact_parent_channels = np.vstack(box_outgoing_to_directional(parent_basis, exact_parent_state))
    rel = np.linalg.norm(sampled_parent_channels - exact_parent_channels) / np.linalg.norm(
        exact_parent_channels
    )
    assert rel < 2e-9


@pytest.mark.reference
def test_multilevel_downward_transfer_matches_exact_recenter_oracle(transfer_operators) -> None:
    operators, lmax, k = transfer_operators
    transfer = operators.transfers[0]
    shift = sorted(transfer.batches_by_shift)[0]
    child_idx_batch, parent_idx_batch = transfer.batches_by_shift[shift]
    child_idx = int(child_idx_batch[0])
    parent_idx = int(parent_idx_batch[0])
    child_level = operators.levels[transfer.child_level]
    parent_level = operators.levels[transfer.parent_level]
    child_basis = structured_directional_transforms(
        child_level.translator_order, grid_order=child_level.grid.order
    )
    parent_basis = structured_directional_transforms(
        parent_level.translator_order, grid_order=parent_level.grid.order
    )

    rng = np.random.default_rng(321)
    source_state = rng.standard_normal(n_modes(lmax)) + 1j * rng.standard_normal(n_modes(lmax))
    parent_state = translate_coefficients(
        source_state,
        lmax_in=lmax,
        lmax_out=parent_level.translator_order,
        k=k,
        displacement=np.zeros(3),
        family="interior",
    )
    # A bandlimited regular field has quadrature-weighted incoming channels.
    parent_channels = (
        np.vstack(box_outgoing_to_directional(parent_basis, parent_state))
        * parent_level.grid.weights
    )
    np.testing.assert_allclose(
        directional_to_box_regular(parent_basis, *parent_channels),
        parent_state,
        rtol=2e-12,
        atol=2e-14,
    )
    shifted = parent_channels * transfer.phase_by_octant[_opposite_octant(shift)][None, :]
    child_channels = apply_directional_transfer(shifted[..., None], transfer.anterpolation)[..., 0]
    sampled_child_state = directional_to_box_regular(
        child_basis,
        child_channels[0],
        child_channels[1],
    )

    delta = np.asarray(
        _relative_box_center(operators, child_level, child_idx)
        - _relative_box_center(operators, parent_level, parent_idx),
        dtype=float,
    )
    exact_child_state = translate_coefficients(
        source_state,
        lmax_in=lmax,
        lmax_out=child_level.translator_order,
        k=k,
        displacement=delta,
        family="interior",
    )
    rel = np.linalg.norm(sampled_child_state - exact_child_state) / np.linalg.norm(
        exact_child_state
    )
    assert rel < 1e-10


def test_transfer_phases_do_not_depend_on_absolute_root_position() -> None:
    # Integer positions remain exactly representable after translation. The
    # padded cube side is not representable at the translated origin, however.
    positions = np.array([[-32, -32, -32], [32, 32, 32], [9, -9, 25]], dtype=float)
    translated = positions + float(2**40)
    operators = []
    for points in (positions, translated):
        partition = build_uniform_mlfmm_partition(
            points, particle_circumscribing_radii=np.ones(len(points)), depth=3
        )
        operators.append(
            build_sampled_mlfmm_hierarchy(
                lmax=1, k=0.1 + 0.01j, positions=points, partition=partition, translator_order=4
            )
        )
    for a, b in zip(operators[0].transfers, operators[1].transfers, strict=True):
        assert a.batches_by_shift.keys() == b.batches_by_shift.keys()
        assert a.phase_by_octant.keys() == b.phase_by_octant.keys()
        for octant, phase in a.phase_by_octant.items():
            np.testing.assert_array_equal(phase, b.phase_by_octant[octant])


def test_exact_near_blocks_share_pair_ownership_and_cache(monkeypatch) -> None:
    from pyceles.core.operators import mlfmm

    positions = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    partition = build_uniform_mlfmm_partition(
        positions, particle_circumscribing_radii=np.zeros(len(positions)), depth=2
    )
    owner = np.empty(len(positions), dtype=int)
    for leaf in partition.leaves:
        owner[leaf.particle_indices] = leaf.id
    particle_coords = np.asarray([leaf.grid_index for leaf in partition.leaves])[owner]
    expected = {
        (i, j)
        for i in range(len(positions))
        for j in range(len(positions))
        if i != j and np.max(np.abs(particle_coords[i] - particle_coords[j])) <= 1
    }
    pairs = list(mlfmm._iter_exact_near_particle_pairs(partition))
    assert len(pairs) == len(expected)
    assert set(pairs) == expected

    # Non-Hermitian blocks distinguish direction reversal from conjugation.
    rng = np.random.default_rng(42)
    deltas = {
        tuple(positions[i] - positions[j]): rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
        for i, j in pairs
    }
    calls = []

    def translation_block(lmax, k, delta, **kwargs):
        calls.append(tuple(delta))
        return deltas[tuple(delta)]

    monkeypatch.setattr(mlfmm, "translation_block", translation_block)
    cache: dict[tuple[int, int], np.ndarray] = {}
    mlfmm._populate_exact_leaf_near_cache(
        lmax=1,
        k=1.0,
        positions=positions,
        partition=partition,
        radial_lut=None,
        block_cache=cache,
    )
    assert set(cache) == expected
    assert len(calls) == len(expected)
    x = rng.normal(size=(len(positions), 6, 2)) + 1j * rng.normal(size=(len(positions), 6, 2))
    dense = np.zeros((len(positions) * 6, len(positions) * 6), dtype=np.complex128)
    for i, j in expected:
        dense[6 * i : 6 * (i + 1), 6 * j : 6 * (j + 1)] = deltas[tuple(positions[i] - positions[j])]
    for adjoint in (False, True):
        actual = mlfmm._exact_leaf_near_apply(
            lmax=1,
            k=1.0,
            positions=positions,
            partition=partition,
            radial_lut=None,
            block_cache=cache,
            x=x,
            dtype=np.dtype(np.complex128),
            adjoint=adjoint,
        )
        reference = (dense.conj().T if adjoint else dense) @ x.reshape(-1, 2)
        np.testing.assert_allclose(actual, reference.reshape(x.shape), atol=1e-12)
    assert len(calls) == len(expected)


def test_far_schedule_preparation_preserves_canonical_pair_order() -> None:
    from pyceles.core.operators.mlfmm import _far_offset_batches

    rng = np.random.default_rng(42)
    coords = np.unique(rng.integers(0, 8, size=(100, 3)), axis=0)
    expected: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for dst, dst_coord in enumerate(coords):
        for src, src_coord in enumerate(coords):
            delta = dst_coord - src_coord
            if np.max(np.abs(delta)) <= 1:
                continue
            if np.max(np.abs(dst_coord // 2 - src_coord // 2)) <= 1:
                offset = (int(delta[0]), int(delta[1]), int(delta[2]))
                expected.setdefault(offset, []).append((src, dst))
    actual = _far_offset_batches(coords)
    assert list(actual) == list(expected)
    for offset, pairs in expected.items():
        np.testing.assert_array_equal(np.column_stack(actual[offset]), pairs)
        source_rows, target_rows = actual[offset]
        x, y, z = offset
        opposite = (-x, -y, -z)
        assert source_rows is actual[opposite][1] and target_rows is actual[opposite][0]
        assert source_rows.dtype == target_rows.dtype == np.dtype(np.int32)
        assert not source_rows.flags.writeable and not target_rows.flags.writeable
    from pyceles.core.operators.mlfmm import _far_offset_index_bytes

    assert _far_offset_index_bytes(actual) == 4 * sum(len(src) for src, _ in actual.values())


def test_sampled_stage_must_match_its_only_prepared_payload(monkeypatch) -> None:
    import pyceles.core.operators.mlfmm_cupy as runtime

    positions, radii, k = _adjoint_hierarchy_fixture()
    couplings = []
    for depth in (2, 3):
        coupling = prepare_mlfmm_coupling(
            lmax=1,
            k=k,
            positions=positions,
            particle_circumscribing_radii=radii,
            radial_lut_dr=1.0,
            options=MLFMMOptions(
                max_leaf_particles=1, max_depth=depth, accuracy_level=1, order_additive=0
            ),
        )
        assert isinstance(coupling, MLFMMCouplingOperator)
        assert coupling.resolved_plan.selected_depth == depth
        couplings.append(coupling)
    for coupling in couplings:
        other_partition = replace(coupling.resolved_plan.partition)
        with pytest.raises(ValueError, match="share the resolved leaf partition"):
            replace(
                coupling, resolved_plan=replace(coupling.resolved_plan, partition=other_partition)
            )
        with pytest.raises(ValueError, match="must cover the requested order"):
            replace(coupling, hierarchy=replace(coupling.hierarchy, source_order=coupling.lmax + 1))

    caches = [build_mlfmm_cupy_host_cache(coupling) for coupling in couplings]

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("Contradictory stage reached device preparation")

    monkeypatch.setattr(runtime, "_partition_from_host_cache", unexpected_upload)
    for cache in caches:
        with pytest.raises(ValueError, match="source order must match"):
            runtime.prepare_mlfmm_cupy_data(replace(cache, lmax=cache.lmax + 1))
    with pytest.raises(ValueError, match="stage must match the sampled leaf depth"):
        runtime.prepare_mlfmm_cupy_data(replace(caches[0], hierarchy=caches[1].hierarchy))


@pytest.mark.parametrize("depth", (2, 3))
def test_sampled_apply_requires_linear_system_shape(depth):
    positions, radii, k = _adjoint_hierarchy_fixture()
    coupling = prepare_mlfmm_coupling(
        lmax=1,
        k=k,
        positions=positions,
        particle_circumscribing_radii=radii,
        radial_lut_dr=1.0,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=depth, accuracy_level=1),
    )
    assert isinstance(coupling, MLFMMCouplingOperator)
    size = len(positions) * n_modes(1)
    rng = np.random.default_rng(42)
    values = rng.normal(size=(size, 2)) + 1j * rng.normal(size=(size, 2))
    for action in (coupling.apply, coupling.apply_adjoint):
        for invalid in (values.ravel(), values.T, values.reshape(len(positions), 6, 2)):
            with pytest.raises(ValueError, match="Coupling apply expects"):
                action(invalid)
        actual = action(values)
        assert actual.shape == values.shape
        np.testing.assert_allclose(
            actual,
            np.column_stack([action(values[:, i]) for i in range(2)]),
            rtol=2e-12,
            atol=2e-12,
        )
