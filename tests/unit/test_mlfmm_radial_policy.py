"""Physical near-query validation and guarded MLFMM storage."""

import numpy as np
import pytest

from pyceles.core.indexing import n_modes
from pyceles.core.operators.mlfmm import (
    MLFMMCouplingOperator,
    MLFMMOptions,
    _exact_leaf_near_apply,
    prepare_mlfmm_coupling,
)
from pyceles.core.operators.mlfmm_cupy import (
    _apply_exact_near_pairs,
    build_mlfmm_cupy_host_cache,
    prepare_mlfmm_cupy_coupling,
)
from pyceles.core.operators.mlfmm_partition import MLFMMBox, MLFMMPartition
from pyceles.core.operators.mlfmm_radial import (
    _near_distance_batches,
    validate_near_radial_queries,
)
from pyceles.core.operators.radial_policy import NativeRadialInterval
from pyceles.core.translation import RadialLUT


def _partition(coords, particle_rows):
    leaves = tuple(
        MLFMMBox(
            id=i,
            level=2,
            grid_index=coord,
            center=np.asarray(coord, dtype=float) + 0.5,
            half_size=0.5,
            particle_indices=np.asarray(particle_rows[i], dtype=np.int64),
            max_radius=0.0,
        )
        for i, coord in enumerate(coords)
    )
    pairs = tuple(
        (i, j)
        for i, a in enumerate(coords)
        for j, b in enumerate(coords)
        if i <= j and np.max(np.abs(np.asarray(a) - b)) <= 1
    )
    return MLFMMPartition(np.full(3, 2.0), 2.0, 2, leaves, pairs)


def test_near_query_certificate_falls_back_to_actual_near_schedule():
    # The shortest global separation crosses two cells along x. It belongs
    # to the far field, not to the exact-near radial table.
    positions = np.array([[0.99, 0, 0], [1.01, 1.99, 1.99], [2.01, 0, 0]])
    partition = _partition([(0, 0, 0), (1, 1, 1), (2, 0, 0)], [[0], [1], [2]])
    lut = RadialLUT(2, 1.3, 3.0, 1.5, dtype=np.complex64)
    assert np.linalg.norm(positions[0] - positions[2]) < lut.minimum_hankel_radius
    radii = np.concatenate(list(_near_distance_batches(positions, partition)))
    np.testing.assert_allclose(
        radii,
        [np.linalg.norm(positions[0] - positions[1]), np.linalg.norm(positions[1] - positions[2])],
    )
    validate_near_radial_queries(lut, positions, partition)


def test_near_query_certificate_does_not_require_unqueried_table_extent():
    # Two occupied singleton leaves with a far-only interaction need no
    # outgoing near queries, even though their geometric bounds are nonzero.
    positions = np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]])
    partition = _partition([(0, 0, 0), (3, 3, 3)], [[0], [1]])
    lut = RadialLUT(2, 1.3, 0.2, 0.1, dtype=np.complex64)
    assert not list(_near_distance_batches(positions, partition))
    validate_near_radial_queries(lut, positions, partition)


def test_near_query_scan_handles_large_leaf_products_and_excludes_only_identity():
    # 300*300 crosses the tile boundary; keep bounded pair expansion.
    positions = np.column_stack((np.linspace(0.0, 0.9, 300), np.zeros((300, 2))))
    partition = _partition([(0, 0, 0)], [np.arange(300)])
    batches = list(_near_distance_batches(positions, partition))
    assert sum(len(batch) for batch in batches) == 300 * 299
    assert max(map(len, batches)) <= 65536
    assert min(float(batch.min()) for batch in batches) > 0
    positions[1] = positions[0]
    with pytest.raises(ValueError, match="exact-near radial query interval"):
        validate_near_radial_queries(RadialLUT(2, 1.3, 1.0, 0.001), positions, partition)


def test_native_lookup_domain_respects_physical_endpoints_and_squared_norm_range():
    lut = RadialLUT(2, 1.3, 1.0, 0.125, dtype=np.complex64)
    domain = NativeRadialInterval.from_lut(lut)
    domain.validate(lut.minimum_hankel_radius, float(lut.r_grid[-1]))
    with pytest.raises(ValueError, match="Native radial query interval"):
        domain.validate(lut.minimum_hankel_radius / 2, 1.0)
    with pytest.raises(ValueError, match="Native radial query interval"):
        domain.validate(0.5, float(lut.r_grid[-1]) + 0.01)
    # The LUT can represent k*r while the native float32 Cartesian squared
    # norm cannot represent this dimensional radius.
    tiny = RadialLUT(2, 1e22, 1e-20, 1e-22, dtype=np.complex64)
    with pytest.raises(ValueError, match="native index rounding"):
        NativeRadialInterval.from_lut(tiny).validate(1e-21, 1e-20)


def _coupling(separation, dtype, *, direct=False, dr=0.001):
    corners = np.array([[x, y, z] for x in (-4.0, 4.0) for y in (-4.0, 4.0) for z in (-4.0, 4.0)])
    if direct:
        corners = corners[:1]
    positions = np.vstack((corners, corners + np.array([separation, 0.0, 0.0])))
    lut = RadialLUT(12, 1.3, 1.0, dr)
    return prepare_mlfmm_coupling(
        lmax=6,
        k=1.3,
        positions=positions,
        particle_circumscribing_radii=np.full(len(positions), 0.0001),
        radial_lut=lut,
        dtype=dtype,
        options=MLFMMOptions(max_leaf_particles=1, max_depth=0 if direct else 2, accuracy_level=1),
    )


@pytest.mark.parametrize("direct", [False, True])
def test_underresolved_or_unrepresentable_near_queries_fail_at_setup(direct):
    # The tiny separation is a physical near query. A wide LUT can represent
    # it, while the float32 native radial table cannot.
    with pytest.raises(ValueError, match=r"exact-near radial query interval.*complex64"):
        _coupling(0.003, np.complex64, direct=direct)
    wide = _coupling(0.003, np.complex128, direct=direct)
    assert np.all(np.isfinite(wide.radial_lut.h))
    # An explicitly coarse step is not permission to query singular padding.
    with pytest.raises(ValueError, match="exact-near radial query interval"):
        _coupling(0.003, np.complex128, direct=direct, dr=0.01)


def test_sampled_host_cache_contains_only_finite_native_radial_components():
    coupling = _coupling(0.3, np.complex64)
    assert isinstance(coupling, MLFMMCouplingOperator)
    assert coupling.radial_lut.dtype == np.dtype(np.complex128)
    cache = build_mlfmm_cupy_host_cache(coupling)
    reference = RadialLUT(12, 1.3, 1.0, 0.001, dtype=np.complex64)
    assert reference.minimum_hankel_radius > 0.003
    for actual, expected in (
        (cache.near_lut_re, reference.h.real.T),
        (cache.near_lut_im, reference.h.imag.T),
    ):
        assert actual.dtype == np.dtype(np.float32)
        assert np.all(np.isfinite(actual))
        np.testing.assert_array_equal(actual.reshape(expected.shape), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("adjoint", [False, True])
def test_guarded_near_storage_preserves_single_precision_gpu_actions(cupy_runtime, adjoint):
    cupy, _ = cupy_runtime
    host = _coupling(0.3, np.complex64)
    assert isinstance(host, MLFMMCouplingOperator)
    device = prepare_mlfmm_cupy_coupling(host)
    rng = np.random.default_rng(42)
    size = len(host.positions) * n_modes(host.lmax)
    x = (rng.normal(size=(size, 2)) + 1j * rng.normal(size=(size, 2))).astype(np.complex64)
    action = "apply_adjoint" if adjoint else "apply"
    expected = getattr(host, action)(x).astype(np.complex128)
    actual = cupy.asnumpy(getattr(device, action)(cupy.asarray(x))).astype(np.complex128)
    assert np.all(np.isfinite(actual))
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("lmax", [1, 8])
def test_native_near_contraction_against_reference(cupy_runtime, dtype, lmax):
    cupy, _ = cupy_runtime
    # Separate compact near clusters by a large extent, forcing sampled depth
    # two while retaining near pairs at nontrivial angular directions.
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 14.0],
            [0.0, 0.0, 30.0],
            [120.0, 120.0, 120.0],
            [124.0, 123.0, 134.0],
        ]
    )
    host = prepare_mlfmm_coupling(
        lmax=lmax,
        k=1.1 + 0.01j,
        positions=positions,
        particle_circumscribing_radii=np.full(len(positions), 0.1),
        radial_lut_dr=0.01,
        dtype=np.dtype(dtype),
        options=MLFMMOptions(max_leaf_particles=1, max_depth=2),
    )
    assert isinstance(host, MLFMMCouplingOperator)
    device = prepare_mlfmm_cupy_coupling(host)
    rng = np.random.default_rng(92)
    shape = (len(positions), n_modes(lmax), 3)
    x = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    # Isolate each polarization and keep the weak RHS independently observable.
    half = n_modes(lmax) // 2
    x[:, half:, 1] = 0
    x[:, :half, 2] = 0
    x[:, :, 2] *= 1e-8
    for adjoint in (False, True):
        expected = _exact_leaf_near_apply(
            lmax=lmax,
            k=host.k,
            positions=host.positions,
            x=x,
            partition=host.hierarchy.partition,
            radial_lut=host.radial_lut,
            dtype=np.dtype(dtype),
            adjoint=adjoint,
        ).astype(np.complex128)
        actual = cupy.asnumpy(
            _apply_exact_near_pairs(
                device.prepared_data,
                cupy.asarray(x),
                workspace=None,
                cupy=cupy,
                adjoint=adjoint,
            )
        ).astype(np.complex128)
        assert np.isfinite(actual).all()
        tolerance = 5e-5 if dtype == np.complex64 else 2e-12
        norms = np.linalg.norm(expected, axis=(0, 1))
        assert np.all(norms > 0)
        assert np.all(np.linalg.norm(actual - expected, axis=(0, 1)) <= tolerance * norms)
