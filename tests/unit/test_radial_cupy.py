"""CPU-side policy and packing contracts for device radial lookup tables."""

import numpy as np
import pytest

from pyceles.core.operators.coupling_pairwise import PairwiseCouplingOperator
from pyceles.core.operators.coupling_pairwise_cupy import CuPyPairwiseCouplingOperator
from pyceles.core.operators.mlfmm import MLFMMOptions, prepare_mlfmm_coupling
from pyceles.core.operators.radial_cupy import pack_linear_radial_lut, validate_packed_radial_layout
from pyceles.core.translation import RadialLUT


@pytest.mark.parametrize("real_dtype", (np.float32, np.float64))
@pytest.mark.parametrize("lmax", (1, 3))
def test_radial_packing_preserves_required_degree_stride_and_input(real_dtype, lmax):
    table = RadialLUT(
        6, 1.3 + 0.02j, 4.0, 0.25, dtype=np.complex64 if real_dtype == np.float32 else np.complex128
    )
    before = table.h.copy()
    table.h.setflags(write=False)
    re_h, im_h = pack_linear_radial_lut(table, max_degree=2 * lmax, real_dtype=real_dtype)
    expected = table.h[: 2 * lmax + 1].T
    assert re_h.dtype == im_h.dtype == np.dtype(real_dtype)
    assert re_h.ndim == im_h.ndim == 1
    assert re_h.flags.c_contiguous and im_h.flags.c_contiguous
    np.testing.assert_array_equal(re_h.reshape(expected.shape), expected.real.astype(real_dtype))
    np.testing.assert_array_equal(im_h.reshape(expected.shape), expected.imag.astype(real_dtype))
    np.testing.assert_array_equal(table.h, before)
    assert not np.shares_memory(re_h, table.h)
    assert not np.shares_memory(im_h, table.h)


def test_radial_packing_rejects_missing_degree_and_non_linear_policy():
    table = RadialLUT(2, 1.3, 3.0, 0.25)
    with pytest.raises(ValueError, match="must cover the requested degree"):
        pack_linear_radial_lut(table, max_degree=4, real_dtype=np.float64)
    nearest = RadialLUT(2, 1.3, 3.0, 0.25, interpolation="nearest")
    with pytest.raises(ValueError, match="requires linear radial-table interpolation"):
        pack_linear_radial_lut(nearest, max_degree=2, real_dtype=np.float64)


@pytest.mark.parametrize("direct_fallback", (False, True))
def test_pairwise_device_boundary_rejects_nearest_before_importing_cupy(
    monkeypatch, direct_fallback
):
    import pyceles.core.operators.coupling_pairwise_cupy as pairwise_cupy

    def unexpected_device_import():
        raise AssertionError("Radial policy must be checked before accessing the device.")

    monkeypatch.setattr(pairwise_cupy, "import_cupy", unexpected_device_import)
    positions = np.array([[0.0, 0.0, 0.0], [1.37, 0.0, 0.0]])
    table = RadialLUT(2, 1.3, 3.0, 0.25, interpolation="nearest")
    if direct_fallback:
        host = prepare_mlfmm_coupling(
            lmax=1,
            k=1.3,
            positions=positions,
            particle_circumscribing_radii=np.full(2, 0.1),
            radial_lut=table,
            options=MLFMMOptions(max_leaf_particles=8),
        )
        assert isinstance(host, PairwiseCouplingOperator)
    else:
        host = PairwiseCouplingOperator(1, 1.3, positions, None, table)
    with pytest.raises(ValueError, match="requires linear radial-table interpolation"):
        CuPyPairwiseCouplingOperator(host.lmax, host.k, host.positions, host.radial_lut, host.dtype)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"last_index": 0}, "positive integer"),
        ({"last_index": 2.5}, "positive integer"),
        ({"last_index": 2**31}, "int32 indexing"),
        ({"re": np.zeros(8)}, "packed radial stride"),
        ({"im": np.zeros((3, 3))}, "packed radial stride"),
        ({"re": np.full(9, np.inf, dtype=np.float32)}, "finite in the native"),
        ({"re": np.zeros(9, dtype=np.float64)}, "finite in the native"),
        ({"inv_dr": float("inf")}, "representable"),
        ({"inv_dr": 0.0}, "representable"),
        ({"inv_dr": 1e40}, "representable"),
        ({"inv_dr": 1e-100}, "underflows"),
    ],
)
def test_native_radial_layout_rejects_malformed_storage(changes, message):
    fields = dict(
        max_degree=2,
        real_dtype=np.dtype(np.float32),
        last_index=2,
        re=np.zeros(9, dtype=np.float32),
        im=np.zeros(9, dtype=np.float32),
        inv_dr=1.0,
    )
    with pytest.raises(ValueError, match=message):
        validate_packed_radial_layout(**(fields | changes))


def test_native_near_radial_layout_accepts_radius_major_vectors():
    validate_packed_radial_layout(
        max_degree=4,
        real_dtype=np.dtype(np.float64),
        last_index=2,
        re=np.zeros(15),
        im=np.ones(15),
        inv_dr=0.25,
    )


def test_pairwise_device_requires_guarded_native_storage_before_packing():
    table = RadialLUT(12, 1.3, 1.0, 0.001)
    with pytest.raises(ValueError, match="guarded radial storage"):
        pack_linear_radial_lut(table, max_degree=12, real_dtype=np.float32)
    positions = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
    with pytest.raises(ValueError, match="guarded radial storage"):
        CuPyPairwiseCouplingOperator(6, 1.3, positions, table, np.dtype(np.complex64))
    native = table.with_storage(max_degree=12, dtype=np.complex64)
    native.validate_interval(0.3, 0.3)
    operator = CuPyPairwiseCouplingOperator(6, 1.3, positions, native, np.dtype(np.complex64))
    assert operator.radial_lut is native
    assert native.minimum_hankel_radius > table.minimum_hankel_radius
    assert native.dtype == np.dtype(np.complex64)
    assert np.isfinite(native.h).all()
    assert native.r_grid is table.r_grid
