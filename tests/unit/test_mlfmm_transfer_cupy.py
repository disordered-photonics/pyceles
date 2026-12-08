"""Device spectral transfer, transpose storage and strided RHS ownership."""

import numpy as np
import pytest

from pyceles.core.operators.mlfmm_directional import (
    directional_transfer,
)
from pyceles.core.operators.mlfmm_transfer import apply_directional_transfer
from pyceles.core.operators.mlfmm_transfer_cupy import (
    apply_directional_transfer as apply_device_transfer,
)
from pyceles.core.operators.mlfmm_transfer_cupy import upload_directional_transfer

pytestmark = [pytest.mark.unit, pytest.mark.gpu]


@pytest.mark.parametrize("orders", [(3, 7), (7, 3), (5, 5), (9, 17)])
@pytest.mark.parametrize("nrhs", [1, 3])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_spectral_device_pair_matches_cpu_and_preserves_strided_inputs(
    cupy_runtime, orders, nrhs, dtype
):
    cp, _ = cupy_runtime
    host = directional_transfer(*orders)
    up = upload_directional_transfer(host, cupy=cp)
    down = up.transpose()
    rng = np.random.default_rng(101)
    shape_in = (2, 2, up.source_size, 2 * nrhs)
    shape_out = (2, 2, up.target_size, 2 * nrhs)
    source_host = (rng.normal(size=shape_in) + 1j * rng.normal(size=shape_in)).astype(dtype)
    target_host = rng.normal(size=shape_out) + 1j * rng.normal(size=shape_out)
    source_storage, target_storage = cp.asarray(source_host), cp.asarray(target_host)
    source, target = source_storage[..., ::2], target_storage[..., ::2]
    forward = apply_device_transfer(source, up, cupy=cp)
    retained = forward.copy()
    reverse = apply_device_transfer(target, down, cupy=cp)
    # Device transfer widens input before the parity sums and contractions.
    expected = apply_directional_transfer(
        np.asarray(source_host[..., ::2], dtype=np.complex128), host
    )
    expected_reverse = apply_directional_transfer(target_host[..., ::2], host.transpose())
    cp.testing.assert_allclose(forward, cp.asarray(expected), rtol=2e-12, atol=2e-12)
    cp.testing.assert_allclose(reverse, cp.asarray(expected_reverse), rtol=2e-12, atol=2e-12)
    defect = cp.abs(cp.vdot(forward, target) - cp.vdot(source, reverse))
    scale = cp.linalg.norm(forward) * cp.linalg.norm(target)
    assert float(defect / scale) < 2e-12
    cp.testing.assert_array_equal(forward, retained)
    cp.testing.assert_array_equal(source_storage, cp.asarray(source_host))
    cp.testing.assert_array_equal(target_storage, cp.asarray(target_host))
    assert forward.dtype == reverse.dtype == cp.dtype(cp.complex128)
    for name in ("azimuth_symmetric", "azimuth_antisymmetric", "polar_cosine", "polar_sine"):
        left, right = getattr(up, name), getattr(down, name)
        assert left.dtype == cp.dtype(cp.float64)
        assert cp.shares_memory(left, right)
        cp.testing.assert_array_equal(right, left.T)
