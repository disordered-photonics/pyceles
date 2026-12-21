from __future__ import annotations

import numpy as np
import pytest

from pyceles.core.indexing import index_vswf, iter_modes, n_modes
from pyceles.core.operators.mode_metadata import compact_translation_data
from pyceles.core.translation import _translation_ab5_table_cached, translation_ab5_table


@pytest.mark.parametrize("orders", ((1, 1), (2, 2), (3, 3), (4, 4), (1, 4), (4, 1)))
@pytest.mark.parametrize("dtype", (np.complex64, np.complex128))
def test_compact_tables_reconstruct_dense_reference(orders, dtype) -> None:
    out, inc = orders
    full = max(orders)
    # Compact preparation must not construct or cache an enclosing dense table.
    _translation_ab5_table_cached.cache_clear()
    compact_translation_data.cache_clear()
    real, imag, offsets, starts, counts, mout, min_ = compact_translation_data(
        out, inc, np.dtype(dtype)
    )
    assert _translation_ab5_table_cached.cache_info().currsize == 0
    rows = [index_vswf(l, m, tau, full) for tau, l, m, _ in iter_modes(out)]
    cols = [index_vswf(l, m, tau, full) for tau, l, m, _ in iter_modes(inc)]
    reference = translation_ab5_table(full, dtype=dtype)[np.ix_(rows, cols, range(out + inc + 1))]
    actual = np.zeros_like(reference)
    packed = real + 1j * imag
    cursor = 0
    for i in range(n_modes(out)):
        for j in range(n_modes(inc)):
            pair = i * n_modes(inc) + j
            count = int(counts[pair])
            assert int(offsets[pair]) == cursor
            degrees = int(starts[pair]) + 2 * np.arange(count)
            actual[i, j, degrees] = packed[cursor : cursor + count]
            cursor += count
    assert cursor == packed.size
    np.testing.assert_array_equal(actual, reference)
    # The native square and rectangular pairwise kernels share A and B
    # across the two polarizations; the cooperative exact-near kernel now
    # depends on the same identity. Check the packed payload, including
    # empty radial ranges, independently of any CUDA contraction.
    half_out, half_in = n_modes(out) // 2, n_modes(inc) // 2
    a = actual[:half_out, :half_in]
    b = actual[:half_out, half_in:]
    np.testing.assert_array_equal(actual[half_out:, half_in:], a)
    np.testing.assert_array_equal(actual[half_out:, :half_in], b)
    np.testing.assert_array_equal(a.imag, 0)
    np.testing.assert_array_equal(b.real, 0)
    np.testing.assert_array_equal(mout, [m for _, _, m, _ in iter_modes(out)])
    np.testing.assert_array_equal(min_, [m for _, _, m, _ in iter_modes(inc)])
    left = index_vswf(out, -out, 1, out)
    right = index_vswf(inc, inc, 2, inc)
    assert counts[left * n_modes(inc) + right] == 0
