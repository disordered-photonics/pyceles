"""Independent dense contraction oracle for small regression fixtures only."""

import numpy as np
import numpy.typing as npt

from pyceles.core.indexing import iter_modes, n_modes

Array = np.ndarray


def translation_contraction_tensor(
    *,
    lmax: int,
    ab5: Array,
    dtype: npt.DTypeLike | None = None,
) -> Array:
    """Return the dense tensor that contracts scalar structural sums into W blocks.

    For a fixed ``lmax`` and translation ``ab5`` table, periodic Ewald block
    assembly repeatedly performs the same sparse selection/contraction:

    ``block[dst, src] = sum_p ab5[dst, src, p] * S[p, m_src - m_dst]``.

    Building this tensor once removes Python-level mode-pair loops from dense
    block-cache population and from the matrix-free batched ``W @ x`` path.
    The tensor is small for the low orders used by typical pyceles examples.
    """
    lmax_i = int(lmax)
    nm = n_modes(lmax_i)
    order = 2 * lmax_i
    ab5_arr = np.asarray(ab5)
    expected_ab5_shape = (nm, nm, order + 1)
    if ab5_arr.shape != expected_ab5_shape:
        raise ValueError(f"`ab5` must have shape {expected_ab5_shape}. Got {ab5_arr.shape}.")
    out_dtype = (
        np.dtype(dtype) if dtype is not None else np.result_type(ab5_arr.dtype, np.complex64)
    )
    tensor = np.zeros((nm, nm, order + 1, 2 * order + 1), dtype=out_dtype)
    m_offset = order
    modes = tuple(iter_modes(lmax_i))
    for _tau_dst, _l_dst, m_dst, dst_idx in modes:
        for _tau_src, _l_src, m_src, src_idx in modes:
            tensor[dst_idx, src_idx, :, m_src - m_dst + m_offset] = ab5_arr[dst_idx, src_idx, :]
    return tensor
