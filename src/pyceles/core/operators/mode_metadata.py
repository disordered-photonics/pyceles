"""Shared SVWF flattened-mode metadata for operator kernels."""

from __future__ import annotations

from functools import cache

import numpy as np

from pyceles._arrays import expose_read_only_view
from pyceles.core.indexing import _translation_orders, iter_modes, n_modes
from pyceles.core.translation import _translation_pair_coefficients


@cache
def mode_metadata_tables(lmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return read-only `(tau, l, m)` arrays indexed by flattened SVWF mode id."""
    order = int(lmax)
    tau = np.zeros((n_modes(order),), dtype=np.int32)
    ell = np.zeros_like(tau)
    m = np.zeros_like(tau)
    for tau_i, l_i, m_i, idx in iter_modes(order):
        tau[idx] = tau_i
        ell[idx] = l_i
        m[idx] = m_i
    return (
        expose_read_only_view(tau),
        expose_read_only_view(ell),
        expose_read_only_view(m),
    )


def mode_m_table(lmax: int) -> np.ndarray:
    """Return read-only azimuthal order `m` indexed by flattened SVWF mode id."""
    return mode_metadata_tables(int(lmax))[2]


@cache
def mode_reverse_m_indices(lmax: int) -> np.ndarray:
    """Return the involution m -> -m within each complete SVWF (tau, l) block."""
    indices = np.arange(n_modes(int(lmax)), dtype=np.int64)
    return expose_read_only_view(indices - 2 * mode_m_table(int(lmax)))


def mode_tau_l_tables(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Return read-only `(tau, l)` arrays indexed by flattened SVWF mode id."""
    tau, ell, _m = mode_metadata_tables(int(lmax))
    return tau, ell


@cache
def compact_translation_data(
    lmax_out: int, lmax_in: int, out_dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare native translation terms in destination-major CELES mode order.

    Square coupling and rectangular reception use the same compact layout.
    No enclosing dense angular table is needed. Each pair visits its
    parity-admissible orders p = pmin + 2 * ip, including empty ranges.
    The polarization blocks are [[A, B], [B, A]] with real A and imaginary
    B before multiplication by the complex radial and azimuthal factors.
    Native pairwise and exact-near kernels rely on this symmetry.
    """
    n_out, n_in = n_modes(lmax_out), n_modes(lmax_in)
    if out_dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError("Compact translation tables require complex64 or complex128.")
    real_dtype = np.empty((), dtype=out_dtype).real.dtype
    int32_max = int(np.iinfo(np.int32).max)
    if n_out * n_in > int32_max:
        raise ValueError("Compact translation mode pairs exceed native int32 indexing.")
    pair_offset = np.empty(n_out * n_in, dtype=np.int32)
    pair_pmin = np.empty_like(pair_offset)
    pair_pcount = np.empty_like(pair_offset)
    re_entries: list[float] = []
    im_entries: list[float] = []
    in_modes = tuple(iter_modes(lmax_in))
    for tau2, l2, m2, out_mode in iter_modes(lmax_out):
        for tau1, l1, m1, in_mode in in_modes:
            orders = _translation_orders(tau1, l1, m1, tau2, l2, m2)
            pair = out_mode * n_in + in_mode
            offset = len(re_entries)
            if offset + len(orders) > int32_max:
                raise ValueError("Compact translation terms exceed native int32 indexing.")
            pair_offset[pair] = offset
            pair_pmin[pair] = orders.start
            pair_pcount[pair] = len(orders)
            for _, entry in _translation_pair_coefficients(tau1, l1, m1, tau2, l2, m2):
                re_entries.append(entry.real)
                im_entries.append(entry.imag)
    return (
        expose_read_only_view(np.asarray(re_entries, dtype=real_dtype)),
        expose_read_only_view(np.asarray(im_entries, dtype=real_dtype)),
        expose_read_only_view(pair_offset),
        expose_read_only_view(pair_pmin),
        expose_read_only_view(pair_pcount),
        mode_m_table(lmax_out),
        mode_m_table(lmax_in),
    )


def clear_caches() -> None:
    """Release process-global mode and compact translation metadata."""
    compact_translation_data.cache_clear()
    mode_reverse_m_indices.cache_clear()
    mode_metadata_tables.cache_clear()


__all__ = [
    "clear_caches",
    "compact_translation_data",
    "mode_m_table",
    "mode_metadata_tables",
    "mode_reverse_m_indices",
    "mode_tau_l_tables",
]
