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
def mode_pair_p_range_tables(lmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return compact translation-order ranges for every `(out_mode, in_mode)` pair.

    The arrays encode parity-admissible orders used by compact translation
    kernels. Every consumer must visit `p = pair_pmin + 2 * ip`:
    - `pair_offset[n1, n2]`: starting offset into flattened compact tables,
    - `pair_pmin[n1, n2]`: first admissible translation order,
    - `pair_pcount[n1, n2]`: number of stride-two orders (possibly zero).
    """
    order = int(lmax)
    nmodes_total = n_modes(order)
    mode_tau, mode_l, mode_m = mode_metadata_tables(order)
    pair_offset = np.zeros((nmodes_total, nmodes_total), dtype=np.int32)
    pair_pmin = np.zeros_like(pair_offset)
    pair_pcount = np.zeros_like(pair_offset)
    offset = 0
    for n1 in range(nmodes_total):
        for n2 in range(nmodes_total):
            orders = _translation_orders(
                int(mode_tau[n1]),
                int(mode_l[n1]),
                int(mode_m[n1]),
                int(mode_tau[n2]),
                int(mode_l[n2]),
                int(mode_m[n2]),
            )
            pair_offset[n1, n2] = offset
            pair_pmin[n1, n2] = orders.start
            pair_pcount[n1, n2] = len(orders)
            offset += len(orders)
    return (
        expose_read_only_view(pair_offset),
        expose_read_only_view(pair_pmin),
        expose_read_only_view(pair_pcount),
    )


@cache
def _rectangular_translation_data(
    full_order: int,
    out_indices: tuple[int, ...],
    in_indices: tuple[int, ...],
    dtype_str: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build only the admissible translation terms of a rectangular mode set."""
    out_idx = np.asarray(out_indices, dtype=np.int32)
    in_idx = np.asarray(in_indices, dtype=np.int32)
    n_out, n_in = len(out_idx), len(in_idx)
    if n_out == 0 or n_in == 0:
        raise ValueError("Rectangular translation tables require non-empty mode index sets")
    mode_tau, mode_l, mode_m = mode_metadata_tables(full_order)
    pair_offset = np.zeros(n_out * n_in, dtype=np.int32)
    pair_pmin = np.zeros_like(pair_offset)
    pair_pcount = np.zeros_like(pair_offset)
    re_entries: list[float] = []
    im_entries: list[float] = []
    offset = 0
    for out_local, out_mode in enumerate(out_idx):
        tau2, l2, m2 = int(mode_tau[out_mode]), int(mode_l[out_mode]), int(mode_m[out_mode])
        for in_local, in_mode in enumerate(in_idx):
            tau1, l1, m1 = int(mode_tau[in_mode]), int(mode_l[in_mode]), int(mode_m[in_mode])
            orders = _translation_orders(tau1, l1, m1, tau2, l2, m2)
            pair = out_local * n_in + in_local
            pair_offset[pair] = offset
            pair_pmin[pair] = orders.start
            pair_pcount[pair] = len(orders)
            for _, entry in _translation_pair_coefficients(tau1, l1, m1, tau2, l2, m2):
                re_entries.append(float(np.real(entry)))
                im_entries.append(float(np.imag(entry)))
                offset += 1
    real_dtype = np.float32 if np.dtype(dtype_str) == np.dtype(np.complex64) else np.float64
    return (
        expose_read_only_view(np.asarray(re_entries, dtype=real_dtype)),
        expose_read_only_view(np.asarray(im_entries, dtype=real_dtype)),
        expose_read_only_view(pair_offset),
        expose_read_only_view(pair_pmin),
        expose_read_only_view(pair_pcount),
        expose_read_only_view(mode_m[out_idx]),
        expose_read_only_view(mode_m[in_idx]),
    )


def rectangular_translation_data(
    *,
    full_order: int,
    out_mode_indices: np.ndarray,
    in_mode_indices: np.ndarray,
    out_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return read-only compact coefficients and ranges for selected mode pairs.

    Entries within a pair visit p=pair_pmin+2*ip, including empty ranges.
    Independent source/receiver mode sets avoid square high-order box tables.
    CPU sparse contractions and CUDA kernels consume this same preparation.
    """
    return _rectangular_translation_data(
        int(full_order),
        tuple(int(index) for index in np.asarray(out_mode_indices).reshape(-1)),
        tuple(int(index) for index in np.asarray(in_mode_indices).reshape(-1)),
        np.dtype(out_dtype).str,
    )


def clear_caches() -> None:
    """Release process-global mode and rectangular translation metadata."""
    _rectangular_translation_data.cache_clear()
    mode_pair_p_range_tables.cache_clear()
    mode_reverse_m_indices.cache_clear()
    mode_metadata_tables.cache_clear()


__all__ = [
    "clear_caches",
    "mode_m_table",
    "mode_metadata_tables",
    "mode_pair_p_range_tables",
    "mode_reverse_m_indices",
    "mode_tau_l_tables",
    "rectangular_translation_data",
]
