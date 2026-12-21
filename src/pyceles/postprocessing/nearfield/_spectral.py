"""Bounded Cartesian E/H synthesis for angular spectra and periodic orders."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from typing import Any

import numpy as np

from pyceles._optional import asnumpy, import_cupy

_SPECTRAL_PHASE_WORKSPACE_BYTES = 128 * 1024**2
SPECTRAL_BATCH_RAYS = 4096


@cache
def _spectral_phase_kernel(dtype: str) -> Any:
    """Generate complex phases in double precision directly into the contraction tile."""
    cp, _ = import_cupy()
    return cp.ElementwiseKernel(
        "float64 x, float64 y, float64 z, complex128 kx, complex128 ky, complex128 kz",
        f"{dtype} phase",
        """
        const complex<double> arg = x * kx + y * ky + z * kz;
        double sn, cs;
        sincos(arg.real(), &sn, &cs);
        const double magnitude = exp(-arg.imag());
        phase = complex<double>(magnitude * cs, magnitude * sn);
        """,
        "pyceles_spectral_phase",
    )


def synthesize_plane_waves(
    points: np.ndarray,
    batches: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    batch_size: int,
    backend: str,
    compute_dtype: np.dtype,
    accum_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum Cartesian E/H densities at points relative to their phase origin.

    Each batch supplies flat wavevectors and (groups, rays, 6) densities.
    The caller owns the spectral measure and removes inactive rays before
    phase generation, including evanescent waves that could overflow.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    gpu = str(backend).lower() == "cupy"
    xp: Any = import_cupy()[0] if gpu else np
    pts = xp.asarray(points, dtype=np.float64)
    fields = xp.zeros((len(pts), 6), dtype=accum_dtype)
    for vectors, densities in batches:
        groups, rays, _ = densities.shape
        # Budget phase work and, for mixed precision, the per-group sums.
        row_bytes = len(vectors) * (48 + compute_dtype.itemsize)
        if groups > 1:
            row_bytes += groups * 6 * compute_dtype.itemsize
        step = min(batch_size, max(1, _SPECTRAL_PHASE_WORKSPACE_BYTES // row_bytes))
        k = xp.asarray(vectors, dtype=np.complex128 if gpu else None)
        v = xp.asarray(densities, dtype=compute_dtype)
        for start in range(0, len(pts), step):
            rows = slice(start, start + step)
            p = pts[rows]
            if gpu:
                phase = _spectral_phase_kernel(compute_dtype.name)(
                    p[:, 0, None], p[:, 1, None], p[:, 2, None], k[:, 0], k[:, 1], k[:, 2]
                )
            else:
                phase = np.exp(1j * (p @ k.T)).astype(compute_dtype, copy=False)
            if groups == 1:
                contribution = phase @ v[0]
            else:
                per_group = phase.reshape(len(p), groups, rays).transpose(1, 0, 2) @ v
                contribution = per_group.sum(axis=0, dtype=accum_dtype)
                del per_group
            fields[rows] += contribution.astype(accum_dtype, copy=False)
            del phase, contribution
    result = asnumpy(fields)
    return result[:, :3], result[:, 3:]
