"""Elementary electric-dipole Green tensor and curl, without radial interpolation."""

from __future__ import annotations

from functools import cache

import numpy as np

from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles._optional import asnumpy, import_cupy
from pyceles.core.geometry_bounds import coincident_point_mask
from pyceles.core.svwf import _cupy_svwf_pair_batch_size


@cache
def _green_pairs(backend, dtype_str):
    xp = np if backend == "numpy" else import_cupy()[0]
    real = np.empty((), dtype=np.dtype(dtype_str)).real.dtype

    def evaluate(dx, dy, dz, px, py, pz, k, k0):
        # Preserve geometry precision through differences and the norm. A
        # coincident pair contributes zero here; the caller chooses whether its
        # singular bulk field is excluded or marks the complete target NaN.
        distance = xp.sqrt(dx * dx + dy * dy + dz * dz)
        safe = xp.where(distance == 0, 1, distance)
        r = safe.astype(real)
        x, y, z = (dx / safe).astype(real), (dy / safe).astype(real), (dz / safe).astype(real)
        dot = x * px + y * py + z * pz
        phase = xp.exp(1j * k * r) / (4 * np.pi * r)
        phase = xp.where(distance == 0, 0, phase)
        near = 1 / (k * r) ** 2 - 1j / (k * r)
        scale = k0**2 * phase
        ex = scale * (px - x * dot + near * (3 * x * dot - px))
        ey = scale * (py - y * dot + near * (3 * y * dot - py))
        ez = scale * (pz - z * dot + near * (3 * z * dot - pz))
        curl = k0 * k * phase * (1 + 1j / (k * r))
        return (
            ex,
            ey,
            ez,
            curl * (y * pz - z * py),
            curl * (z * px - x * pz),
            curl * (x * py - y * px),
        )

    return evaluate if backend == "numpy" else xp.fuse()(evaluate)


def dipole_fields(
    points,
    positions,
    moments,
    *,
    k,
    k0,
    backend="numpy",
    compute_dtype=np.complex128,
    accum_dtype=np.complex128,
    batch_size=2048,
    exclude_self=False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return owned E and Z0*H arrays from coherent electric point dipoles.

    Differences and norms use double precision before compute arithmetic;
    pair reductions use accum_dtype. Zero emitters have no singularity. For
    reaction fields, exclude_self omits only coincident bulk fields, retaining
    mutual fields. Otherwise active source positions give NaN, with no radius
    floor. The same formula is fused for CuPy and bounded by shared field-work
    headroom policy; it does not change allocator limits.
    """
    compute, accum = resolve_compute_accum_dtypes(
        compute_dtype=compute_dtype, accum_dtype=accum_dtype
    )
    if backend not in {"numpy", "cupy"}:
        raise ValueError("backend must be 'numpy' or 'cupy'")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    xp = np if backend == "numpy" else import_cupy()[0]
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    moments = np.asarray(moments, dtype=np.complex128).reshape(-1, 3)
    active = np.any(moments != 0, axis=1)
    positions, moments = positions[active], moments[active]
    singular = coincident_point_mask(points, positions) if not exclude_self else None
    e = xp.zeros((len(points), 3), dtype=accum)
    h = xp.zeros_like(e)
    pair_cap = (
        65536
        if backend == "numpy"
        else _cupy_svwf_pair_batch_size(
            cupy=xp,
            total_pairs=len(points) * len(positions),
            lmax=1,
            compute_dtype=np.dtype(np.result_type(compute, accum)),
        )
    )
    device_points, device_positions = xp.asarray(points), xp.asarray(positions)
    device_moments = xp.asarray(moments, dtype=compute)
    pairs = _green_pairs(backend, compute.str)
    real = np.empty((), dtype=compute).real.dtype
    for start in range(0, len(points), min(batch_size, pair_cap)):
        stop = min(start + batch_size, start + pair_cap, len(points))
        source_batch = max(1, pair_cap // (stop - start))
        for first in range(0, len(positions), source_batch):
            delta = (
                device_points[None, start:stop]
                - device_positions[first : first + source_batch, None]
            )
            moment = device_moments[first : first + source_batch, None]
            fields = pairs(
                delta[..., 0],
                delta[..., 1],
                delta[..., 2],
                moment[..., 0],
                moment[..., 1],
                moment[..., 2],
                compute.type(k),
                real.type(k0),
            )
            e[start:stop] += xp.stack(fields[:3], axis=-1).sum(axis=0, dtype=accum)
            h[start:stop] += xp.stack(fields[3:], axis=-1).sum(axis=0, dtype=accum)
    if singular is not None:
        e[singular] = np.nan + 0j
        h[singular] = np.nan + 0j
    return asnumpy(e), asnumpy(h)
