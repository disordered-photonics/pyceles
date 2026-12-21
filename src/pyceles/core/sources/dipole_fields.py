"""Elementary electric-dipole Green tensor and curl, without radial interpolation."""

from __future__ import annotations

from functools import cache

import numpy as np

from pyceles._cuda_constants import CUDA_MATH_CONSTANTS
from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles._optional import import_cupy
from pyceles.core.geometry_bounds import coincident_point_mask


def _green_pairs(delta, moment, k, k0):
    dx, dy, dz = np.moveaxis(delta, -1, 0)
    px, py, pz = np.moveaxis(moment, -1, 0)
    real = k0.dtype
    # Preserve geometry precision through differences and the norm. A
    # coincident pair contributes zero here; the caller chooses whether its
    # singular bulk field is excluded or marks the complete target NaN.
    distance = np.sqrt(dx * dx + dy * dy + dz * dz)
    safe = np.where(distance == 0, 1, distance)
    r = safe.astype(real)
    x, y, z = (dx / safe).astype(real), (dy / safe).astype(real), (dz / safe).astype(real)
    dot = x * px + y * py + z * pz
    phase = np.exp(1j * k * r) / (4 * np.pi * r)
    phase = np.where(distance == 0, 0, phase)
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


def _dipole_fields_numpy(points, positions, moments, k, k0, accum, batch_size):
    e = np.zeros(points.shape, dtype=accum)
    h = np.zeros_like(e)
    pair_cap = 65536
    batch_size = min(batch_size, pair_cap)
    for start in range(0, len(points), batch_size):
        stop = min(start + batch_size, len(points))
        source_batch = pair_cap // (stop - start)
        for first in range(0, len(positions), source_batch):
            sources = slice(first, first + source_batch)
            delta = points[None, start:stop] - positions[sources, None]
            fields = _green_pairs(delta, moments[sources, None], k, k0)
            e[start:stop] += np.stack(fields[:3], axis=-1).sum(axis=0, dtype=accum)
            h[start:stop] += np.stack(fields[3:], axis=-1).sum(axis=0, dtype=accum)
    return e, h


@cache
def _dipole_kernel(compute: str, accum: str):
    cupy, _ = import_cupy()
    real = "float" if compute == "complex64" else "double"
    wide = "float" if accum == "complex64" else "double"
    source = (
        f"""
    #include <cupy/complex.cuh>
    {CUDA_MATH_CONSTANTS}
    using Real = {real};
    using Value = complex<Real>;
    using Wide = {wide};
    using Sum = complex<Wide>;
    constexpr Real four_pi = Real(4.0 * pyceles_math::pi);
    """
        + r"""
    extern "C" __global__ void dipole_fields(
        const double* points, const double* positions, const Value* moments,
        int n, int sources, int width, Value k, Real k0, Sum* e, Sum* h
    ) {
        // Each power-of-two group reduces one source partition for one target.
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        const int point = tid / width;
        // width divides the warp: the tail drops whole lane groups, never
        // a subset of the lanes named by their shuffle mask.
        if (point >= n) return;
        const int lane = threadIdx.x % width;
        const int base = 3 * point;
        Sum field[6] = {};
        for (int j = blockIdx.y * width + lane; j < sources; j += gridDim.y * width) {
            const double dx = points[base] - positions[3*j];
            const double dy = points[base+1] - positions[3*j+1];
            const double dz = points[base+2] - positions[3*j+2];
            const double distance = sqrt(dx*dx + dy*dy + dz*dz);
            if (distance == 0) continue;
            const Real r = distance, x = dx/distance, y = dy/distance, z = dz/distance;
            const Value px = moments[3*j], py = moments[3*j+1], pz = moments[3*j+2];
            const Value dot = x*px + y*py + z*pz;
            const Value kr = k*r;
            const Value phase = exp(Value(-kr.imag(), kr.real())) / (four_pi*r);
            const Value inv = Value(1, 0) / kr;
            const Value i_inv(-inv.imag(), inv.real());
            const Value near_term = inv*inv - i_inv;
            const Value scale = k0*k0*phase;
            const Value curl = k0*k*phase*(Real(1) + i_inv);
            field[0] += Sum(scale*(px - x*dot + near_term*(3*x*dot - px)));
            field[1] += Sum(scale*(py - y*dot + near_term*(3*y*dot - py)));
            field[2] += Sum(scale*(pz - z*dot + near_term*(3*z*dot - pz)));
            field[3] += Sum(curl*(y*pz - z*py));
            field[4] += Sum(curl*(z*px - x*pz));
            field[5] += Sum(curl*(x*py - y*px));
        }
        const unsigned mask = (0xffffffffu >> (32-width)) << (threadIdx.x % 32 - lane);
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            Wide re = field[c].real(), im = field[c].imag();
            for (int offset = width/2; offset; offset /= 2) {
                re += __shfl_down_sync(mask, re, offset, width);
                im += __shfl_down_sync(mask, im, offset, width);
            }
            if (lane == 0) {
                const int i = 3 * (blockIdx.y * n + point) + c % 3;
                (c < 3 ? e : h)[i] = Sum(re, im);
            }
        }
    }
    """
    )
    return cupy.RawKernel(source, "dipole_fields")


def _dipole_fields_cupy(points, positions, moments, k, k0, accum, batch_size):
    cupy, _ = import_cupy()
    kernel = _dipole_kernel(moments.dtype.name, accum.name)
    width = min(32, 1 << (len(positions) - 1).bit_length())
    pts = cupy.asarray(points, order="C")
    pos = cupy.asarray(positions, order="C")
    p = cupy.asarray(moments, order="C")
    e = cupy.empty(points.shape, dtype=accum)
    h = cupy.empty_like(e)
    for start in range(0, len(points), batch_size):
        n = min(batch_size, len(points) - start)
        # Sparse probes need parallelism across sources. Limit temporary
        # storage to at most 256 target partials, independent of source count.
        splits = min((len(pos) + width - 1) // width, max(1, 256 // n))
        if splits > 1:
            out_e = cupy.empty((splits, n, 3), dtype=accum)
            out_h = cupy.empty_like(out_e)
        else:
            out_e, out_h = e[start : start + n], h[start : start + n]
        kernel(
            ((n * width + 31) // 32, splits),
            (32,),
            (
                pts[start : start + n],
                pos,
                p,
                np.int32(n),
                np.int32(len(pos)),
                np.int32(width),
                k,
                k0,
                out_e,
                out_h,
            ),
        )
        if splits > 1:
            out_e.sum(axis=0, out=e[start : start + n])
            out_h.sum(axis=0, out=h[start : start + n])
    return cupy.asnumpy(e), cupy.asnumpy(h)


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
    floor. CuPy reduces the six field components directly on the device.
    """
    compute, accum = resolve_compute_accum_dtypes(
        compute_dtype=compute_dtype, accum_dtype=accum_dtype
    )
    if backend not in {"numpy", "cupy"}:
        raise ValueError("backend must be 'numpy' or 'cupy'")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    moments = np.asarray(moments, dtype=np.complex128).reshape(-1, 3)
    active = np.any(moments != 0, axis=1)
    positions, moments = positions[active], moments[active]
    singular = coincident_point_mask(points, positions) if not exclude_self else None
    if len(points) == 0 or len(positions) == 0:
        return np.zeros(points.shape, dtype=accum), np.zeros(points.shape, dtype=accum)
    evaluate = _dipole_fields_numpy if backend == "numpy" else _dipole_fields_cupy
    real = np.empty((), dtype=compute).real.dtype
    e, h = evaluate(
        points,
        positions,
        moments.astype(compute, copy=False),
        compute.type(k),
        real.type(k0),
        accum,
        batch_size,
    )
    if singular is not None:
        e[singular] = np.nan + 0j
        h[singular] = np.nan + 0j
    return e, h
