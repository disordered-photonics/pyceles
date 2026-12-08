"""Direct particle radiation-pattern boundaries on CuPy angular grids.

The host directional owner defines the basis. These kernels evaluate G(k) and
G(k).H with physical array strides and complex128 products/accumulation.
Physical reception uses G(conj(k)).H; no quadrature weight belongs here.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from .mlfmm_directional import DirectionalGridShape


@cache
def _emit_kernel(dtype: str) -> Any:
    from pyceles._optional import import_cupy

    cp, _ = import_cupy()
    coeff = "float" if dtype == "complex64" else "double"
    return cp.RawKernel(
        rf"""
        #include <cupy/complex.cuh>
        extern "C" __global__ void direct_emit(
            const int count, const int occupancy, const int nm, const int ndir,
            const int nrhs, const double kr, const double ki,
            const int* group_rows, const int* target_rows, const int* indices,
            const double* delta, const double* directions,
            const complex<{coeff}>* x, const complex<double>* basis,
            const long long xs0, const long long xs1, const long long xs2,
            const long long os0, const long long os1, const long long os2, const long long os3,
            complex<double>* out) {{
          long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
          long long total = (long long)count * 2 * ndir * nrhs;
          if (i >= total) return;
          int rhs = i % nrhs; long long t = i / nrhs;
          int direction = t % ndir; t /= ndir;
          int channel = t % 2; int row = t / 2;
          int group = group_rows[row];
          complex<double> sum(0, 0);
          for (int j = 0; j < occupancy; ++j) {{
            long long pair = (long long)group * occupancy + j;
            int particle = indices[pair];
            double dot = 0;
            for (int a = 0; a < 3; ++a)
              dot += delta[3 * pair + a] * directions[3 * direction + a];
            // delta is centre minus particle: G(k) has exp(+ik dot).
            double magnitude = exp(-ki * dot);
            double sine, cosine; sincos(kr * dot, &sine, &cosine);
            complex<double> phase(magnitude * cosine, magnitude * sine);
            complex<double> field(0, 0);
            for (int m = 0; m < nm; ++m) {{
              complex<{coeff}> value = x[particle * xs0 + m * xs1 + rhs * xs2];
              field += basis[((long long)channel * ndir + direction) * nm + m] *
                       complex<double>((double)value.real(), (double)value.imag());
            }}
            sum += phase * field;
          }}
          out[target_rows[row] * os0 + channel * os1 + direction * os2 + rhs * os3] = sum;
        }}
        """,
        "direct_emit",
    )


@cache
def _receive_kernel() -> Any:
    from pyceles._optional import import_cupy

    cp, _ = import_cupy()
    return cp.RawKernel(
        r"""
        #include <cupy/complex.cuh>
        extern "C" __global__ void direct_receive_adjoint(
            const int count, const int occupancy, const int nm, const int ndir,
            const int nrhs, const double kr, const double ki,
            const int* group_rows, const int* incoming_rows, const int* indices,
            const double* delta, const double* directions,
            const complex<double>* incoming, const complex<double>* basis,
            const long long is0, const long long is1, const long long is2, const long long is3,
            const long long os0, const long long os1, const long long os2,
            complex<double>* out) {
          long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
          long long total = (long long)count * occupancy * nm * nrhs;
          if (i >= total) return;
          int rhs = i % nrhs; long long t = i / nrhs;
          int mode = t % nm; t /= nm;
          int occ = t % occupancy; int row = t / occupancy;
          long long pair = (long long)group_rows[row] * occupancy + occ;
          int particle = indices[pair];
          complex<double> sum(0, 0);
          for (int d = 0; d < ndir; ++d) {
            double dot = 0;
            for (int a = 0; a < 3; ++a)
              dot += delta[3 * pair + a] * directions[3 * d + a];
            // G(k).H has exp(-i conj(k) dot); its magnitude matches G(k).
            double magnitude = exp(-ki * dot);
            double sine, cosine; sincos(-kr * dot, &sine, &cosine);
            complex<double> phase(magnitude * cosine, magnitude * sine);
            for (int c = 0; c < 2; ++c) {
              complex<double> b = basis[((long long)c * ndir + d) * nm + mode];
              sum += complex<double>(b.real(), -b.imag()) * phase *
                     incoming[incoming_rows[row] * is0 + c * is1 + d * is2 + rhs * is3];
            }
          }
          out[particle * os0 + mode * os1 + rhs * os2] += sum;
        }
        """,
        "direct_receive_adjoint",
    )


@dataclass(frozen=True)
class CuPyLeafBoundaryData:
    """Shared physical angular basis and phase geometry for one leaf grid."""

    grid: DirectionalGridShape
    basis: Any
    directions: Any
    k: complex


def _strides(array: Any) -> tuple[np.int64, ...]:
    return tuple(np.int64(stride // array.dtype.itemsize) for stride in array.strides)


def emit_particle_directions(
    coefficients: Any,
    *,
    group_rows: Any,
    target_rows: Any,
    indices: Any,
    deltas: Any,
    occupancy: int,
    basis: Any,
    directions: Any,
    out: Any,
    k: complex,
    cupy: Any,
) -> None:
    """Write selected leaf radiation patterns without materializing particle phases.

    Coefficients and output may be strided. Prepared basis, directions and
    index/geometry schedules are contiguous, with float64 displacement data.
    """
    if coefficients.dtype not in (cupy.complex64, cupy.complex128):
        raise ValueError("Direct emission requires complex64 or complex128 coefficients.")
    if out.dtype != cupy.complex128 or basis.dtype != cupy.complex128:
        raise ValueError("Direct angular boundary storage must be complex128.")
    nm, nrhs = int(coefficients.shape[1]), int(coefficients.shape[2])
    ndir = int(directions.shape[0])
    if basis.shape != (2, ndir, nm) or out.shape[1:] != (2, ndir, nrhs):
        raise ValueError("Direct emission basis/output shape mismatch.")
    count = int(group_rows.size)
    total = count * 2 * ndir * nrhs
    if not total:
        return
    _emit_kernel(coefficients.dtype.name)(
        ((total + 127) // 128,),
        (128,),
        (
            np.int32(count),
            np.int32(occupancy),
            np.int32(nm),
            np.int32(ndir),
            np.int32(nrhs),
            np.float64(k.real),
            np.float64(k.imag),
            group_rows,
            target_rows,
            indices,
            deltas,
            directions,
            coefficients,
            basis,
            *_strides(coefficients),
            *_strides(out),
            out,
        ),
    )


def receive_particle_directions(
    incoming: Any,
    *,
    group_rows: Any,
    incoming_rows: Any,
    indices: Any,
    deltas: Any,
    occupancy: int,
    basis: Any,
    directions: Any,
    out: Any,
    k: complex,
    cupy: Any,
) -> None:
    """Accumulate G(k).H into owned output; pass conjugated k for physical reception.

    Each scheduled particle/output row must have a unique writer within a
    launch. Repeated observation targets use distinct local query rows.
    Incoming channels and output may be strided; prepared basis and geometry
    retain the contiguous layouts used by emission.
    """
    if any(array.dtype != cupy.complex128 for array in (incoming, basis, out)):
        raise ValueError("Direct reception requires complex128 incoming, basis and output storage.")
    nm, nrhs = int(out.shape[1]), int(out.shape[2])
    ndir = int(directions.shape[0])
    if basis.shape != (2, ndir, nm) or incoming.shape[1:] != (2, ndir, nrhs):
        raise ValueError("Direct reception basis/incoming shape mismatch.")
    count = int(group_rows.size)
    total = count * int(occupancy) * nm * nrhs
    if not total:
        return
    _receive_kernel()(
        ((total + 127) // 128,),
        (128,),
        (
            np.int32(count),
            np.int32(occupancy),
            np.int32(nm),
            np.int32(ndir),
            np.int32(nrhs),
            np.float64(k.real),
            np.float64(k.imag),
            group_rows,
            incoming_rows,
            indices,
            deltas,
            directions,
            incoming,
            basis,
            *_strides(incoming),
            *_strides(out),
            out,
        ),
    )
