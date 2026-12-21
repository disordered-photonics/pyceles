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

from pyceles.core.indexing import n_modes

from .mlfmm_directional import DirectionalGridShape


@cache
def _emit_kernel(dtype: str, *, lossless: bool) -> Any:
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
          long long total = (long long)count * ndir * nrhs;
          if (i >= total) return;
          int rhs = i % nrhs; long long t = i / nrhs;
          int direction = t % ndir; int row = t / ndir;
          int group = group_rows[row];
          // Both polarization channels share the phase and particle coefficients.
          complex<double> sum0(0, 0), sum1(0, 0);
          const complex<double>* basis0 = basis + (long long)direction * nm;
          const complex<double>* basis1 = basis0 + (long long)ndir * nm;
          for (int j = 0; j < occupancy; ++j) {{
            long long pair = (long long)group * occupancy + j;
            int particle = indices[pair];
            double dot = 0;
            for (int a = 0; a < 3; ++a)
              dot += delta[3 * pair + a] * directions[3 * direction + a];
            // delta is centre minus particle: G(k) has exp(+ik dot).
            double sine, cosine; sincos(kr * dot, &sine, &cosine);
        #ifndef LOSSLESS_HOST
            double magnitude = exp(-ki * dot);
            cosine *= magnitude;
            sine *= magnitude;
        #endif
            complex<double> phase(cosine, sine);
            complex<double> field0(0, 0), field1(0, 0);
            // The canonical circular basis has equal M/N columns in c+
            // and opposite M/N columns in c-. Widen before combining.
            const int ns = nm / 2;
            for (int m = 0; m < ns; ++m) {{
              const long long xi = particle * xs0 + m * xs1 + rhs * xs2;
              const complex<double> xm(x[xi]);
              const complex<double> xn(x[xi + (long long)ns * xs1]);
              field0 += basis0[m] * (xm + xn);
              field1 += basis1[m] * (xm - xn);
            }}
            sum0 += phase * field0;
            sum1 += phase * field1;
          }}
          long long output = target_rows[row] * os0 + direction * os2 + rhs * os3;
          out[output] = sum0;
          out[output + os1] = sum1;
        }}
        """,
        "direct_emit",
        options=("-DLOSSLESS_HOST",) if lossless else (),
    )


@cache
def _receive_kernel(width: int, *, lossless: bool) -> Any:
    from pyceles._optional import import_cupy

    cp, _ = import_cupy()
    options: tuple[str, ...] = (f"-DPHASE_TILE_WIDTH={width}",)
    if lossless:
        options += ("-DLOSSLESS_HOST",)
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
          constexpr int width = PHASE_TILE_WIDTH;
          const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
          const int lane = threadIdx.x % width;
          const int mode_tiles = (nm / 2 * nrhs + width - 1) / width;
          const long long tile = i / width;
          const long long p = tile / mode_tiles;
          if (p >= (long long)count * occupancy) return;
          const int item = (tile % mode_tiles) * width + lane;
          const int mode = item / nrhs, rhs = item % nrhs;
          const int row = p / occupancy;
          const long long pair = (long long)group_rows[row] * occupancy + p % occupancy;
          const complex<double>* field = incoming + incoming_rows[row] * is0 + rhs * is3;
          const unsigned mask = (0xffffffffu >> (32 - width)) << ((threadIdx.x % 32) - lane);
          complex<double> sum_m(0, 0), sum_n(0, 0);
          // Each lane prepares one phase in the tile. The same lanes then
          // accumulate different modes/RHS in the original direction order.
          for (int start = 0; start < ndir; start += width) {
            double real = 0, imag = 0;
            const int phase_dir = start + lane;
            if (phase_dir < ndir) {
              double dot = 0;
              for (int a = 0; a < 3; ++a)
                dot += delta[3 * pair + a] * directions[3 * phase_dir + a];
              // G(k).H has exp(-i conj(k) dot); its magnitude matches G(k).
              sincos(-kr * dot, &imag, &real);
        #ifndef LOSSLESS_HOST
              double magnitude = exp(-ki * dot);
              real *= magnitude;
              imag *= magnitude;
        #endif
            }
            const int stop = min(width, ndir - start);
            for (int j = 0; j < stop; ++j) {
              const double phase_re = __shfl_sync(mask, real, j, width);
              const double phase_im = __shfl_sync(mask, imag, j, width);
              if (mode < nm / 2) {
                const int d = start + j;
                complex<double> phase(phase_re, phase_im);
                for (int c = 0; c < 2; ++c) {
                  complex<double> b = basis[((long long)c * ndir + d) * nm + mode];
                  const auto term = complex<double>(b.real(), -b.imag()) * phase
                                    * field[c * is1 + d * is2];
                  // c+ has equal M/N columns and c- opposite ones.
                  // Preserve the original per-direction accumulation order.
                  sum_m += term;
                  sum_n += c == 0 ? term : -term;
                }
              }
            }
          }
          if (mode < nm / 2) {
            const long long index = indices[pair] * os0 + mode * os1 + rhs * os2;
            out[index] += sum_m;
            out[index + (nm / 2) * os1] += sum_n;
          }
        }
        """,
        "direct_receive_adjoint",
        options=options,
    )


@dataclass(frozen=True)
class CuPyLeafBoundaryData:
    """Shared physical angular basis and phase geometry for one leaf grid."""

    grid: DirectionalGridShape
    basis: Any
    directions: Any
    k: complex


def _upload_particle_basis(
    basis: np.ndarray, *, grid: DirectionalGridShape, source_order: int, cupy: Any
) -> Any:
    """Validate the common circular-basis contract before native upload."""
    nm = n_modes(source_order)
    if np.shape(basis) != (2, grid.n_directions, nm):
        raise ValueError("MLFMM leaf basis must match the angular grid and source order.")
    half = nm // 2
    if not (
        np.array_equal(basis[0, :, :half], basis[0, :, half:])
        and np.array_equal(basis[1, :, :half], -basis[1, :, half:])
    ):
        raise ValueError("MLFMM leaf basis must preserve circular polarization symmetry.")
    return cupy.asarray(basis, dtype=cupy.complex128, order="C")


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
    The basis must be the canonical circular particle basis, validated at upload.
    """
    if coefficients.dtype not in (cupy.complex64, cupy.complex128):
        raise ValueError("Direct emission requires complex64 or complex128 coefficients.")
    if out.dtype != cupy.complex128 or basis.dtype != cupy.complex128:
        raise ValueError("Direct angular boundary storage must be complex128.")
    nm, nrhs = int(coefficients.shape[1]), int(coefficients.shape[2])
    ndir = int(directions.shape[0])
    if nm % 2 or basis.shape != (2, ndir, nm) or out.shape[1:] != (2, ndir, nrhs):
        raise ValueError("Direct emission basis/output shape mismatch.")
    count = int(group_rows.size)
    total = count * ndir * nrhs
    if not total:
        return
    _emit_kernel(coefficients.dtype.name, lossless=k.imag == 0.0)(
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
    retain the canonical circular basis and contiguous layouts used by emission.
    """
    if any(array.dtype != cupy.complex128 for array in (incoming, basis, out)):
        raise ValueError("Direct reception requires complex128 incoming, basis and output storage.")
    nm, nrhs = int(out.shape[1]), int(out.shape[2])
    ndir = int(directions.shape[0])
    if nm % 2 or basis.shape != (2, ndir, nm) or incoming.shape[1:] != (2, ndir, nrhs):
        raise ValueError("Direct reception basis/incoming shape mismatch.")
    count = int(group_rows.size)
    outputs = nm // 2 * nrhs
    if not count * int(occupancy) * outputs:
        return
    width = min(32, max(4, 1 << (outputs - 1).bit_length()))
    total = count * int(occupancy) * ((outputs + width - 1) // width) * width
    _receive_kernel(width, lossless=k.imag == 0.0)(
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
