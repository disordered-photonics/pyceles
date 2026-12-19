"""Fused CuPy pairwise coupling for direct GPU matvecs.

The direct pairwise path assigns one CUDA lane to one destination particle and
one block to one scalar output mode. Sources are visited in the same launch,
so each output has a unique owner and no atomics are required. A small
compile-time RHS tile reuses translation work for block right-hand sides.

The scalar-mode decomposition is deliberate. A general output-mode tile was
useful while exploring the kernel, with workload-dependent tradeoffs. One
scalar mode provides a deliberately simple schedule for the supported
workloads; it is not a claim that larger tiles never win. RHS tiling reuses
the same translation rather than partitioning output modes. Neither choice
restricts the particle T matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from operator import index
from typing import Any

import numpy as np

from pyceles._dtypes import resolve_compute_accum_dtypes
from pyceles._optional import asnumpy, coerce_array, import_cupy, is_cupy_array
from pyceles.core.geometry_bounds import snapshot_particle_positions
from pyceles.core.indexing import n_modes
from pyceles.core.translation import RadialLUT

from .mode_metadata import compact_translation_data
from .radial_cupy import pack_linear_radial_lut, require_linear_radial_lut
from .translation_angular_cupy import (
    _TRANSLATION_LEGENDRE_COLUMN_SOURCE,
    _translation_legendre_coefficients,
)

COMPLEX128_DTYPE = np.dtype(np.complex128)


@cache
def _source_parallel_kernel(
    lmax: int,
    dtype_str: str,
    adjoint: bool = False,
    rhs_tile_size: int = 1,
    selected_rows: bool = False,
    accum_dtype_str: str | None = None,
    separate_points: bool = False,
    lmax_out: int | None = None,
):
    """Compile one fixed scalar-mode kernel for ``W`` or ``W^H``."""

    cupy, _ = import_cupy()
    dtype = np.dtype(dtype_str)
    accum_dtype = np.dtype(accum_dtype_str) if accum_dtype_str is not None else dtype
    if accum_dtype not in (dtype, np.dtype(np.complex128)):
        raise TypeError("Pairwise accumulation must preserve compute precision")
    if (selected_rows or separate_points) and adjoint:
        raise ValueError("Selected rows define forward reception, not an operator adjoint")
    if dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise TypeError(f"Unsupported CuPy raw-kernel dtype {dtype!r}.")
    real_type = "float" if dtype == np.dtype(np.complex64) else "double"
    complex_type = f"complex<{real_type}>"

    lmax_i = int(lmax)
    lmax_o = lmax_i if lmax_out is None else int(lmax_out)
    rhs_tile = index(rhs_tile_size)
    if rhs_tile < 1:
        raise ValueError("rhs_tile_size must be positive.")
    nmodes_source = n_modes(lmax_i)
    nmodes_target = n_modes(lmax_o)
    modes_in, modes_out = (
        (nmodes_target, nmodes_source) if adjoint else (nmodes_source, nmodes_target)
    )
    scalar_in, scalar_out = modes_in // 2, modes_out // 2
    max_degree = lmax_i + lmax_o
    n_orders = max_degree + 1
    n_p_pdm = n_orders * (n_orders + 1) // 2
    action = "adjoint" if adjoint else "forward"
    name = f"pairwise_source_parallel_{action}_{real_type}_l{lmax_i}_r{rhs_tile}"
    if lmax_o != lmax_i:
        name += f"_out{lmax_o}"
    accum_real_type = "float" if accum_dtype == np.dtype(np.complex64) else "double"
    accum_complex_type = f"complex<{accum_real_type}>"
    # Widen displacement, radial interpolation coordinates and azimuthal
    # recurrence when reception requests wider accumulation. The stored
    # radial and angular factors still use compute precision.
    geometry_suffix = "f" if accum_real_type == "float" else ""
    if selected_rows:
        name += f"_rows_{accum_real_type}"
    elif accum_dtype != dtype:
        name += f"_accum_{accum_real_type}"
    target_args = "const int ntargets, const int* __restrict__ target_ids," if selected_rows else ""
    target_count = "ntargets" if selected_rows else "ns"
    target_index = "destination_base + threadIdx.x"
    target_setup = (
        "const long long target = destination_base + threadIdx.x;\n"
        "            const long long s1 = target < ntargets ? target_ids[target] : -1;"
        if selected_rows
        else f"const long long s1 = {target_index};"
    )
    valid_target = "target < ntargets" if selected_rows else "s1 < ns"
    output_target = "target" if selected_rows else "s1"
    if separate_points:
        name += f"_points_{accum_real_type}"
        target_args = "const int ntargets, const double* __restrict__ target_positions,"
        target_count = "ntargets"
        valid_target = "s1 < ntargets"
    pair_valid = valid_target if separate_points else f"{valid_target} && s1 != source_idx"
    destination_positions = "target_positions" if separate_points else "positions"

    # W^H reverses the displacement, transposes the mode pair, and conjugates
    # the scalar translation coefficient.
    mode_in, mode_out = (
        ("mode_m_target", "mode_m_source") if adjoint else ("mode_m_source", "mode_m_target")
    )
    delta = f"m1 - {mode_in}[n2]" if adjoint else f"{mode_in}[n2] - m1"
    pair = f"n2 * {nmodes_source} + n1" if adjoint else f"n1 * {nmodes_source} + n2"
    cross_offset = scalar_in * nmodes_source if adjoint else scalar_in
    geom_dst, geom_src = ("source_idx", "s1") if adjoint else ("s1", "source_idx")
    imag_sign = "-" if adjoint else ""

    source = f"""
#include <cupy/complex.cuh>

{_TRANSLATION_LEGENDRE_COLUMN_SOURCE}

extern "C" __global__ void {name}(
    const int ns, const int nrhs,
    const double* __restrict__ positions,
    const {real_type}* __restrict__ re_h,
    const {real_type}* __restrict__ im_h,
    const double inv_dr, const int last_index,
    const {real_type}* __restrict__ legendre_coeffs,
    const {real_type}* __restrict__ re_ab,
    const {real_type}* __restrict__ im_ab,
    const int* __restrict__ mode_m_source,
    const int* __restrict__ mode_m_target,
    const int* __restrict__ pair_offset,
    const int* __restrict__ pair_pmin,
    const int* __restrict__ pair_pcount,
    const {complex_type}* __restrict__ x,
    {target_args}
    {accum_complex_type}* __restrict__ wx
) {{
    const int n1 = blockIdx.y;
    if (n1 >= {scalar_out}) return;

    __shared__ {real_type} x_re_shared[{modes_in * rhs_tile}];
    __shared__ {real_type} x_im_shared[{modes_in * rhs_tile}];
    const int m1 = {mode_out}[n1];

    for (int rhs_base = blockIdx.z * {rhs_tile}; rhs_base < nrhs;
         rhs_base += gridDim.z * {rhs_tile}) {{
        // The destination tile is block-uniform: padding lanes still stage
        // every source and participate in both barriers. Keep one owned
        // output per lane across the complete ascending source traversal.
        for (long long destination_base = (long long)blockIdx.x * blockDim.x;
             destination_base < {target_count};
             destination_base += (long long)blockDim.x * gridDim.x) {{
            {target_setup}
            {accum_real_type} total_m_re[{rhs_tile}] = {{}};
            {accum_real_type} total_m_im[{rhs_tile}] = {{}};
            {accum_real_type} total_n_re[{rhs_tile}] = {{}};
            {accum_real_type} total_n_im[{rhs_tile}] = {{}};
            for (int source_idx = 0; source_idx < ns; ++source_idx) {{
                for (int entry = threadIdx.x; entry < {modes_in * rhs_tile};
                     entry += blockDim.x) {{
                    const int n2 = entry / {rhs_tile};
                    const int rhs = rhs_base + entry % {rhs_tile};
                    const long long x_idx =
                        (((long long)source_idx * {modes_in} + n2) * nrhs) + rhs;
                    const {complex_type} value =
                        rhs < nrhs ? x[x_idx] : {complex_type}(0, 0);
                    x_re_shared[entry] = value.real();
                    x_im_shared[entry] = value.imag();
                }}
                __syncthreads();

                if ({pair_valid}) {{
                    const {accum_real_type} x21 = ({accum_real_type})
                        ({destination_positions}[3 * {geom_dst}] - positions[3 * {geom_src}]);
                    const {accum_real_type} y21 = ({accum_real_type})
                        ({destination_positions}[3 * {geom_dst} + 1] - positions[3 * {geom_src} + 1]);
                    const {accum_real_type} z21 = ({accum_real_type})
                        ({destination_positions}[3 * {geom_dst} + 2] - positions[3 * {geom_src} + 2]);
                    const {accum_real_type} r = sqrt{geometry_suffix}(
                        x21 * x21 + y21 * y21 + z21 * z21);
                    const {real_type} ct = z21 / r;
                    const {accum_real_type} rho = hypot{geometry_suffix}(x21, y21);
                    const {real_type} st = rho / r;

                    {real_type} re_h_local[{n_orders}];
                    {real_type} im_h_local[{n_orders}];
                    {real_type} p_pdm[{n_p_pdm}];
                    {real_type} cos_mphi[{n_orders}];
                    {real_type} sin_mphi[{n_orders}];
                    int i0 = 0;
                    {real_type} frac = ({real_type})0;
                    if (r > ({real_type})0) {{
                        const {accum_real_type} t = r * ({accum_real_type})inv_dr;
                        i0 = (int)floor{geometry_suffix}(t);
                        frac = ({real_type})(t - i0);
                        if (i0 < 0) {{ i0 = 0; frac = ({real_type})0; }}
                        if (i0 >= last_index) {{
                            i0 = last_index - 1; frac = ({real_type})1;
                        }}
                    }}
                    const {real_type} one_minus_frac = ({real_type})1 - frac;
                    for (int p = 0; p < {n_orders}; ++p) {{
                        const long long lo = (long long)i0 * {n_orders} + p;
                        const long long hi = lo + {n_orders};
                        re_h_local[p] = r <= ({real_type})0 ? re_h[p] :
                            one_minus_frac * re_h[lo] + frac * re_h[hi];
                        im_h_local[p] = r <= ({real_type})0 ? im_h[p] :
                            one_minus_frac * im_h[lo] + frac * im_h[hi];
                    }}
                    {real_type} st_power = 1;
                    #pragma unroll
                    for (int m = 0; m < {n_orders}; ++m) {{
                        translation_legendre_from_power<{real_type}>(
                            m, {max_degree}, ct, st_power, legendre_coeffs, p_pdm);
                        st_power *= st;
                    }}
                    // Positive powers of (x + i y)/rho suffice. Restart the
                    // recurrence for each displacement: its length depends
                    // on multipole order, not particle count. On the axis
                    // every nonzero order vanishes in the Legendre factor.
                    const {accum_real_type} u = rho > 0 ? x21 / rho : 1;
                    const {accum_real_type} v = rho > 0 ? y21 / rho : 0;
                    {accum_real_type} cm = 1, sm = 0;
                    #pragma unroll
                    for (int m = 0; m < {n_orders}; ++m) {{
                        cos_mphi[m] = cm;
                        sin_mphi[m] = sm;
                        const {accum_real_type} next = cm * u - sm * v;
                        sm = sm * u + cm * v;
                        cm = next;
                    }}

                    {accum_real_type} re_m[{rhs_tile}] = {{}};
                    {accum_real_type} im_m[{rhs_tile}] = {{}};
                    {accum_real_type} re_n[{rhs_tile}] = {{}};
                    {accum_real_type} im_n[{rhs_tile}] = {{}};
                    for (int n2 = 0; n2 < {scalar_in}; ++n2) {{
                        const int delta_m = {delta};
                        const int abs_dm = delta_m < 0 ? -delta_m : delta_m;
                        const int pair_a = {pair};
                        const int pair_b = pair_a + {cross_offset};
                        {real_type} a_re = 0, a_im = 0;
                        {real_type} b_re = 0, b_im = 0;
                        const int base_a = pair_offset[pair_a];
                        const int start_a = pair_pmin[pair_a];
                        for (int ip = 0; ip < pair_pcount[pair_a]; ++ip) {{
                            const int p = start_a + 2 * ip;
                            const {real_type} v = re_ab[base_a + ip] *
                                p_pdm[p * (p + 1) / 2 + abs_dm];
                            a_re += v * re_h_local[p];
                            a_im += v * im_h_local[p];
                        }}
                        const int base_b = pair_offset[pair_b];
                        const int start_b = pair_pmin[pair_b];
                        for (int ip = 0; ip < pair_pcount[pair_b]; ++ip) {{
                            const int p = start_b + 2 * ip;
                            const {real_type} v = im_ab[base_b + ip] *
                                p_pdm[p * (p + 1) / 2 + abs_dm];
                            b_re += v * re_h_local[p];
                            b_im += v * im_h_local[p];
                        }}
                        const {real_type} c = cos_mphi[abs_dm];
                        const {real_type} s = delta_m < 0 ? -sin_mphi[abs_dm] : sin_mphi[abs_dm];
                        const {accum_real_type} ar = a_re * c - a_im * s;
                        const {accum_real_type} ai = {imag_sign}(a_re * s + a_im * c);
                        const {accum_real_type} br = -b_im * c - b_re * s;
                        const {accum_real_type} bi = {imag_sign}(-b_im * s + b_re * c);
                        #pragma unroll
                        for (int rr = 0; rr < {rhs_tile}; ++rr) {{
                            const int xm = n2 * {rhs_tile} + rr;
                            const int xn = (n2 + {scalar_in}) * {rhs_tile} + rr;
                            const {real_type} xm_re = x_re_shared[xm];
                            const {real_type} xm_im = x_im_shared[xm];
                            const {real_type} xn_re = x_re_shared[xn];
                            const {real_type} xn_im = x_im_shared[xn];
                            re_m[rr] += ar * xm_re - ai * xm_im;
                            im_m[rr] += ar * xm_im + ai * xm_re;
                            re_m[rr] += br * xn_re - bi * xn_im;
                            im_m[rr] += br * xn_im + bi * xn_re;
                            re_n[rr] += br * xm_re - bi * xm_im;
                            im_n[rr] += br * xm_im + bi * xm_re;
                            re_n[rr] += ar * xn_re - ai * xn_im;
                            im_n[rr] += ar * xn_im + ai * xn_re;
                        }}
                    }}
                    #pragma unroll
                    for (int rr = 0; rr < {rhs_tile}; ++rr) {{
                        // Preserve the per-pair subtotal and source order.
                        // Do not fold each mode/p term into the source total.
                        total_m_re[rr] += re_m[rr];
                        total_m_im[rr] += im_m[rr];
                        total_n_re[rr] += re_n[rr];
                        total_n_im[rr] += im_n[rr];
                    }}
                }}
                __syncthreads();
            }}
            if ({valid_target}) {{
                #pragma unroll
                for (int rr = 0; rr < {rhs_tile}; ++rr) {{
                    const int rhs = rhs_base + rr;
                    if (rhs < nrhs) {{
                        const long long ym =
                            ({output_target} * {modes_out} + n1) * nrhs + rhs;
                        const long long yn = ym + (long long){scalar_out} * nrhs;
                        wx[ym] = {accum_complex_type}(total_m_re[rr], total_m_im[rr]);
                        wx[yn] = {accum_complex_type}(total_n_re[rr], total_n_im[rr]);
                    }}
                }}
            }}
        }}
    }}
}}
"""
    return cupy.RawKernel(source, name)


@dataclass
class CuPyPairwiseCouplingOperator:
    """Direct GPU pairwise coupling with linear radial lookup and exact adjoints.

    Supplied radial storage must already match the compute precision. The
    preparing caller certifies the physical interval for its actual queries
    (full, selected particle centres, or separate receiving points).
    """

    lmax: int
    k: complex
    positions: np.ndarray
    radial_lut: RadialLUT | None
    dtype: np.dtype = COMPLEX128_DTYPE
    lmax_out: int | None = field(default=None, kw_only=True)
    _table_args: tuple[Any, ...] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.positions = snapshot_particle_positions(self.positions)
        self.dtype = np.dtype(self.dtype)
        if self.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise TypeError(
                "CuPy pairwise coupling supports only complex64 and complex128. "
                f"Got {self.dtype!r}."
            )
        if self.radial_lut is not None:
            require_linear_radial_lut(self.radial_lut)
            if self.radial_lut.max_degree < self.lmax + self.receiving_order:
                raise ValueError("CuPy radial table must cover the requested order.")
            if self.radial_lut.k != complex(self.k):
                raise ValueError("CuPy radial table wavenumber must match the coupling wavenumber.")
            if self.radial_lut.dtype != self.dtype:
                raise ValueError(
                    "Prepare guarded radial storage in the requested native precision "
                    "and certify its query interval before constructing the CuPy operator."
                )

    @property
    def n_modes(self) -> int:
        return n_modes(self.lmax)

    @property
    def receiving_order(self) -> int:
        return self.lmax if self.lmax_out is None else self.lmax_out

    @property
    def n_particles(self) -> int:
        return int(self.positions.shape[0])

    @property
    def real_dtype(self) -> np.dtype:
        return np.dtype(np.float32 if self.dtype == np.dtype(np.complex64) else np.float64)

    def _raw_kernel_table_args(self) -> tuple[Any, ...]:
        """Prepare this operator's geometry and tables in native argument order."""
        if self._table_args is not None:
            return self._table_args
        radial_lut = self.radial_lut
        if radial_lut is None:
            raise ValueError("CuPy pairwise translation requires a radial LUT.")
        cupy, _ = import_cupy()
        real_dtype = self.real_dtype
        max_degree = self.lmax + self.receiving_order
        re_ab, im_ab, offsets, starts, counts, m_out, m_in = compact_translation_data(
            self.receiving_order, self.lmax, self.dtype
        )
        mode_in = cupy.asarray(m_in)
        mode_out = mode_in if self.receiving_order == self.lmax else cupy.asarray(m_out)
        coeff = _translation_legendre_coefficients(max_degree, dtype=real_dtype)
        re_h, im_h = pack_linear_radial_lut(
            radial_lut, max_degree=max_degree, real_dtype=real_dtype
        )
        self._table_args = (
            cupy.asarray(np.ascontiguousarray(self.positions, dtype=np.float64).reshape(-1)),
            cupy.asarray(re_h),
            cupy.asarray(im_h),
            np.float64(radial_lut._inv_dr),
            np.int32(radial_lut._last_index),
            cupy.asarray(coeff.reshape(-1)),
            cupy.asarray(re_ab),
            cupy.asarray(im_ab),
            mode_in,
            mode_out,
            cupy.asarray(offsets.reshape(-1)),
            cupy.asarray(starts.reshape(-1)),
            cupy.asarray(counts.reshape(-1)),
        )
        return self._table_args

    def _array(self, x: np.ndarray | object, modes: int):
        cupy, _ = import_cupy()
        raw = coerce_array(x, dtype=self.dtype, prefer_cupy=True)
        expected = self.n_particles * modes
        if int(raw.ndim) == 1:
            if int(raw.size) != expected:
                raise ValueError(f"Input length must be {expected}; got {int(raw.size)}.")
            return cupy.ascontiguousarray(raw.reshape(self.n_particles, modes, 1)), True
        if int(raw.ndim) == 2:
            if int(raw.shape[0]) != expected:
                raise ValueError(
                    f"Input first dimension must be {expected}; got {int(raw.shape[0])}."
                )
            return cupy.ascontiguousarray(
                raw.reshape(self.n_particles, modes, int(raw.shape[1]))
            ), False
        raise ValueError(f"Input must be 1D or 2D. Got shape {tuple(raw.shape)}.")

    def _launch_config(
        self, nrhs: int, n_targets: int, modes_out: int
    ) -> tuple[int, int, int, int]:
        cupy, _ = import_cupy()
        props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.runtime.getDevice())
        max_threads = int(props["maxThreadsPerBlock"])
        target = 64 if self.dtype == np.dtype(np.complex64) else 32
        threads = min(max_threads, target)
        blocks_x = min(
            int(props["maxGridSize"][0]),
            (n_targets + threads - 1) // threads,
        )
        grid_y = modes_out // 2
        rhs_tile = 1 if nrhs == 1 else min(4, nrhs)
        grid_z = min(
            int(props["maxGridSize"][2]),
            (nrhs + rhs_tile - 1) // rhs_tile,
        )
        return int(blocks_x), int(threads), int(grid_y), int(grid_z)

    def _apply_gpu(
        self,
        x: np.ndarray | object,
        *,
        adjoint: bool = False,
        targets: np.ndarray | None = None,
        points: np.ndarray | None = None,
        accum_dtype: np.dtype | None = None,
    ):
        cupy, _ = import_cupy()
        input_modes = self.n_modes
        output_modes = n_modes(self.receiving_order)
        if adjoint:
            input_modes, output_modes = output_modes, input_modes
        arr, squeezed = self._array(x, input_modes)
        nrhs = int(arr.shape[2])
        rhs_tile = 1 if nrhs == 1 else min(4, nrhs)
        _, output_dtype = resolve_compute_accum_dtypes(
            compute_dtype=self.dtype,
            accum_dtype=self.dtype if accum_dtype is None else accum_dtype,
        )
        n_targets = self.n_particles
        if points is not None:
            n_targets = len(points)
        elif targets is not None:
            n_targets = len(targets)
        # No particle pair means W=0, with no translation tables or kernel
        # resources needed for either the forward or adjoint action.
        output = cupy.zeros((n_targets, output_modes, nrhs), dtype=output_dtype)
        if self.n_particles > (0 if points is not None else 1) and nrhs and n_targets:
            table_args = self._raw_kernel_table_args()
            kernel = _source_parallel_kernel(
                self.lmax,
                self.dtype.str,
                adjoint,
                rhs_tile,
                selected_rows=targets is not None,
                accum_dtype_str=None if output_dtype == self.dtype else output_dtype.str,
                separate_points=points is not None,
                lmax_out=self.lmax_out,
            )
            blocks_x, threads, grid_y, grid_z = self._launch_config(nrhs, n_targets, output_modes)
            target_args: tuple[Any, ...] = ()
            if points is not None:
                target_args = (
                    np.int32(n_targets),
                    cupy.asarray(np.ascontiguousarray(points, dtype=np.float64).reshape(-1)),
                )
            elif targets is not None:
                target_args = (np.int32(n_targets), cupy.asarray(targets, dtype=cupy.int32))
            kernel(
                (blocks_x, grid_y, grid_z),
                (threads,),
                (
                    np.int32(self.n_particles),
                    np.int32(nrhs),
                    *table_args,
                    arr.reshape(-1),
                    *target_args,
                    output.reshape(-1),
                ),
            )
        if squeezed:
            return output.reshape(n_targets * output_modes)
        return output.reshape(n_targets * output_modes, nrhs)

    def apply_rows(
        self, x: np.ndarray | object, targets: np.ndarray, *, accum_dtype: np.dtype | None = None
    ) -> np.ndarray | object:
        """Evaluate exact regular reception at selected particle centres.

        Output follows target order, including repeats. Sources stay global;
        each target excludes only its own particle. No full all-target action
        or dense translation blocks are formed.
        """
        indices = np.asarray(targets)
        if indices.ndim != 1:
            raise ValueError("Reception targets must be a one-dimensional index vector")
        if indices.size == 0:
            indices = np.zeros(0, dtype=np.int32)
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("Reception targets must contain integers")
        if np.any(indices < 0) or np.any(indices >= self.n_particles):
            raise IndexError("Reception targets must be valid particle indices")
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        out = self._apply_gpu(x, targets=indices, accum_dtype=accum_dtype)
        return out if is_cupy_array(x) else asnumpy(out)

    def apply(self, x: np.ndarray | object) -> np.ndarray | object:
        out = self._apply_gpu(x)
        return out if is_cupy_array(x) else asnumpy(out)

    def apply_adjoint(self, x: np.ndarray | object) -> np.ndarray | object:
        out = self._apply_gpu(x, adjoint=True)
        return out if is_cupy_array(x) else asnumpy(out)


__all__ = ["CuPyPairwiseCouplingOperator", "_source_parallel_kernel"]
