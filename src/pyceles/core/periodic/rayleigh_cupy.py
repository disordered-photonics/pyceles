"""CuPy helpers for the hybrid periodic Rayleigh operator."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

from pyceles._optional import import_cupy
from pyceles.core.indexing import n_modes
from pyceles.core.periodic.rayleigh import (
    RayleighPlan,
    _cartesian_xy_z_layout,
    _rayleigh_destination_tables,
    resolve_rayleigh_mode_chunk_size,
)


@cache
def _rayleigh_phase_kernels() -> tuple[Any, Any]:
    """Apply the two lateral factors in place without a conjugated phase array."""
    cp, _ = import_cupy()
    return (
        cp.ElementwiseKernel(
            "T value, T phase",
            "T out",
            "out = value * conj(phase)",
            "pyceles_rayleigh_source_phase",
        ),
        cp.ElementwiseKernel(
            "T value, T phase, T weight",
            "T out",
            "out = (value * phase) * weight",
            "pyceles_rayleigh_destination_phase",
        ),
    )


def _cuda_types(dtype_name: str) -> tuple[str, str, str, str, str]:
    dtype = np.dtype(dtype_name)
    if dtype == np.dtype(np.complex64):
        return "float", "complex<float>", "c64", "sincosf", "expf"
    if dtype == np.dtype(np.complex128):
        return "double", "complex<double>", "c128", "sincos", "exp"
    raise TypeError(f"Unsupported Rayleigh CUDA dtype {dtype!r}.")


@cache
def _scan_kernel_source(
    dtype_name: str,
    accumulation_dtype_name: str | None = None,
    indexed: bool = False,
) -> tuple[str, str]:
    storage_scalar, storage_complex, storage_suffix, _, _ = _cuda_types(dtype_name)
    accum_name = dtype_name if accumulation_dtype_name is None else accumulation_dtype_name
    accum_scalar, accum_complex, accum_suffix, sincos, exponential = _cuda_types(accum_name)
    storage_dtype = np.dtype(dtype_name)
    accum_dtype = np.dtype(accum_name)
    if accum_dtype.itemsize < storage_dtype.itemsize:
        raise ValueError(
            "Rayleigh scan accumulation dtype cannot be narrower than source storage "
            f"({storage_dtype.name}); got {accum_dtype.name}."
        )
    mixed = accum_dtype != storage_dtype
    kernel_suffix = storage_suffix if not mixed else f"{storage_suffix}_accum_{accum_suffix}"
    indexed_suffix = "_indexed" if indexed else ""
    kernel_name = f"pyceles_rayleigh_scan_{kernel_suffix}{indexed_suffix}"
    load_source = (
        "source[src_idx]"
        if not mixed
        else f"{accum_complex}(({accum_scalar})source[src_idx].real(), "
        f"({accum_scalar})source[src_idx].imag())"
    )
    store_output = (
        "output[out_idx] = accumulator;"
        if not mixed
        else f"output[out_idx] = {storage_complex}(({storage_scalar})accumulator.real(), "
        f"({storage_scalar})accumulator.imag());"
    )
    index_args = "    const int* q_indices,\n    const long long n_selected_q,\n" if indexed else ""
    lane_count = "n_selected_q * n_pol * n_rhs" if indexed else "n_q * n_pol * n_rhs"
    q_expr = "q_indices[temp / n_pol]" if indexed else "temp / n_pol"
    source = f"""
#include <cupy/complex.cuh>

__device__ inline {accum_complex} pyceles_rayleigh_phase_{kernel_suffix}(
    const complex<double> gamma,
    const double distance)
{{
    const {accum_scalar} scaled_distance = ({accum_scalar})distance;
    const {accum_scalar} gamma_real = ({accum_scalar})gamma.real();
    const {accum_scalar} gamma_imag = ({accum_scalar})gamma.imag();
    if (gamma_real == ({accum_scalar})0 && gamma_imag != ({accum_scalar})0) {{
        return {accum_complex}(
            {exponential}(-gamma_imag * scaled_distance),
            ({accum_scalar})0
        );
    }}
    {accum_scalar} sine;
    {accum_scalar} cosine;
    {sincos}(gamma_real * scaled_distance, &sine, &cosine);
    if (gamma_imag == ({accum_scalar})0) {{
        return {accum_complex}(cosine, sine);
    }}
    const {accum_scalar} decay = {exponential}(-gamma_imag * scaled_distance);
    return {accum_complex}(decay * cosine, decay * sine);
}}

extern "C" __global__
void {kernel_name}(
    const {storage_complex}* source,
    const double* z,
    const complex<double>* gamma,
    const long long n_particles,
    const long long n_q,
    const long long n_pol,
    const long long n_rhs,
{index_args}
    const double z_cut,
    const int upward,
    {storage_complex}* output)
{{
    const long long lane = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long n_lanes = {lane_count};
    if (lane >= n_lanes) return;
    const long long rhs = lane % n_rhs;
    const long long temp = lane / n_rhs;
    const long long pol = temp % n_pol;
    const long long q = {q_expr};
    if (q < 0 || q >= n_q) return;
    {accum_complex} accumulator = {accum_complex}(0.0, 0.0);
    const long long step = upward ? 1 : -1;
    const long long first = upward ? 0 : n_particles - 1;
    const long long stride = n_q * n_pol * n_rhs;
    const long long offset = (q * n_pol + pol) * n_rhs + rhs;
    long long pointer = first;
    for (long long i = first; i >= 0 && i < n_particles; i += step) {{
        // Propagate only a nonempty history. The immediately preceding
        // source, if admitted, travels exactly the same distance.
        const bool active = pointer != first;
        {accum_complex} phase;
        if (active) {{
            phase = pyceles_rayleigh_phase_{kernel_suffix}(
                gamma[q], fabs(z[i] - z[i - step])
            );
            accumulator *= phase;
        }}
        while (pointer != i) {{
            const double distance = fabs(z[i] - z[pointer]);
            if (distance <= z_cut) break;
            const long long src_idx = pointer * stride + offset;
            const {accum_complex} entry = active && pointer == i - step
                ? phase : pyceles_rayleigh_phase_{kernel_suffix}(gamma[q], distance);
            accumulator += {load_source} * entry;
            pointer += step;
        }}
        const long long out_idx = i * stride + offset;
        {store_output}
    }}
}}
"""
    return kernel_name, source


@cache
def _scan_kernel(
    dtype_name: str,
    accumulation_dtype_name: str | None = None,
    indexed: bool = False,
) -> Any:
    cp, _ = import_cupy()
    name, source = _scan_kernel_source(dtype_name, accumulation_dtype_name, indexed)
    return cp.RawKernel(source, name)


def _launch_far_scan(
    *,
    source_amplitudes: Any,
    z: Any,
    gamma: Any,
    z_cut: float,
    upward: bool,
    q_indices: Any | None,
    output: Any,
    cupy: Any,
    accumulation_dtype: Any,
) -> None:
    """Write all modes or one disjoint precision group into the same output."""
    src = source_amplitudes
    n_particles, n_q, n_pol, n_rhs = (int(v) for v in src.shape)
    n_selected = n_q if q_indices is None else int(q_indices.size)
    if n_selected == 0:
        return
    source_dtype = np.dtype(src.dtype)
    accum_dtype = np.dtype(accumulation_dtype)
    kernel = _scan_kernel(source_dtype.name, accum_dtype.name, q_indices is not None)
    selection = (
        ()
        if q_indices is None
        else (cupy.ascontiguousarray(q_indices, dtype=cupy.int32), np.int64(n_selected))
    )
    lanes = n_selected * n_pol * n_rhs
    threads = 128
    blocks = (lanes + threads - 1) // threads
    kernel(
        (blocks,),
        (threads,),
        (
            src,
            cupy.asarray(z, dtype=cupy.float64),
            cupy.asarray(gamma, dtype=cupy.complex128),
            np.int64(n_particles),
            np.int64(n_q),
            np.int64(n_pol),
            np.int64(n_rhs),
            *selection,
            np.float64(z_cut),
            np.int32(1 if upward else 0),
            output,
        ),
    )


@cache
def _point_scan_kernel_source(dtype_name: str) -> tuple[str, str]:
    scalar, complex_type, suffix, sincos, exponential = _cuda_types(dtype_name)
    kernel_name = f"pyceles_rayleigh_point_scan_{suffix}"
    source = f"""
#include <cupy/complex.cuh>

__device__ inline {complex_type} pyceles_rayleigh_point_phase_{suffix}(
    const complex<double> gamma,
    const double distance)
{{
    const {scalar} scaled_distance = ({scalar})distance;
    const {scalar} gamma_real = ({scalar})gamma.real();
    const {scalar} gamma_imag = ({scalar})gamma.imag();
    if (gamma_real == ({scalar})0 && gamma_imag != ({scalar})0) {{
        return {complex_type}(
            {exponential}(-gamma_imag * scaled_distance),
            ({scalar})0
        );
    }}
    {scalar} sine;
    {scalar} cosine;
    {sincos}(gamma_real * scaled_distance, &sine, &cosine);
    if (gamma_imag == ({scalar})0) {{
        return {complex_type}(cosine, sine);
    }}
    const {scalar} decay = {exponential}(-gamma_imag * scaled_distance);
    return {complex_type}(decay * cosine, decay * sine);
}}

extern "C" __global__
void {kernel_name}(
    const {complex_type}* source,
    const double* source_z,
    const double* destination_z,
    const complex<double>* gamma,
    const long long n_sources,
    const long long n_destinations,
    const long long n_q,
    const long long n_pol,
    const long long n_rhs,
    const double z_cut,
    const int upward,
    {complex_type}* output)
{{
    const long long lane = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long n_lanes = n_q * n_pol * n_rhs;
    if (lane >= n_lanes) return;
    const long long rhs = lane % n_rhs;
    const long long temp = lane / n_rhs;
    const long long pol = temp % n_pol;
    const long long q = temp / n_pol;
    {complex_type} accumulator = {complex_type}(0.0, 0.0);
    if (upward != 0) {{
        long long pointer = 0;
        for (long long i = 0; i < n_destinations; ++i) {{
            if (i > 0) {{
                accumulator *= pyceles_rayleigh_point_phase_{suffix}(
                    gamma[q], destination_z[i] - destination_z[i - 1]
                );
            }}
            while (pointer < n_sources && destination_z[i] - source_z[pointer] > z_cut) {{
                const long long src_idx = (((pointer * n_q + q) * n_pol + pol) * n_rhs + rhs);
                accumulator += source[src_idx]
                    * pyceles_rayleigh_point_phase_{suffix}(
                        gamma[q], destination_z[i] - source_z[pointer]
                    );
                ++pointer;
            }}
            const long long out_idx = (((i * n_q + q) * n_pol + pol) * n_rhs + rhs);
            output[out_idx] = accumulator;
        }}
    }} else {{
        long long pointer = n_sources - 1;
        for (long long i = n_destinations - 1; i >= 0; --i) {{
            if (i + 1 < n_destinations) {{
                accumulator *= pyceles_rayleigh_point_phase_{suffix}(
                    gamma[q], destination_z[i + 1] - destination_z[i]
                );
            }}
            while (pointer >= 0 && source_z[pointer] - destination_z[i] > z_cut) {{
                const long long src_idx = (((pointer * n_q + q) * n_pol + pol) * n_rhs + rhs);
                accumulator += source[src_idx]
                    * pyceles_rayleigh_point_phase_{suffix}(
                        gamma[q], source_z[pointer] - destination_z[i]
                    );
                --pointer;
            }}
            const long long out_idx = (((i * n_q + q) * n_pol + pol) * n_rhs + rhs);
            output[out_idx] = accumulator;
        }}
    }}
}}
"""
    return kernel_name, source


@cache
def _point_scan_kernel(dtype_name: str) -> Any:
    cp, _ = import_cupy()
    name, source = _point_scan_kernel_source(dtype_name)
    return cp.RawKernel(source, name)


@cache
def _scatter_kernel_source(dtype_name: str) -> tuple[str, str]:
    scalar, complex_type, suffix, _, _ = _cuda_types(dtype_name)
    kernel_name = f"pyceles_rayleigh_scatter_{suffix}"
    source = f"""
#include <cupy/complex.cuh>
extern "C" __global__
void {kernel_name}(
    const long long n_pairs,
    const long long width,
    const int* destinations,
    const {complex_type}* values,
    {scalar}* output)
{{
    const long long flat = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long total = n_pairs * width;
    if (flat >= total) return;
    const long long pair = flat / width;
    const long long lane = flat - pair * width;
    const long long output_index = ((long long)destinations[pair] * width + lane) * 2;
    const {complex_type} value = values[flat];
    atomicAdd(output + output_index, ({scalar})value.real());
    atomicAdd(output + output_index + 1, ({scalar})value.imag());
}}
"""
    return kernel_name, source


@cache
def _scatter_kernel(dtype_name: str) -> Any:
    cp, _ = import_cupy()
    name, source = _scatter_kernel_source(dtype_name)
    return cp.RawKernel(source, name)


def scatter_add_complex(target: Any, indices: Any, values: Any, *, cupy: Any) -> None:
    """Accumulate complex rows at possibly repeated destination indices.

    CuPy ``add.at`` does not support complex targets on all supported CUDA
    stacks. One thread handles each scalar complex value and atomically adds
    its real and imaginary components to the flattened target.
    """
    dtype = np.dtype(target.dtype)
    if dtype not in {np.dtype(np.complex64), np.dtype(np.complex128)}:
        raise TypeError(f"Unsupported Rayleigh scatter dtype {dtype!r}.")
    output = cupy.asarray(target, dtype=dtype)
    if not bool(output.flags.c_contiguous):
        raise ValueError("Rayleigh scatter target must be C-contiguous.")
    destination = cupy.asarray(indices, dtype=cupy.int32).reshape(-1)
    contribution = cupy.ascontiguousarray(cupy.asarray(values, dtype=dtype))
    if int(contribution.shape[0]) != int(destination.size):
        raise ValueError("Rayleigh scatter indices and values have different pair counts.")
    width = int(np.prod(contribution.shape[1:], dtype=np.int64))
    contribution = contribution.reshape(int(destination.size), width)
    output = output.reshape(int(output.shape[0]), width)
    scalar_dtype = cupy.float32 if dtype == np.dtype(np.complex64) else cupy.float64
    output_scalar = output.view(scalar_dtype).reshape(-1)
    total = int(destination.size) * width
    if total == 0:
        return
    threads = 128
    blocks = (total + threads - 1) // threads
    kernel = _scatter_kernel(dtype.name)
    kernel(
        (blocks,),
        (threads,),
        (
            np.int64(destination.size),
            np.int64(width),
            destination,
            contribution,
            output_scalar,
        ),
    )


@cache
def _sparse_near_owned_kernel_source(
    dtype_name: str, adjoint: bool = False, rhs_tile_size: int = 1
) -> tuple[str, str]:
    """Pair the two CELES polarization rows and reuse coupling across RHSs.

    The CSR is the canonical ``sparse_translation_contraction`` output (or
    its transpose), not an arbitrary sparse matrix. In tau-major ordering,
    every structural channel has the form [[A, B], [B, A]]. One top-half
    row therefore determines both output polarizations. Structural storage
    remains in its original pair-major order, including for the adjoint.
    """
    _, complex_type, suffix, _, _ = _cuda_types(dtype_name)
    rhs_tile = int(rhs_tile_size)
    if rhs_tile not in (1, 2, 3, 4):
        raise ValueError("Rayleigh near RHS tile must be between one and four.")
    action = "adjoint" if adjoint else "forward"
    kernel_name = f"pyceles_rayleigh_sparse_near_owned_{action}_{suffix}_r{rhs_tile}"
    input_particle = "destinations[pair]" if adjoint else "sources[pair]"
    coupling = (
        f"pyceles_conj_{suffix}(structural[pair * n_structural + channel] * values[entry])"
        if adjoint
        else "structural[pair * n_structural + channel] * values[entry]"
    )
    source = f"""
#include <cupy/complex.cuh>

__device__ inline {complex_type} pyceles_conj_{suffix}(const {complex_type} value)
{{
    return {complex_type}(value.real(), -value.imag());
}}

extern "C" __global__
void {kernel_name}(
    const long long n_owners,
    const long long n_modes,
    const long long n_structural,
    const long long n_rhs,
    const int* owners,
    const long long* owner_ptr,
    const int* pair_order,
    const int* sources,
    const int* destinations,
    const {complex_type}* structural,
    const long long* row_ptr,
    const int* input_modes,
    const int* structural_channels,
    const {complex_type}* coefficients,
    const {complex_type}* values,
    {complex_type}* output)
{{
    const long long n_scalar = n_modes / 2;
    const long long n_rhs_tiles = (n_rhs + {rhs_tile} - 1) / {rhs_tile};
    const long long flat = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long total = n_owners * n_scalar * n_rhs_tiles;
    if (flat >= total) return;
    const long long rhs_base = (flat % n_rhs_tiles) * {rhs_tile};
    const long long mode_lane = flat / n_rhs_tiles;
    const long long output_mode = mode_lane % n_scalar;
    const long long owner = (long long)owners[mode_lane / n_scalar];
    {complex_type} acc_m[{rhs_tile}];
    {complex_type} acc_n[{rhs_tile}];
    #pragma unroll
    for (int rr = 0; rr < {rhs_tile}; ++rr) {{
        acc_m[rr] = {complex_type}(0, 0);
        acc_n[rr] = {complex_type}(0, 0);
    }}
    for (long long grouped = owner_ptr[owner]; grouped < owner_ptr[owner + 1]; ++grouped) {{
        const long long pair = (long long)pair_order[grouped];
        const long long input_particle = (long long){input_particle};
        for (long long entry = row_ptr[output_mode]; entry < row_ptr[output_mode + 1]; ++entry) {{
            const long long input_mode = (long long)input_modes[entry];
            const long long other_mode = input_mode < n_scalar
                ? input_mode + n_scalar : input_mode - n_scalar;
            const long long channel = (long long)structural_channels[entry];
            const {complex_type} factor = {coupling};
            const long long first = (input_particle * n_modes + input_mode) * n_rhs;
            const long long other = (input_particle * n_modes + other_mode) * n_rhs;
            #pragma unroll
            for (int rr = 0; rr < {rhs_tile}; ++rr) {{
                const long long rhs = rhs_base + rr;
                if (rhs < n_rhs) {{
                    acc_m[rr] += factor * coefficients[first + rhs];
                    acc_n[rr] += factor * coefficients[other + rhs];
                }}
            }}
        }}
    }}
    const long long out_m = (owner * n_modes + output_mode) * n_rhs;
    const long long out_n = out_m + n_scalar * n_rhs;
    #pragma unroll
    for (int rr = 0; rr < {rhs_tile}; ++rr) {{
        const long long rhs = rhs_base + rr;
        if (rhs < n_rhs) {{
            output[out_m + rhs] += acc_m[rr];
            output[out_n + rhs] += acc_n[rr];
        }}
    }}
}}
"""
    return kernel_name, source


@cache
def _sparse_near_owned_kernel(
    dtype_name: str, adjoint: bool = False, rhs_tile_size: int = 1
) -> Any:
    cp, _ = import_cupy()
    name, source = _sparse_near_owned_kernel_source(dtype_name, adjoint, rhs_tile_size)
    return cp.RawKernel(source, name)


def _apply_sparse_near_owned_cupy(
    *,
    target: Any,
    structural: Any,
    coefficients: Any,
    sources: Any,
    destinations: Any,
    owner_ptr: Any,
    pair_order: Any,
    owners: Any,
    row_ptr: Any,
    input_modes: Any,
    structural_channels: Any,
    values: Any,
    cupy: Any,
    adjoint: bool,
) -> None:
    """Apply canonical polarized CSR with one writer per output entry."""

    dtype = np.dtype(target.dtype)
    if dtype not in {np.dtype(np.complex64), np.dtype(np.complex128)}:
        raise TypeError(f"Unsupported Rayleigh sparse-near dtype {dtype!r}.")
    output = cupy.asarray(target, dtype=dtype)
    if not output.flags.c_contiguous:
        raise ValueError("Sparse Rayleigh target must be C-contiguous; it is updated in place.")
    structure = cupy.ascontiguousarray(cupy.asarray(structural, dtype=dtype))
    coeff = cupy.ascontiguousarray(cupy.asarray(coefficients, dtype=dtype))
    source = cupy.ascontiguousarray(sources, dtype=cupy.int32).reshape(-1)
    destination = cupy.ascontiguousarray(destinations, dtype=cupy.int32).reshape(-1)
    pointers = cupy.ascontiguousarray(row_ptr, dtype=cupy.int64).reshape(-1)
    in_modes = cupy.ascontiguousarray(input_modes, dtype=cupy.int32).reshape(-1)
    channels = cupy.ascontiguousarray(structural_channels, dtype=cupy.int32).reshape(-1)
    factors = cupy.ascontiguousarray(values, dtype=dtype).reshape(-1)
    owner_pointers = cupy.ascontiguousarray(owner_ptr, dtype=cupy.int64).reshape(-1)
    grouped_pairs = cupy.ascontiguousarray(pair_order, dtype=cupy.int32).reshape(-1)
    owner_indices = cupy.ascontiguousarray(owners, dtype=cupy.int32).reshape(-1)
    if output.ndim != 3 or coeff.ndim != 3 or structure.ndim != 2:
        raise ValueError("Sparse Rayleigh near inputs must have ranks 3, 3, and 2.")
    if output.shape != coeff.shape:
        raise ValueError("Sparse Rayleigh target and coefficient blocks must have equal shapes.")
    if source.size != destination.size or source.size != structure.shape[0]:
        raise ValueError("Sparse Rayleigh pair arrays must have equal lengths.")
    if owner_pointers.size != output.shape[0] + 1:
        raise ValueError("Sparse Rayleigh owner pointers must cover every particle.")
    if grouped_pairs.size != source.size:
        raise ValueError("Sparse Rayleigh grouped pair indices have the wrong length.")
    if not (in_modes.size == channels.size == factors.size):
        raise ValueError("Sparse Rayleigh contraction arrays must have equal lengths.")
    n_modes = int(output.shape[1])
    n_rhs = int(output.shape[2])
    if n_modes % 2:
        raise ValueError("Sparse Rayleigh near coupling requires both CELES polarizations.")
    if pointers.size != n_modes + 1:
        raise ValueError("Sparse Rayleigh row pointers must cover every output mode.")
    n_owners = int(owner_indices.size)
    if n_owners == 0 or n_modes == 0 or n_rhs == 0:
        return
    rhs_tile = min(4, n_rhs)
    rhs_tiles = (n_rhs + rhs_tile - 1) // rhs_tile
    total = n_owners * (n_modes // 2) * rhs_tiles
    threads = 128
    blocks = (total + threads - 1) // threads
    _sparse_near_owned_kernel(dtype.name, adjoint, rhs_tile)(
        (blocks,),
        (threads,),
        (
            np.int64(n_owners),
            np.int64(n_modes),
            np.int64(structure.shape[1]),
            np.int64(n_rhs),
            owner_indices,
            owner_pointers,
            grouped_pairs,
            source,
            destination,
            structure,
            pointers,
            in_modes,
            channels,
            coeff,
            factors,
            output,
        ),
    )


def apply_sparse_near_coupling_cupy(
    *,
    target: Any,
    structural: Any,
    coefficients: Any,
    sources: Any,
    destinations: Any,
    row_ptr: Any,
    input_modes: Any,
    structural_channels: Any,
    values: Any,
    cupy: Any,
    owner_ptr: Any,
    pair_order: Any,
    owners: Any,
) -> None:
    """Add exact-near coupling with one writer per output entry.

    Mode CSR must come from ``sparse_translation_contraction`` in canonical
    tau-major CELES ordering: the two polarization blocks are paired, not
    independent sparse matrices. The prepared topology supplies unique
    destination owners and a stable partition of the pair indices. Neither
    inputs nor the structural cache are modified. The target must be
    contiguous and disjoint from them.
    """
    _apply_sparse_near_owned_cupy(
        target=target,
        structural=structural,
        coefficients=coefficients,
        sources=sources,
        destinations=destinations,
        owner_ptr=owner_ptr,
        pair_order=pair_order,
        owners=owners,
        row_ptr=row_ptr,
        input_modes=input_modes,
        structural_channels=structural_channels,
        values=values,
        cupy=cupy,
        adjoint=False,
    )


def apply_sparse_near_adjoint_cupy(
    *,
    target: Any,
    structural: Any,
    coefficients: Any,
    input_particles: Any,
    output_particles: Any,
    row_ptr: Any,
    input_modes: Any,
    structural_channels: Any,
    values: Any,
    cupy: Any,
    owner_ptr: Any,
    pair_order: Any,
    owners: Any,
) -> None:
    """Add W^H from forward structural storage and transposed mode CSR.

    Owners group the original sources, independently of forward ownership.
    ``transpose_sparse_translation_contraction`` preserves forward values;
    their product with the forward structural sums is conjugated on device.
    The same contiguous, disjoint target contract as the forward path holds.
    """
    _apply_sparse_near_owned_cupy(
        target=target,
        structural=structural,
        coefficients=coefficients,
        sources=output_particles,
        destinations=input_particles,
        owner_ptr=owner_ptr,
        pair_order=pair_order,
        owners=owners,
        row_ptr=row_ptr,
        input_modes=input_modes,
        structural_channels=structural_channels,
        values=values,
        cupy=cupy,
        adjoint=True,
    )


def scan_far_cupy(
    *,
    source_amplitudes: Any,
    z: Any,
    gamma: Any,
    z_cut: float,
    upward: bool,
    cupy: Any,
    accumulation_dtype: Any | None = None,
    mode_partition: tuple[Any, Any] | None = None,
) -> Any:
    """Apply the stable delayed-entry scan on the device.

    ``accumulation_dtype`` normally follows the source dtype.  The one
    supported mixed mode, complex64 storage with a complex128 recursive
    state, is intentionally narrow: it improves only the long serial scan
    without widening Rayleigh tables, GEMMs, or output storage.
    A mode partition must cover all local mode indices exactly once, with
    storage-precision indices first and accumulation-precision indices second.
    The caller constructs and validates these index lists on the host before
    upload; only their shapes and total size are checked here to avoid a device
    synchronization on every application.
    """
    src = cupy.ascontiguousarray(source_amplitudes)
    if int(src.ndim) != 4:
        raise ValueError("`source_amplitudes` must have shape (N, Nq, 2, nrhs).")
    source_dtype = np.dtype(src.dtype)
    if source_dtype not in {np.dtype(np.complex64), np.dtype(np.complex128)}:
        raise TypeError(f"Unsupported Rayleigh scan dtype {source_dtype!r}.")
    accum_dtype = source_dtype if accumulation_dtype is None else np.dtype(accumulation_dtype)
    if accum_dtype not in {np.dtype(np.complex64), np.dtype(np.complex128)}:
        raise TypeError(f"Unsupported Rayleigh scan accumulation dtype {accum_dtype!r}.")
    if accum_dtype.itemsize < source_dtype.itemsize:
        raise ValueError(
            "Rayleigh scan accumulation dtype cannot be narrower than source storage "
            f"({source_dtype.name}); got {accum_dtype.name}."
        )
    out = cupy.empty_like(src)
    if not src.size:
        return out
    if mode_partition is not None and (
        len(mode_partition) != 2
        or any(group.ndim != 1 for group in mode_partition)
        or sum(group.size for group in mode_partition) != src.shape[1]
    ):
        raise ValueError("Rayleigh mode partition must contain two lists covering the chunk.")
    # A mixed chunk has two disjoint index lists in local mode coordinates.
    # Pack the source once and evaluate each serial recurrence exactly once.
    groups = (
        ((None, accum_dtype),)
        if mode_partition is None
        else ((mode_partition[0], source_dtype), (mode_partition[1], accum_dtype))
    )
    for indices, precision in groups:
        _launch_far_scan(
            source_amplitudes=src,
            z=z,
            gamma=gamma,
            z_cut=z_cut,
            upward=upward,
            q_indices=indices,
            output=out,
            cupy=cupy,
            accumulation_dtype=precision,
        )
    return out


def scan_far_to_points_cupy(
    *,
    source_amplitudes: Any,
    source_z: Any,
    destination_z: Any,
    gamma: Any,
    z_cut: float,
    upward: bool,
    cupy: Any,
) -> Any:
    """Apply the stable delayed-entry scan to a distinct destination z grid."""
    src = cupy.ascontiguousarray(source_amplitudes)
    if int(src.ndim) != 4:
        raise ValueError("`source_amplitudes` must have shape (N, Nq, 2, nrhs).")
    n_sources, n_q, n_pol, n_rhs = (int(v) for v in src.shape)
    destination = cupy.ascontiguousarray(
        cupy.asarray(destination_z, dtype=cupy.float64).reshape(-1)
    )
    out = cupy.empty((int(destination.size), n_q, n_pol, n_rhs), dtype=src.dtype)
    if n_sources == 0 or int(destination.size) == 0:
        out.fill(0)
        return out
    kernel = _point_scan_kernel(np.dtype(src.dtype).name)
    source_z_cp = cupy.ascontiguousarray(cupy.asarray(source_z, dtype=cupy.float64).reshape(-1))
    gamma_cp = cupy.ascontiguousarray(cupy.asarray(gamma, dtype=cupy.complex128).reshape(-1))
    lanes = n_q * n_pol * n_rhs
    threads = 128
    blocks = (lanes + threads - 1) // threads
    kernel(
        (blocks,),
        (threads,),
        (
            src,
            source_z_cp,
            destination,
            gamma_cp,
            np.int64(n_sources),
            np.int64(destination.size),
            np.int64(n_q),
            np.int64(n_pol),
            np.int64(n_rhs),
            np.float64(z_cut),
            np.int32(1 if upward else 0),
            out,
        ),
    )
    return out


def apply_rayleigh_far_to_points_cupy(
    plan: RayleighPlan,
    coeffs: Any,
    points: Any,
    *,
    cupy: Any,
    receiving_lmax: int = 1,
) -> Any:
    """Return far-source regular coefficients at an independent receiving order.

    Complete Cartesian ``XY x Z`` point sets use a compact path: the delayed
    Rayleigh scan is evaluated only on unique z coordinates, lateral phases
    only on unique xy coordinates, and the two are recombined with GEMM.
    Arbitrary point clouds retain the original point-wise implementation.
    """
    if receiving_lmax < 1:
        raise ValueError("receiving_lmax must be positive")
    output_modes = n_modes(receiving_lmax)
    coeff_raw = cupy.asarray(coeffs)
    squeezed = int(coeff_raw.ndim) == 2
    if squeezed:
        coeff_arr = coeff_raw[:, :, None]
    elif int(coeff_raw.ndim) == 3:
        coeff_arr = coeff_raw
    else:
        raise ValueError("Rayleigh coefficients must have shape (N, Nm) or (N, Nm, nrhs).")
    if int(coeff_arr.shape[0]) != int(plan.sort_order.size):
        raise ValueError("Rayleigh coefficient particle count does not match the plan.")
    if int(coeff_arr.shape[1]) != int(plan.source_tables.shape[-1]):
        raise ValueError("Rayleigh coefficient mode count does not match the plan.")

    pts_np = np.asarray(points, dtype=float).reshape(-1, 3)
    n_points = int(pts_np.shape[0])
    n_rhs = int(coeff_arr.shape[2])
    dtype = np.dtype(plan.source_tables.dtype)
    if n_points == 0:
        empty = cupy.zeros((0, output_modes, n_rhs), dtype=dtype)
        return empty[:, :, 0] if squeezed else empty

    reciprocal = cupy.asarray(plan.reciprocal_xy, dtype=cupy.float64)
    source_order = cupy.asarray(plan.sort_order, dtype=cupy.int64)
    coeff_sorted = cupy.asarray(coeff_arr[source_order], dtype=dtype)
    source_phase_all = cupy.asarray(plan.sorted_xy_phase, dtype=dtype)
    source_tables = cupy.asarray(plan.source_tables, dtype=dtype)
    gamma_all = cupy.asarray(plan.gamma, dtype=cupy.complex128)
    weights = cupy.asarray(plan.weights, dtype=dtype)
    source_z = cupy.asarray(plan.sorted_z, dtype=cupy.float64)
    # Receiver tables are independent of point batches and reciprocal chunks.
    destination_tables = cupy.ascontiguousarray(
        cupy.asarray(_rayleigh_destination_tables(plan, receiving_lmax), dtype=dtype)
    )

    layout = _cartesian_xy_z_layout(pts_np)
    if layout is not None:
        xy_unique, z_unique, xy_inverse, z_inverse = layout
        n_xy = int(xy_unique.shape[0])
        n_z = int(z_unique.size)
        xy_cp = cupy.asarray(xy_unique, dtype=cupy.float64)
        z_cp = cupy.asarray(z_unique, dtype=cupy.float64)
        y_grid = cupy.zeros((n_z, n_xy, output_modes, n_rhs), dtype=dtype)
        # Account for both the two-polarization scan and the receiving modes.
        chunk = resolve_rayleigh_mode_chunk_size(
            n_modes_reciprocal=plan.n_modes_reciprocal,
            n_particles=int(coeff_arr.shape[0]),
            n_destinations=max(1, (1 + (output_modes + 1) // 2) * n_z),
            n_phase_rows=n_xy,
            n_rhs=n_rhs,
            dtype=dtype,
        )
        for start in range(0, plan.n_modes_reciprocal, chunk):
            stop = min(plan.n_modes_reciprocal, start + chunk)
            q_count = int(stop - start)
            source_phase = source_phase_all[:, start:stop]
            destination_phase = cupy.exp(1j * (xy_cp @ reciprocal[start:stop].T)).astype(
                dtype, copy=False
            )
            gamma = gamma_all[start:stop]
            weight = weights[start:stop]
            for direction, upward in ((0, True), (1, False)):
                source = cupy.einsum(
                    "qpm,amr->aqpr",
                    source_tables[direction, start:stop],
                    coeff_sorted,
                    optimize=True,
                )
                source *= cupy.conjugate(source_phase)[:, :, None, None]
                incoming = scan_far_to_points_cupy(
                    source_amplitudes=source,
                    source_z=source_z,
                    destination_z=z_cp,
                    gamma=gamma,
                    z_cut=float(plan.z_cut),
                    upward=upward,
                    cupy=cupy,
                )
                destination = destination_tables[direction, start:stop]
                projected = cupy.einsum(
                    "qpm,zqpr->zqmr",
                    destination,
                    incoming,
                    optimize=True,
                )
                projected *= weight[None, :, None, None]
                projected_rows = cupy.ascontiguousarray(projected.transpose(0, 2, 3, 1)).reshape(
                    n_z * output_modes * n_rhs, q_count
                )
                contribution = projected_rows @ destination_phase.T
                y_grid += contribution.reshape(n_z, output_modes, n_rhs, n_xy).transpose(0, 3, 1, 2)
                del source, incoming, projected, projected_rows, contribution
        z_inverse_cp = cupy.asarray(z_inverse, dtype=cupy.int64)
        xy_inverse_cp = cupy.asarray(xy_inverse, dtype=cupy.int64)
        y = y_grid[z_inverse_cp, xy_inverse_cp]
        return y[:, :, 0] if squeezed else y

    destination_order = np.argsort(pts_np[:, 2], kind="stable").astype(np.int64, copy=False)
    destination_inverse = np.empty_like(destination_order)
    destination_inverse[destination_order] = np.arange(n_points, dtype=np.int64)
    pts_sorted = cupy.asarray(pts_np[destination_order], dtype=cupy.float64)
    y_sorted = cupy.zeros((n_points, output_modes, n_rhs), dtype=dtype)
    chunk = resolve_rayleigh_mode_chunk_size(
        n_modes_reciprocal=plan.n_modes_reciprocal,
        n_particles=int(coeff_arr.shape[0]),
        n_destinations=n_points,
        n_phase_rows=n_points,
        n_rhs=n_rhs,
        dtype=dtype,
    )
    for start in range(0, plan.n_modes_reciprocal, chunk):
        stop = min(plan.n_modes_reciprocal, start + chunk)
        source_phase = source_phase_all[:, start:stop]
        destination_phase = cupy.exp(1j * (pts_sorted[:, :2] @ reciprocal[start:stop].T)).astype(
            dtype, copy=False
        )
        gamma = gamma_all[start:stop]
        for direction, upward in ((0, True), (1, False)):
            source = cupy.einsum(
                "qpm,amr->aqpr",
                source_tables[direction, start:stop],
                coeff_sorted,
                optimize=True,
            )
            source *= cupy.conjugate(source_phase)[:, :, None, None]
            incoming = scan_far_to_points_cupy(
                source_amplitudes=source,
                source_z=source_z,
                destination_z=pts_sorted[:, 2],
                gamma=gamma,
                z_cut=float(plan.z_cut),
                upward=upward,
                cupy=cupy,
            )
            destination = destination_tables[direction, start:stop]
            y_sorted += cupy.einsum(
                "qpm,dqpr,dq,q->dmr",
                destination,
                incoming,
                destination_phase,
                weights[start:stop],
                optimize=True,
            )
            del source, incoming
    destination_inverse_cp = cupy.asarray(destination_inverse, dtype=cupy.int64)
    y = y_sorted[destination_inverse_cp]
    return y[:, :, 0] if squeezed else y


__all__ = [
    "apply_rayleigh_far_to_points_cupy",
    "apply_sparse_near_adjoint_cupy",
    "apply_sparse_near_coupling_cupy",
    "scan_far_cupy",
    "scan_far_to_points_cupy",
    "scatter_add_complex",
]
