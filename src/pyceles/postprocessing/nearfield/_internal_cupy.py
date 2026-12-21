"""Pair-owned regular SVWF contraction for homogeneous sphere interiors."""

from functools import cache
from typing import Any

import numpy as np

from pyceles._optional import asnumpy, import_cupy
from pyceles.core.indexing import n_scalar
from pyceles.core.svwf import iter_regular_radial_factors

from ._svwf_cupy import svwf_contraction_source


@cache
def _regular_kernel(lmax: int, compute: str, accum: str) -> Any:
    cp, _ = import_cupy()
    real = "float" if compute == "complex64" else "double"
    wide = "float" if accum == "complex64" else "double"
    return cp.ElementwiseKernel(
        "float64 dx, float64 dy, float64 dz, float64 r, int32 source_idx, "
        "int64 n_sources, int64 n_pairs, raw C coeffs, raw C samples, C material",
        ", ".join(f"{accum} {name}" for name in ("ex", "ey", "ez", "hx", "hy", "hz")),
        f"""
        using REAL = {real};
        using ACC_REAL = {wide};
        using ACC_COMPLEX = complex<ACC_REAL>;
        constexpr bool magnetic = true;
        const long long pair = i;
        // The regular l=1 limits are independent of the frame at the centre.
        const double rho = hypot(dx, dy);
        const REAL ct = r ? dz / r : 1;
        const REAL st = r ? rho / r : 0;
        const REAL cos_phi = rho ? dx / rho : 1;
        const REAL sin_phi = rho ? dy / rho : 0;
        const REAL erx = st * cos_phi, ery = st * sin_phi, erz = ct;
        const REAL etx = ct * cos_phi, ety = ct * sin_phi, etz = -st;
        const REAL epx = -sin_phi, epy = cos_phi;
        ex = ey = ez = hx = hy = hz = ACC_COMPLEX(0, 0);
        {svwf_contraction_source(lmax, regular=True)}
        const ACC_COMPLEX factor(material.imag(), -material.real());
        hx *= factor;
        hy *= factor;
        hz *= factor;
        """,
        f"pyceles_regular_field_l{lmax}_{compute}_{accum}",
    )


def homogeneous_pair_fields(
    displacement: np.ndarray,
    radii: np.ndarray,
    kr: np.ndarray,
    *,
    lmax: int,
    spheres: np.ndarray,
    groups: np.ndarray,
    indices: np.ndarray,
    coeffs: np.ndarray,
    ratio_m: np.ndarray,
    ratio_n: np.ndarray,
    accum_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack only visited spheres and evaluate one regular expansion per pair."""
    cp, _ = import_cupy()
    compute_dtype = coeffs.dtype
    ids, first, inverse = np.unique(spheres, return_index=True, return_inverse=True)
    # Material ratios depend on degree, not on signed order or query point.
    scaled = coeffs[ids].reshape(len(ids), 2, n_scalar(lmax))
    active_groups = groups[first]
    for l in range(1, lmax + 1):
        modes = slice(n_scalar(l - 1), n_scalar(l))
        scaled[:, 0, modes] *= ratio_m[active_groups, l, None]
        scaled[:, 1, modes] *= ratio_n[active_groups, l, None]

    samples = np.empty((lmax, 3, len(kr)), dtype=compute_dtype)
    for row, factors in enumerate(iter_regular_radial_factors(lmax, kr, dtype=compute_dtype)):
        samples[row] = factors

    kernel = _regular_kernel(lmax, compute_dtype.name, accum_dtype.name)
    # Six contiguous component rows are kernel outputs. Avoid allocating a
    # second full device field array just to stack them before the host copy.
    fields = cp.empty((6, len(kr)), dtype=accum_dtype)
    kernel(
        *cp.asarray(displacement.T, dtype=cp.float64),
        cp.asarray(radii, dtype=cp.float64),
        cp.asarray(inverse, dtype=cp.int32),
        np.int64(len(ids)),
        np.int64(len(kr)),
        cp.asarray(scaled.reshape(len(ids), -1).T, order="C"),
        cp.asarray(samples),
        cp.asarray(indices, dtype=compute_dtype),
        *fields,
    )
    result = asnumpy(fields).T
    return result[:, :3], result[:, 3:]
