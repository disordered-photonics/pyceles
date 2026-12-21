"""Pair-owned SVWF contraction for homogeneous and layered sphere interiors."""

from functools import cache
from typing import Any

import numpy as np

from pyceles._optional import asnumpy, import_cupy
from pyceles.core.indexing import n_scalar
from pyceles.core.svwf import iter_regular_radial_factors

from ._svwf_cupy import svwf_contraction_source


@cache
def _interior_kernel(lmax: int, compute: str, accum: str, layered: bool) -> Any:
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
        {svwf_contraction_source(lmax, basis="layered" if layered else "regular")}
        const ACC_COMPLEX factor(material.imag(), -material.real());
        hx *= factor;
        hy *= factor;
        hz *= factor;
        """,
        f"pyceles_interior_field_l{lmax}_{compute}_{accum}_{int(layered)}",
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

    return interior_pair_fields(
        displacement, radii, indices, inverse, scaled, samples[None], accum_dtype
    )


def interior_pair_fields(
    displacement: np.ndarray,
    radii: np.ndarray,
    indices: np.ndarray,
    inverse: np.ndarray,
    coeffs: np.ndarray,
    samples: np.ndarray,
    accum_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Contract one shared or two polarization-specific (degree, factor, pair) tables."""
    cp, _ = import_cupy()
    families, lmax, _, pairs = samples.shape
    compute_dtype = coeffs.dtype
    kernel = _interior_kernel(lmax, compute_dtype.name, accum_dtype.name, families == 2)
    # Six contiguous component rows are kernel outputs. Avoid allocating a
    # second full device field array just to stack them before the host copy.
    fields = cp.empty((6, pairs), dtype=accum_dtype)
    kernel(
        *cp.asarray(displacement.T, dtype=cp.float64),
        cp.asarray(radii, dtype=cp.float64),
        cp.asarray(inverse, dtype=cp.int32),
        np.int64(len(coeffs)),
        np.int64(pairs),
        cp.asarray(coeffs.reshape(len(coeffs), 2 * n_scalar(lmax)).T, order="C"),
        cp.asarray(samples),
        cp.asarray(indices, dtype=compute_dtype),
        *fields,
    )
    result = asnumpy(fields).T
    return result[:, :3], result[:, 3:]
