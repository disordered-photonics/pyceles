"""Host preparation for the linear outgoing-radial lookups in CuPy kernels."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from pyceles.core.translation import RadialLUT


def require_linear_radial_lut(radial_lut: RadialLUT) -> None:
    """Reject a host policy that the device kernels do not implement."""
    if radial_lut.interpolation != "linear":
        raise ValueError("CuPy coupling requires linear radial-table interpolation.")


def validate_packed_radial_layout(
    re: np.ndarray,
    im: np.ndarray,
    *,
    max_degree: int,
    real_dtype: npt.DTypeLike,
    inv_dr: float,
    last_index: int,
) -> None:
    """Check the radius-major native indexing and finite component contract."""
    dtype = np.dtype(real_dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("CuPy radial packing requires float32 or float64 components.")
    if not isinstance(last_index, (int, np.integer)) or last_index < 1:
        raise ValueError("Near radial last index must be a positive integer.")
    count = (int(last_index) + 1) * (max_degree + 1)
    if max_degree < 0 or count > int(np.iinfo(np.int32).max) + 1:
        raise ValueError("Near radial table does not fit native int32 indexing.")
    for component in (re, im):
        if np.shape(component) != (count,):
            raise ValueError(
                "Near radial components must match the packed radial stride and endpoint."
            )
        if np.asarray(component).dtype != dtype or not np.all(np.isfinite(component)):
            raise ValueError("Near radial components must be finite in the native real dtype.")
    info = np.finfo(dtype)
    if not (np.isfinite(inv_dr) and 0 < inv_dr <= float(info.max)):
        raise ValueError("Near radial inverse spacing must be positive and representable.")
    with np.errstate(under="ignore"):
        stored_inv_dr = float(np.asarray(inv_dr, dtype=dtype))
    if stored_inv_dr == 0:
        raise ValueError("Near radial inverse spacing underflows the native real dtype.")
    if inv_dr < float(info.tiny):
        raise ValueError("Near radial inverse spacing is outside the native normal range.")


def pack_linear_radial_lut(
    radial_lut: RadialLUT,
    *,
    max_degree: int,
    real_dtype: npt.DTypeLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack split outgoing samples with the radial stride required by a kernel.

    Kernels index radius-major rows containing exactly ``max_degree + 1`` degrees.
    A higher-degree source table must not change that stride. The caller owns
    the physical query interval and must supply a guarded table in the
    requested native precision. Packing never narrows unguarded samples.
    """
    require_linear_radial_lut(radial_lut)
    dtype = np.dtype(real_dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("CuPy radial packing requires float32 or float64 components.")
    n_orders = int(max_degree) + 1
    values = np.asarray(radial_lut.h)
    if values.ndim != 2 or values.shape[1] != radial_lut._last_index + 1:
        raise ValueError("Radial samples must match the degree-by-radius layout.")
    if values.shape[0] < n_orders:
        raise ValueError(
            "CuPy radial table must cover the requested degree "
            f"{max_degree} (need {n_orders} samples per radius, got {values.shape[0]})."
        )
    if (
        values.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128))
        or values.real.dtype != dtype
    ):
        raise ValueError(
            "Prepare guarded radial storage in the requested native precision before packing."
        )
    samples = values[:n_orders].T
    re = np.ascontiguousarray(samples.real).reshape(-1)
    im = np.ascontiguousarray(samples.imag).reshape(-1)
    validate_packed_radial_layout(
        re,
        im,
        max_degree=max_degree,
        real_dtype=dtype,
        inv_dr=radial_lut._inv_dr,
        last_index=radial_lut._last_index,
    )
    return re, im
