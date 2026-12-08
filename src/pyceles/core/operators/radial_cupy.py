"""Host preparation for the linear outgoing-radial lookups in CuPy kernels."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from pyceles.core.translation import RadialLUT


def require_linear_radial_lut(radial_lut: RadialLUT) -> None:
    """Reject a host policy that the device kernels do not implement."""
    if radial_lut.interpolation != "linear":
        raise ValueError("CuPy coupling requires linear radial-table interpolation.")


def pack_linear_radial_lut(
    radial_lut: RadialLUT,
    *,
    lmax: int,
    real_dtype: npt.DTypeLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack split outgoing samples with the radial stride required by a kernel.

    Kernels index radius-major rows containing exactly ``2*lmax + 1`` degrees.
    A higher-degree source table must not change that stride. The caller owns
    the physical query interval and its radial storage/finite-prefix policy.
    This layout conversion does not replace that policy with clipped samples.
    """
    require_linear_radial_lut(radial_lut)
    dtype = np.dtype(real_dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("CuPy radial packing requires float32 or float64 components.")
    n_orders = 2 * int(lmax) + 1
    values = np.asarray(radial_lut.h)
    if values.shape[0] < n_orders:
        raise ValueError(
            "CuPy radial table must cover the requested order "
            f"lmax={int(lmax)} (need {n_orders} radial degrees, got {values.shape[0]})."
        )
    samples = values[:n_orders].T
    # Convert while making each contiguous component, then flatten by view.
    # Flattening the transposed view first creates an extra staging copy;
    # converting a complex table first needlessly stages both components.
    return (
        np.ascontiguousarray(samples.real, dtype=dtype).reshape(-1),
        np.ascontiguousarray(samples.imag, dtype=dtype).reshape(-1),
    )
