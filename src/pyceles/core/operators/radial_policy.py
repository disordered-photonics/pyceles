"""Setup-time physical query contracts for native radial lookups."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyceles.core.translation import RadialLUT


@dataclass(frozen=True)
class NativeRadialInterval:
    """Conservative physical interval for the native real-precision lookup."""

    lower: float
    upper: float
    dtype: np.dtype

    @classmethod
    def from_lut(cls, lut: RadialLUT) -> NativeRadialInterval:
        """Enclose native radius/index rounding without emulating CUDA.

        Kernels narrow displacements (not absolute positions), form a squared
        norm, take a square root and multiply by the rounded inverse step.
        Keep these operations in a conservative normal range and allow for
        fused or unfused arithmetic. Guard padding and upper-end clamping
        tolerate one adjacent index interval of rounding at physical endpoints.
        This does not authorize physical queries into the padded prefix.
        """
        real = np.empty((), dtype=lut.dtype).real.dtype
        info = np.finfo(real)
        if not float(info.tiny) <= lut._inv_dr <= float(info.max):
            raise ValueError("Native radial inverse spacing is outside the native normal range.")
        inverse = float(real.type(lut._inv_dr))
        margin = 16 * float(info.eps)
        first = int(lut._first_hankel_indices.max())
        lower = max(
            lut.minimum_hankel_radius,
            2 * np.sqrt(float(info.tiny)),
            (first - 1) / (inverse * (1 - margin)),
        )
        upper = min(
            float(lut.r_grid[-1]),
            np.sqrt(float(info.max)) / 2,
            min(lut._last_index + 1, np.iinfo(np.int32).max - 1) / (inverse * (1 + margin)),
        )
        return cls(float(lower), float(upper), lut.dtype)

    def contains(self, lower: float, upper: float) -> bool:
        return self.lower <= lower <= upper <= self.upper

    def validate(self, lower: float, upper: float, *, context: str = "Native") -> None:
        if not self.contains(lower, upper):
            raise ValueError(
                f"{context} radial query interval [{lower:.9g}, {upper:.9g}] "
                f"is outside the safely representable {self.dtype} lookup interval "
                f"[{self.lower:.9g}, {self.upper:.9g}] "
                "(including native index rounding). Choose a radial grid and "
                "compute precision that safely cover the queried radii."
            )
