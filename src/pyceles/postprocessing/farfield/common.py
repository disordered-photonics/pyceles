from __future__ import annotations

import numpy as np

from pyceles.core.angular import periodic_azimuthal_weights


def integrate_periodic_alpha(values: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Integrate azimuthal samples while enforcing 2*pi periodic closure."""
    return np.asarray(np.einsum("i,i...->...", periodic_azimuthal_weights(alpha), values))


__all__ = ["integrate_periodic_alpha"]
