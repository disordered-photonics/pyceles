from __future__ import annotations

import numpy as np

from pyceles.core.angular import periodic_azimuthal_weights, trapezoidal_weights


def solid_angle_weights(
    alpha: np.ndarray, beta: np.ndarray, direction: str | None = None
) -> tuple[np.ndarray, slice, np.ndarray]:
    """Return azimuth weights, the sampled polar slice and its sin-weighted rule."""
    if not np.all(np.isfinite(beta)) or np.any(np.diff(beta) <= 0):
        raise ValueError("Polar angles must be finite and strictly increasing.")
    if beta.size and (beta[0] < -1e-12 or beta[-1] > np.pi + 1e-12):
        raise ValueError("Polar angles must lie within [0, pi].")

    equator = np.pi / 2
    if direction is None:
        selection = slice(None)
    elif direction == "forward":
        selection = slice(None, int(np.searchsorted(beta, equator)) + 1)
    elif direction == "backward":
        start = int(np.searchsorted(beta, equator, side="right")) - 1
        selection = slice(max(0, start), None)
    else:
        raise ValueError("direction must be 'forward' or 'backward'")

    nodes = beta[selection]
    if direction is not None and nodes.size and nodes[0] < equator < nodes[-1]:
        # Clip the crossing trapezoid and distribute the equator's weight
        # to its two bracketing samples by linear interpolation of density.
        end, inner = (-1, -2) if direction == "forward" else (0, 1)
        clipped = nodes.copy()
        clipped[end] = equator
        weights = trapezoidal_weights(clipped)
        fraction = (equator - nodes[inner]) / (nodes[end] - nodes[inner])
        weights[inner] += weights[end] * (1 - fraction)
        weights[end] *= fraction
    else:
        weights = trapezoidal_weights(nodes)
    return periodic_azimuthal_weights(alpha), selection, weights * np.sin(nodes)


__all__ = ["solid_angle_weights"]
