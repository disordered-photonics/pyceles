from __future__ import annotations

import numpy as np

from pyceles.core.angular import (
    bounded_angular_nodes,
    periodic_azimuthal_weights,
    trapezoidal_weights,
)


def solid_angle_weights(
    alpha: np.ndarray, beta: np.ndarray, direction: str | None = None
) -> tuple[np.ndarray, slice, np.ndarray]:
    """Return azimuth weights, the sampled polar slice and its sin-weighted rule."""
    beta = bounded_angular_nodes(beta, upper=np.pi, name="beta")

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
