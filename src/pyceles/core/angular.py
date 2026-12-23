"""Canonical angular-quadrature and beam-frame helpers.

This module centralizes utilities shared by source projection and near-field
integration so that numerical-policy fixes apply consistently across code paths.
"""

from __future__ import annotations

import numpy as np


def uniform_polar_grid(n: int) -> np.ndarray:
    """Return a uniform polar-angle grid on [0, pi] with endpoint included."""
    n_i = int(n)
    if n_i < 2:
        raise ValueError(f"`n` must be >= 2 for polar grid. Got {n!r}.")
    return np.linspace(0.0, np.pi, n_i, endpoint=True, dtype=float)


def uniform_periodic_azimuth_grid(n: int) -> np.ndarray:
    """Return a uniform periodic azimuth grid on [0, 2*pi) (endpoint excluded)."""
    n_i = int(n)
    if n_i < 2:
        raise ValueError(f"`n` must be >= 2 for azimuth grid. Got {n!r}.")
    return np.linspace(0.0, 2.0 * np.pi, n_i, endpoint=False, dtype=float)


def trapezoidal_weights(x: np.ndarray) -> np.ndarray:
    """Return 1D trapezoidal integration weights for sample locations `x`."""
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size < 2:
        return np.zeros_like(x)
    w = np.empty_like(x)
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    if x.size > 2:
        w[1:-1] = 0.5 * (x[2:] - x[:-2])
    return w


def gaussian_polar_quadrature(
    beta: np.ndarray, kw: float, amplitude: float, direction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sine, cosine and Gaussian weights before azimuthal contraction."""
    beta = np.asarray(beta, dtype=float).reshape(-1)
    sb, cb = np.sin(beta), np.cos(beta)
    scale = (kw / 2.0) ** 2
    # Weight the full grid before selecting the propagation hemisphere.
    weight = amplitude * scale * np.abs(cb) * sb * trapezoidal_weights(beta)
    weight *= np.exp(-scale * sb**2)
    active = (direction * cb > 0) & (weight != 0)
    return sb[active], cb[active], weight[active]


def is_uniform_periodic_azimuth(alpha: np.ndarray) -> bool:
    """Return True when azimuthal samples are uniform and span 2*pi periodically."""
    a = np.asarray(alpha, dtype=float).reshape(-1)
    if a.size < 3:
        return False
    d = np.diff(a)
    d0 = float(d[0])
    if not np.allclose(d, d0, rtol=1e-8, atol=1e-12):
        return False
    full_span = (a[-1] - a[0]) + d0
    return bool(np.isclose(full_span, 2.0 * np.pi, rtol=1e-7, atol=1e-10))


def periodic_azimuthal_weights(alpha: np.ndarray) -> np.ndarray:
    """Integrate a full azimuthal period, including the last-to-first interval."""
    alpha = np.asarray(alpha, dtype=float).reshape(-1)
    if alpha.size < 2:
        return np.zeros_like(alpha)
    span = alpha[-1] - alpha[0]
    if not np.all(np.isfinite(alpha)) or np.any(np.diff(alpha) <= 0):
        raise ValueError("Azimuths must be finite and strictly increasing.")
    if span > 2 * np.pi + 2e-12:
        raise ValueError("Azimuths must span at most one period.")
    weights = trapezoidal_weights(alpha)
    # A repeated endpoint already carries its own half-interval weight.
    weights[[0, -1]] += 0.5 * max(0.0, 2 * np.pi - span)
    return weights


def beam_axis_and_frame(
    polar_angle: float, azimuthal_angle: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the axis and transverse (e_theta, e_phi) frame Rz(phi) Ry(theta).

    The supplied azimuth fixes the transverse axes even at either pole.
    Structured-beam azimuths and mode phases are measured from e_theta.
    """
    axial = polar_angle in (0.0, np.pi)
    st = 0.0 if axial else float(np.sin(polar_angle))
    ct = (1.0 if polar_angle == 0.0 else -1.0) if axial else float(np.cos(polar_angle))
    ca = float(np.cos(azimuthal_angle))
    sa = float(np.sin(azimuthal_angle))
    n0 = np.array([st * ca, st * sa, ct], dtype=float)

    u = np.array([ct * ca, ct * sa, -st], dtype=float)
    v = np.array([-sa, ca, 0.0], dtype=float)
    return n0, u, v
