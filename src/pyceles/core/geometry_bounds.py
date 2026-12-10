"""Coordinate coincidence checks and conservative bounds for LUT sizing."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from pyceles._arrays import owned_read_only_view


def finite_cartesian_positions(positions: np.ndarray, *, name: str = "positions") -> np.ndarray:
    """Normalize and validate Cartesian geometry before preparing an operator."""
    pts = np.asarray(positions, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3). Got {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} must be finite.")
    return pts


def snapshot_particle_positions(positions: np.ndarray, *, name: str = "positions") -> np.ndarray:
    """Own immutable geometry for reusable, geometry-dependent preparation."""
    return owned_read_only_view(finite_cartesian_positions(positions, name=name))


def conservative_set_diameter(points: np.ndarray) -> float:
    """Return O(N) AABB-diagonal bound on max in-set pair distance."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"`points` must have shape (N, 3). Got {pts.shape}.")
    if pts.shape[0] == 0:
        return 0.0
    pmin = np.min(pts, axis=0)
    pmax = np.max(pts, axis=0)
    return float(np.linalg.norm(pmax - pmin))


def conservative_cross_set_max_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return O(N+M) bound on max pair distance between two point sets."""
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    if aa.ndim != 2 or aa.shape[1] != 3:
        raise ValueError(f"`a` must have shape (N, 3). Got {aa.shape}.")
    if bb.ndim != 2 or bb.shape[1] != 3:
        raise ValueError(f"`b` must have shape (M, 3). Got {bb.shape}.")
    if aa.shape[0] == 0 or bb.shape[0] == 0:
        return 0.0
    amin = np.min(aa, axis=0)
    amax = np.max(aa, axis=0)
    bmin = np.min(bb, axis=0)
    bmax = np.max(bb, axis=0)
    d_axis = np.maximum(np.abs(bmax - amin), np.abs(amax - bmin))
    return float(np.linalg.norm(d_axis))


def coincident_point_mask(
    points: np.ndarray, centers: np.ndarray, *, atol: float = 1e-12
) -> np.ndarray:
    """Find points within an absolute per-coordinate tolerance of any center.

    The infinity-norm nearest neighbor preserves the componentwise coincidence
    convention without a relative tolerance or a points-by-centers temporary.
    Inputs must be finite, with shapes (N, 3) and (M, 3), respectively.
    """
    pts = np.asarray(points, dtype=float)
    ctr = np.asarray(centers, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"`points` must have shape (N, 3). Got {pts.shape}.")
    if ctr.ndim != 2 or ctr.shape[1] != 3:
        raise ValueError(f"`centers` must have shape (M, 3). Got {ctr.shape}.")
    tolerance = float(atol)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"`atol` must be finite and non-negative. Got {atol!r}.")
    if pts.shape[0] == 0 or ctr.shape[0] == 0:
        return np.zeros(pts.shape[0], dtype=bool)
    distances, _ = cKDTree(ctr).query(pts, k=1, p=np.inf)
    return np.asarray(distances, dtype=float) <= tolerance
