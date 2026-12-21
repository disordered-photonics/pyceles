from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain

import numpy as np

from pyceles.core.lattice import nearest_image_points
from pyceles.core.particles import (
    LayeredSphere,
    Particle,
    ParticleCollection,
    PECSphere,
    Sphere,
    Spheroid,
    TMatrixParticle,
    particle_contains_points,
)


@dataclass(frozen=True, slots=True)
class InternalPointClassification:
    """Sparse particle ownership of near-field sample points.

    `inside_any` marks points inside at least one physical particle.
    Only particles that own at least one point appear in the compact CSR-like
    arrays, avoiding one Python/NumPy object per particle on large systems.
    """

    n_particles: int
    inside_any: np.ndarray
    active_particle_indices: np.ndarray
    point_offsets: np.ndarray
    point_indices: np.ndarray

    @classmethod
    def from_active_points(
        cls,
        *,
        n_particles: int,
        inside_any: np.ndarray,
        entries: Sequence[tuple[int, np.ndarray]],
    ) -> InternalPointClassification:
        """Build compact storage from non-empty `(particle, points)` entries."""
        active: list[int] = []
        chunks: list[np.ndarray] = []
        offsets = [0]
        for particle_index, point_indices in entries:
            points = np.asarray(point_indices, dtype=np.intp).reshape(-1)
            if points.size == 0:
                continue
            active.append(int(particle_index))
            chunks.append(points)
            offsets.append(offsets[-1] + int(points.size))
        active_array = np.asarray(active, dtype=np.int64)
        if active_array.size > 1 and np.any(np.diff(active_array) <= 0):
            raise ValueError("Active particle entries must be strictly increasing.")
        return cls(
            n_particles=int(n_particles),
            inside_any=np.asarray(inside_any, dtype=bool).reshape(-1),
            active_particle_indices=active_array,
            point_offsets=np.asarray(offsets, dtype=np.int64),
            point_indices=(
                np.concatenate(chunks).astype(np.intp, copy=False)
                if chunks
                else np.zeros((0,), dtype=np.intp)
            ),
        )

    def points_for_particle(self, particle_index: int) -> np.ndarray:
        """Return the point-index view owned by one particle."""
        index = int(particle_index)
        if index < 0 or index >= self.n_particles:
            raise IndexError("particle index out of range")
        active_index = int(np.searchsorted(self.active_particle_indices, index))
        if (
            active_index >= self.active_particle_indices.size
            or int(self.active_particle_indices[active_index]) != index
        ):
            return self.point_indices[:0]
        start = int(self.point_offsets[active_index])
        stop = int(self.point_offsets[active_index + 1])
        return self.point_indices[start:stop]


def _supported_particle_archetypes(part: ParticleCollection) -> None:
    supported = (Sphere, PECSphere, LayeredSphere, Spheroid, TMatrixParticle)
    bad = [
        type(particle).__name__
        for particle in part.archetypes
        if not isinstance(particle, supported)
    ]
    if bad:
        raise TypeError(
            "Internal point classification currently supports Sphere, PECSphere, LayeredSphere, "
            f"Spheroid, and TMatrixParticle. Got {bad}."
        )


def _active_particle_mask(part: ParticleCollection, *, n_medium: complex) -> np.ndarray:
    """Return instance-aligned particles whose physical interior differs from the host."""
    n_medium_c = complex(n_medium)
    active_archetypes = np.asarray(
        [
            True
            if isinstance(particle, TMatrixParticle)
            else not (
                (isinstance(particle, Sphere) and complex(particle.refractive_index) == n_medium_c)
                or (
                    isinstance(particle, Spheroid)
                    and complex(particle.refractive_index) == n_medium_c
                )
                or (
                    isinstance(particle, LayeredSphere)
                    and all(
                        complex(n_layer) == n_medium_c
                        for n_layer in particle.layer_refractive_indices
                    )
                )
            )
            for particle in part.archetypes
        ],
        dtype=bool,
    )
    return active_archetypes[part.archetype_indices.astype(np.int64, copy=False)]


def _sphere_point_pairs(
    points: np.ndarray, centers: np.ndarray, radii: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Strict interior pairs in sphere order, with increasing point indices per sphere."""
    from scipy.spatial import cKDTree

    if not len(points) or not len(centers):
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    # Query the smaller set to avoid a Python result list per unvisited
    # particle for sparse probes. Dense maps can use each sphere's own radius.
    sparse = len(points) < len(centers)
    if sparse:
        hits = cKDTree(centers).query_ball_point(points, radii.max(), return_sorted=False)
    else:
        hits = cKDTree(points).query_ball_point(centers, radii, return_sorted=True)
    counts = np.fromiter(map(len, hits), dtype=np.intp, count=len(hits))
    owners = np.repeat(np.arange(len(hits)), counts)
    rows = np.fromiter(chain.from_iterable(hits), dtype=np.intp, count=len(owners))
    if sparse:
        rows, owners = owners, rows
    # query_ball_point includes the boundary. Match the physical strict test.
    delta = points[rows] - centers[owners]
    keep = np.einsum("ij,ij->i", delta, delta) < radii[owners] ** 2
    rows, owners = rows[keep], owners[keep]
    if sparse:
        order = np.argsort(owners, kind="stable")
        return rows[order], owners[order]
    return rows, owners


def _physical_hits(
    points: np.ndarray, particles: ParticleCollection, active: np.ndarray, shifts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter bounding-sphere hits by the physical shape in its own cell."""
    centers = particles.positions[active]
    radii = particles.circumscribing_radii[active]
    if len(shifts) == 1:
        rows, local = _sphere_point_pairs(points, centers, radii)
        owners = active[local]
        offsets = np.broadcast_to(shifts, (len(rows), 3))
    else:
        # Cull entire images outside the query bounds before building the tree.
        lo, hi = points.min(axis=0), points.max(axis=0)
        visible = np.empty((len(active), len(shifts)), dtype=bool)
        for j, shift in enumerate(shifts):
            image = centers + shift
            visible[:, j] = np.all(
                (image + radii[:, None] >= lo) & (image - radii[:, None] <= hi), axis=1
            )
        local, image_ids = np.nonzero(visible)
        rows, hits = _sphere_point_pairs(points, centers[local] + shifts[image_ids], radii[local])
        owners = active[local[hits]]
        offsets = shifts[image_ids[hits]]
    spheroids = np.array([isinstance(p, Spheroid) for p in particles.archetypes], dtype=bool)
    if np.any(spheroids):
        # Images of a particle are consecutive, so one shape test covers all of them.
        ids, starts, counts = np.unique(owners, return_index=True, return_counts=True)
        keep = np.ones(len(rows), dtype=bool)
        for group in np.flatnonzero(spheroids[particles.archetype_indices[ids]]):
            batch = slice(starts[group], starts[group] + counts[group])
            keep[batch] = particle_contains_points(
                particles[int(ids[group])], points[rows[batch]] - offsets[batch]
            )
        return rows[keep], owners[keep], offsets[keep]
    return rows, owners, offsets


def _classification_from_pairs(
    n_particles: int, n_points: int, rows: np.ndarray, owners: np.ndarray
) -> InternalPointClassification:
    """Build compact ownership from particle-sorted pairs."""
    active, counts = np.unique(owners, return_counts=True)
    inside = np.zeros(n_points, dtype=bool)
    inside[rows] = True
    return InternalPointClassification(n_particles, inside, active, np.r_[0, counts.cumsum()], rows)


def classify_internal_points(
    field_points: np.ndarray,
    particles: Sequence[Particle],
    *,
    n_medium: complex = 1.0 + 0j,
) -> InternalPointClassification:
    """Classify near-field points against physical particle interiors."""
    pts = np.asarray(field_points, dtype=float).reshape(-1, 3)
    part = ParticleCollection.from_particles(particles)
    _supported_particle_archetypes(part)
    active = np.flatnonzero(_active_particle_mask(part, n_medium=n_medium))
    rows, owners, _ = _physical_hits(pts, part, active, np.zeros((1, 3)))
    return _classification_from_pairs(len(part), len(pts), rows, owners)


def _wrap_points_to_nearest_rectangular_image(
    *,
    points: np.ndarray,
    center: np.ndarray,
    lattice_ax: float,
    lattice_ay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrap points to the nearest rectangular-lattice image of one center."""
    wrapped, shifts = nearest_image_points(points, center, ax=lattice_ax, ay=lattice_ay)
    return (
        wrapped,
        np.rint(shifts[:, 0] / lattice_ax).astype(np.int64),
        np.rint(shifts[:, 1] / lattice_ay).astype(np.int64),
    )


def _classify_periodic_internal_points_reference(
    *,
    points: np.ndarray,
    particles: ParticleCollection,
    lattice_ax: float,
    lattice_ay: float,
    k_parallel: np.ndarray,
    n_medium: complex,
) -> tuple[InternalPointClassification, np.ndarray, np.ndarray]:
    """Reference periodic classifier used when the bounded image tree is unsuitable."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n_points = int(pts.shape[0])
    wrapped_points = np.asarray(pts, dtype=float).copy()
    bloch_phase = np.ones((n_points,), dtype=np.complex128)
    inside_any = np.zeros((n_points,), dtype=bool)
    active_entries: list[tuple[int, np.ndarray]] = []
    kpar = np.asarray(k_parallel, dtype=float).reshape(2)
    active_particles = _active_particle_mask(particles, n_medium=n_medium)

    for particle_index in np.flatnonzero(active_particles):
        index = int(particle_index)
        remaining = np.flatnonzero(~inside_any)
        if remaining.size == 0:
            break
        particle = particles[index]
        wrapped_remain, nx, ny = _wrap_points_to_nearest_rectangular_image(
            points=pts[remaining],
            center=np.asarray(particle.position, dtype=float),
            lattice_ax=float(lattice_ax),
            lattice_ay=float(lattice_ay),
        )
        mask = np.asarray(particle_contains_points(particle, wrapped_remain), dtype=bool)
        if not np.any(mask):
            continue
        owned = remaining[mask]
        active_entries.append((index, owned.astype(np.intp, copy=False)))
        inside_any[owned] = True
        wrapped_points[owned] = wrapped_remain[mask]
        phase_arg = kpar[0] * nx[mask].astype(float) * float(lattice_ax) + kpar[1] * ny[
            mask
        ].astype(float) * float(lattice_ay)
        bloch_phase[owned] = np.exp(1j * phase_arg)

    return (
        InternalPointClassification.from_active_points(
            n_particles=len(particles),
            inside_any=inside_any,
            entries=active_entries,
        ),
        wrapped_points,
        bloch_phase,
    )


def _classify_periodic_internal_points_tree(
    *,
    points: np.ndarray,
    particles: ParticleCollection,
    lattice_ax: float,
    lattice_ay: float,
    k_parallel: np.ndarray,
    n_medium: complex,
) -> tuple[InternalPointClassification, np.ndarray, np.ndarray] | None:
    """Use a 3x3 periodic image tree as a bounded broad phase when safe."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n_points = int(pts.shape[0])
    n_particles = len(particles)
    inside_any = np.zeros((n_points,), dtype=bool)
    if n_points == 0 or n_particles == 0:
        return (
            InternalPointClassification.from_active_points(
                n_particles=n_particles,
                inside_any=inside_any,
                entries=(),
            ),
            np.asarray(pts, dtype=float).copy(),
            np.ones((n_points,), dtype=np.complex128),
        )

    active_particles = _active_particle_mask(particles, n_medium=n_medium)
    active_indices = np.flatnonzero(active_particles).astype(np.int64, copy=False)
    if active_indices.size == 0:
        return (
            InternalPointClassification.from_active_points(
                n_particles=n_particles,
                inside_any=inside_any,
                entries=(),
            ),
            np.asarray(pts, dtype=float).copy(),
            np.ones((n_points,), dtype=np.complex128),
        )

    ax = abs(float(lattice_ax))
    ay = abs(float(lattice_ay))
    if not np.isfinite(ax) or not np.isfinite(ay) or ax <= 0.0 or ay <= 0.0:
        raise ValueError("Periodic classification requires finite positive lattice periods.")

    positions = particles.positions
    radii = particles.circumscribing_radii
    active_pos = positions[active_indices]
    max_radius = float(np.max(radii[active_indices]))
    # A 3x3 image stencil is sufficient for ordinary non-self-overlapping
    # periodic particles and query points within roughly one neighbouring cell.
    # Retain the exact nearest-image reference path outside that bounded case.
    if 2.0 * max_radius >= min(ax, ay):
        return None
    x_extent = max(
        float(np.max(pts[:, 0]) - np.min(active_pos[:, 0])),
        float(np.max(active_pos[:, 0]) - np.min(pts[:, 0])),
    )
    y_extent = max(
        float(np.max(pts[:, 1]) - np.min(active_pos[:, 1])),
        float(np.max(active_pos[:, 1]) - np.min(pts[:, 1])),
    )
    if x_extent >= 1.5 * ax or y_extent >= 1.5 * ay:
        return None

    shifts = np.array([[x, y, 0.0] for x in (-ax, 0.0, ax) for y in (-ay, 0.0, ay)])
    rows, owners, offsets = _physical_hits(pts, particles, active_indices, shifts)
    # The first hit belongs to the lowest particle index, as in the
    # nearest-image reference. Restore point order across different images.
    rows, first = np.unique(rows, return_index=True)
    owners, offsets = owners[first], offsets[first]
    wrapped_points = pts.copy()
    wrapped_points[rows] -= offsets
    bloch_phase = np.ones(n_points, dtype=np.complex128)
    bloch_phase[rows] = np.exp(1j * (offsets[:, :2] @ np.asarray(k_parallel, float).reshape(2)))
    order = np.argsort(owners, kind="stable")
    classification = _classification_from_pairs(n_particles, n_points, rows[order], owners[order])
    return classification, wrapped_points, bloch_phase


def classify_periodic_internal_points(
    points: np.ndarray,
    particles: Sequence[Particle],
    *,
    lattice_ax: float,
    lattice_ay: float,
    k_parallel: np.ndarray,
    n_medium: complex = 1.0 + 0j,
) -> tuple[InternalPointClassification, np.ndarray, np.ndarray]:
    """Classify physical particle interiors across rectangular periodic images.

    The common path uses a compact 3x3 image-tree broad phase and exact shape
    predicates only for the few candidate particles near each query point.
    Unusual large-particle or far-outside-cell queries transparently retain the
    reference nearest-image scan.
    """
    part = ParticleCollection.from_particles(particles)
    _supported_particle_archetypes(part)
    tree_result = _classify_periodic_internal_points_tree(
        points=points,
        particles=part,
        lattice_ax=float(lattice_ax),
        lattice_ay=float(lattice_ay),
        k_parallel=k_parallel,
        n_medium=n_medium,
    )
    if tree_result is not None:
        return tree_result
    return _classify_periodic_internal_points_reference(
        points=points,
        particles=part,
        lattice_ax=float(lattice_ax),
        lattice_ay=float(lattice_ay),
        k_parallel=k_parallel,
        n_medium=n_medium,
    )


__all__ = [
    "InternalPointClassification",
    "classify_internal_points",
    "classify_periodic_internal_points",
]
