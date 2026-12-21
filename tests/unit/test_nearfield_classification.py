from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from pyceles.core.particles import ParticleCollection, Sphere, Spheroid, particle_contains_points
from pyceles.postprocessing.nearfield.classification import (
    classify_internal_points,
    classify_periodic_internal_points,
)


def test_classification_preserves_overlaps_boundaries_and_periodic_priority():
    particles = [
        Spheroid(position=(0, 0, 0), equatorial_radius=1, polar_radius=0.25),
        Sphere(position=(0.5, 0, 0), radius=0.75),
    ]
    # Point 0 belongs to both. Point 1 is only inside the spheroid's bounding
    # sphere and point 2 lies exactly on the second particle's surface.
    points = np.array([[0.5, 0, 0], [0.5, 0, 0.5], [1.25, 0, 0], [-0.75, 0, 0]])
    finite = classify_internal_points(points, particles)
    np.testing.assert_array_equal(finite.points_for_particle(0), [0, 3])
    np.testing.assert_array_equal(finite.points_for_particle(1), [0, 1])
    np.testing.assert_array_equal(finite.inside_any, [True, True, False, True])

    translated = points.copy()
    translated[[0, 1], 0] += 10
    periodic, wrapped, phase = classify_periodic_internal_points(
        translated, particles, lattice_ax=10, lattice_ay=8, k_parallel=np.array([0.1, 0])
    )
    np.testing.assert_array_equal(periodic.points_for_particle(0), [0, 3])
    np.testing.assert_array_equal(periodic.points_for_particle(1), [1])
    np.testing.assert_array_equal(periodic.inside_any, finite.inside_any)
    np.testing.assert_array_equal(wrapped, points)
    np.testing.assert_allclose(phase, np.exp(1j * np.array([1, 1, 0, 0])))


@pytest.mark.parametrize("dense", [False, True])
def test_classification_matches_shape_predicates_for_sparse_and_dense_queries(dense):
    # Unequal radii, a tilted spheroid, overlapping particles, and an
    # index-matched sphere. Padding only with exterior points changes the
    # finite broad-phase traversal without changing any existing ownership.
    particles = [
        Spheroid((0, 0, 0), 0.9, 0.3, euler_angles=(0.2, 0.8, -0.3)),
        Sphere((0.5, 0, 0), 0.75),
        Sphere((0, 0, 0), 1.0, 1.0),
        Sphere((2, 1, 0), 0.25),
        Sphere((-2, 1, 0), 0.125),
        Sphere((2, -1, 0), 0.4),
        Sphere((-2, -1, 0), 0.3),
    ]
    points = np.array([[0, 0, 0], [0.5, 0, 0], [1.25, 0, 0], [2, 1, 0], [0, 0, 0.8]])
    if dense:
        points = np.vstack((points, np.tile([0, 0, 3], (32, 1))))
    expected = np.stack([particle_contains_points(particle, points) for particle in particles])
    expected[2] = False  # Index matched to the host.
    classification = classify_internal_points(points, particles)
    np.testing.assert_array_equal(classification.inside_any, expected.any(axis=0))
    for i, mask in enumerate(expected):
        np.testing.assert_array_equal(classification.points_for_particle(i), np.flatnonzero(mask))

    # Shift different samples by different lattice vectors. The periodic
    # classifier must keep the lowest-index owner and its own cell phase.
    shifts = np.zeros_like(points)
    shifts[0] = [10, -8, 0]
    shifts[1] = [-10, 0, 0]
    shifts[3] = [0, 8, 0]
    q = np.array([0.13, -0.07])
    periodic, wrapped, phase = classify_periodic_internal_points(
        points + shifts, particles, lattice_ax=10, lattice_ay=8, k_parallel=q
    )
    owned = expected.any(axis=0)
    first = expected.argmax(axis=0)
    np.testing.assert_array_equal(periodic.inside_any, owned)
    for i in range(len(particles)):
        np.testing.assert_array_equal(
            periodic.points_for_particle(i), np.flatnonzero(owned & (first == i))
        )
    np.testing.assert_allclose(wrapped, np.where(owned[:, None], points, points + shifts))
    np.testing.assert_allclose(
        phase, np.exp(1j * (shifts[:, :2] @ q) * owned), rtol=2e-15, atol=2e-15
    )


def test_internal_point_classification_stores_only_active_particles() -> None:
    n_particles = 10_000
    positions = np.column_stack(
        (
            10.0 * np.arange(n_particles, dtype=float),
            np.zeros(n_particles, dtype=float),
            np.zeros(n_particles, dtype=float),
        )
    )
    particles = ParticleCollection.from_archetypes(
        positions=positions,
        archetypes=[Sphere(position=(0.0, 0.0, 0.0), radius=1.0, refractive_index=1.5 + 0.0j)],
        archetype_indices=np.zeros(n_particles, dtype=np.uint8),
    )
    points = np.asarray(
        [
            [0.25, 0.0, 0.0],
            [50_000.25, 0.0, 0.0],
            [-5.0, 0.0, 0.0],
        ]
    )

    classification = classify_internal_points(points, particles)

    np.testing.assert_array_equal(classification.inside_any, [True, True, False])
    np.testing.assert_array_equal(classification.active_particle_indices, [0, 5_000])
    np.testing.assert_array_equal(classification.point_offsets, [0, 1, 2])
    np.testing.assert_array_equal(classification.points_for_particle(0), [0])
    np.testing.assert_array_equal(classification.points_for_particle(5_000), [1])
    assert classification.points_for_particle(9_999).size == 0


def test_internal_point_classification_excludes_index_matched_particles() -> None:
    particles = ParticleCollection.from_archetypes(
        positions=np.asarray([[0.0, 0.0, 0.0]]),
        archetypes=[Sphere(position=(0.0, 0.0, 0.0), radius=2.0, refractive_index=1.0 + 0.0j)],
        archetype_indices=np.asarray([0], dtype=np.uint8),
    )

    classification = classify_internal_points(
        np.asarray([[0.0, 0.0, 0.0]]),
        particles,
        n_medium=1.0 + 0.0j,
    )

    assert not classification.inside_any[0]
    assert classification.active_particle_indices.size == 0
    assert classification.point_indices.size == 0


def test_periodic_internal_classifier_wraps_reference_cell_images() -> None:
    from pyceles.postprocessing.nearfield.classification import (
        _classify_periodic_internal_points_reference,
    )

    particles = ParticleCollection.from_archetypes(
        positions=np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        archetypes=[Sphere(position=(0.0, 0.0, 0.0), radius=0.6, refractive_index=1.5 + 0.0j)],
        archetype_indices=np.zeros(2, dtype=np.uint8),
    )
    points = np.asarray(
        [
            [10.2, 0.0, 0.0],
            [-6.8, 0.0, 0.0],
            [1.5, 0.0, 0.0],
        ]
    )
    kwargs = dict(
        points=points,
        particles=particles,
        lattice_ax=10.0,
        lattice_ay=9.0,
        k_parallel=np.asarray([0.13, -0.07]),
        n_medium=1.0 + 0.0j,
    )

    actual = classify_periodic_internal_points(**cast(Any, kwargs))
    expected = _classify_periodic_internal_points_reference(**cast(Any, kwargs))

    np.testing.assert_array_equal(actual[0].inside_any, expected[0].inside_any)
    np.testing.assert_array_equal(
        actual[0].active_particle_indices,
        expected[0].active_particle_indices,
    )
    np.testing.assert_array_equal(actual[0].point_offsets, expected[0].point_offsets)
    np.testing.assert_array_equal(actual[0].point_indices, expected[0].point_indices)
    np.testing.assert_allclose(actual[1], expected[1])
    np.testing.assert_allclose(actual[2], expected[2])


def test_periodic_internal_classifier_falls_back_for_large_particles() -> None:
    from pyceles.postprocessing.nearfield.classification import (
        _classify_periodic_internal_points_tree,
    )

    particles = ParticleCollection.from_archetypes(
        positions=np.asarray([[0.0, 0.0, 0.0]]),
        archetypes=[Sphere(position=(0.0, 0.0, 0.0), radius=5.1, refractive_index=1.5 + 0.0j)],
        archetype_indices=np.zeros(1, dtype=np.uint8),
    )

    assert (
        _classify_periodic_internal_points_tree(
            points=np.asarray([[0.0, 0.0, 0.0]]),
            particles=particles,
            lattice_ax=10.0,
            lattice_ay=12.0,
            k_parallel=np.zeros(2),
            n_medium=1.0 + 0.0j,
        )
        is None
    )
