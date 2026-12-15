"""Near-plane reciprocal routing must preserve the singular real-space field."""

import numpy as np
import pytest

from pyceles.core.lattice import RectangularLattice2D
from pyceles.core.periodic.ewald import ewald_structural_constant_2d, ewald_structural_sums_2d_batch
from pyceles.core.periodic.scalar import same_plane_z_tolerance
from pyceles.core.periodic.structural import free_space_structural_sums


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("unit", [1.0, 1e-9])
@pytest.mark.parametrize("host", [1.33, 1.33 + 0.15j])
def test_near_coplanar_distinct_centres_retain_their_bulk_green_field(request, backend, unit, host):
    k = 2 * np.pi / (550 * unit) * host
    eta = 0.003 / unit
    lattice = RectangularLattice2D(600 * unit, 650 * unit)
    displacement = np.array([0.0, 0.0, same_plane_z_tolerance(k) / 4])
    q = np.zeros(2)
    expected = free_space_structural_sums(max_degree=2, k=k, displacement=displacement)
    if backend == "numpy":
        sums = ewald_structural_sums_2d_batch(
            lmax_struct=1,
            k=k,
            destinations=displacement[None, :],
            source=np.zeros(3),
            lattice=lattice,
            k_parallel=q,
            eta=eta,
            real_shells=4,
            reciprocal_shells=6,
        )[0]
        for degree in (1, 2):
            scalar = ewald_structural_constant_2d(
                degree,
                0,
                k=k,
                destination=displacement,
                source=np.zeros(3),
                lattice=lattice,
                k_parallel=q,
                eta=eta,
                real_shells=4,
                reciprocal_shells=6,
            )
            np.testing.assert_allclose(scalar, expected[degree, 2], rtol=2e-10, atol=0)
    else:
        cp, _ = request.getfixturevalue("cupy_runtime")
        from pyceles.core.periodic.ewald_cupy import (
            CupyEwaldShellWorkspace,
            ewald_structural_sums_2d_fixed_cupy,
        )

        workspace = CupyEwaldShellWorkspace(cupy=cp, lattice=lattice, k=k, k_parallel=q, eta=eta)
        sums = cp.asnumpy(
            ewald_structural_sums_2d_fixed_cupy(
                relative_source_minus_destination=cp.asarray(-displacement[None, :]),
                lmax_struct=1,
                workspace=workspace,
                real_shell_count=4,
                reciprocal_shell_count=6,
            )
        )[0]
    # Nonzero-image terms are bounded; the near-coincident singular term
    # dominates these degrees in either length unit.
    np.testing.assert_allclose(sums[[1, 2], 2], expected[[1, 2], 2], rtol=2e-10, atol=0)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_plane_classification_depends_only_on_pair_endpoints(request, backend):
    from pyceles.core.periodic.scalar import same_plane_z_mask

    xp = np if backend == "numpy" else request.getfixturevalue("cupy_runtime")[0]
    # The remote height would give a tolerance larger than the first gap if
    # the maximum height of the whole batch were used.
    source = xp.asarray([0.0, 0.0, 1e4])
    destination = xp.asarray([1e-10, 0.0, 1e4 + 1e-10])
    mask = same_plane_z_mask(1.0, source, destination, xp=xp)
    host = np.asarray(mask) if backend == "numpy" else xp.asnumpy(mask)
    np.testing.assert_array_equal(host, [False, True, True])
    assert not bool(same_plane_z_mask(1.0, source[:1], destination[:1], xp=xp)[0])


def test_cpu_batch_routes_small_gap_independently_of_remote_target(monkeypatch):
    from pyceles.core.periodic import ewald

    seen = []

    def shifted(order, gamma, cz, eta, **kwargs):
        seen.extend(cz.tolist())
        return np.zeros((len(cz), len(gamma), order + 1), dtype=np.complex128)

    # Isolate routing, not accuracy of the shifted recurrence near z=0.
    monkeypatch.setattr(ewald, "shifted_delta_sequence_batched", shifted)
    ewald.ewald_structural_sums_2d_batch(
        lmax_struct=0,
        k=1.0,
        destinations=np.array([[0.2, 0.3, 1e-10], [0.2, 0.3, 1e4]]),
        source=np.zeros(3),
        lattice=RectangularLattice2D(6.0, 7.0),
        k_parallel=np.zeros(2),
        eta=0.5,
        real_shells=0,
        reciprocal_shells=0,
    )
    np.testing.assert_array_equal(seen, [-1e-10, -1e4])


@pytest.mark.gpu
@pytest.mark.parametrize("host", [1.33, 1.33 + 0.15j])
def test_near_plane_tables_are_independent_of_unrelated_remote_points(cupy_runtime, host):
    from pyceles.core.periodic.ewald_cupy import (
        CupyEwaldShellWorkspace,
        ewald_structural_sums_2d_fixed_cupy,
    )
    from pyceles.core.periodic.scalar import same_plane_z_mask

    cp, _ = cupy_runtime
    k = 2 * np.pi * host / 550
    lattice = RectangularLattice2D(600, 650)
    q = np.array([0.0013, -0.0007])
    source = np.zeros(3)
    points = np.array([[100, 150, 1e-8], [100, 150, -1e-8], [120, 160, 1e6]])
    common = dict(
        lmax_struct=1,
        k=k,
        source=source,
        lattice=lattice,
        k_parallel=q,
        eta=0.003,
        real_shells=4,
        reciprocal_shells=6,
    )
    batched = ewald_structural_sums_2d_batch(destinations=points, **common)
    for i in range(2):
        single = ewald_structural_sums_2d_batch(destinations=points[i : i + 1], **common)
        np.testing.assert_allclose(batched[i], single[0], rtol=2e-12, atol=2e-12)
    workspace = CupyEwaldShellWorkspace(cupy=cp, lattice=lattice, k=k, k_parallel=q, eta=0.003)
    gpu = ewald_structural_sums_2d_fixed_cupy(
        relative_source_minus_destination=cp.asarray(source - points),
        lmax_struct=1,
        workspace=workspace,
        real_shell_count=4,
        reciprocal_shell_count=6,
        same_plane_mask=same_plane_z_mask(k, source[2], points[:, 2]),
    )
    np.testing.assert_allclose(cp.asnumpy(gpu)[:2], batched[:2], rtol=2e-10, atol=2e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["ewald", "rayleigh"])
@pytest.mark.parametrize("host", [1.33, 1.33 + 0.15j])
def test_plane_reception_with_near_and_remote_sources_matches_numpy(method, host):
    from pyceles.core.indexing import n_modes
    from pyceles.core.periodic import PeriodicOptions, PeriodicSpec
    from pyceles.core.periodic.reception import apply_periodic_reception
    from pyceles.core.periodic.reception_cupy import apply_periodic_reception_cupy

    positions = np.array([[0, 0, 0], [120, -50, 1e6]])
    xx, yy = np.meshgrid([-120.0, 50.0, 170.0], [-160.0, 80.0, 200.0])
    points = np.column_stack((xx.ravel(), yy.ravel(), np.full(9, 1e-8)))
    coefficients = np.arange(2 * n_modes(1)).reshape(2, -1) * (0.03 + 0.04j)
    periodic = PeriodicSpec(
        RectangularLattice2D(600, 650),
        PeriodicOptions(
            method=method,
            eta=0.003,
            real_shells=4,
            reciprocal_shells=6,
            rayleigh_z_cut=200,
            rayleigh_reciprocal_shells=8,
        ),
    )
    kwargs = dict(
        points=points,
        positions=positions,
        coefficients=coefficients,
        lmax_in=1,
        k=2 * np.pi * host / 550,
        periodic=periodic,
        k_parallel=np.array([0.0013, -0.0007]),
    )
    expected = apply_periodic_reception(**kwargs)
    actual = apply_periodic_reception_cupy(
        **kwargs, compute_dtype=np.complex128, accum_dtype=np.complex128
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-10)
