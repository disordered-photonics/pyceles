"""Point-dipole normalization against the homogeneous dyadic Green function."""

from dataclasses import replace

import numpy as np
import pytest

from pyceles.core.indexing import index_vswf
from pyceles.core.sources import DipoleCollection, DipoleSource
from pyceles.core.sources.dipole_fields import dipole_fields
from pyceles.postprocessing.nearfield.initial import compute_initial_field


def _green_fields(points, source):
    """Electric Green tensor and its curl, in E and Z0*H units."""
    k0 = 2 * np.pi / source.wavelength
    k = k0 * source.medium_n
    e = np.zeros((len(points), 3), dtype=complex)
    h = np.zeros_like(e)
    for centre, moment in zip(source.positions, source.dipole_moments_array(), strict=True):
        displacement = points - centre
        r = np.linalg.norm(displacement, axis=1)
        direction = displacement / r[:, None]
        longitudinal = direction * (direction @ moment)[:, None]
        phase = np.exp(1j * k * r) / (4 * np.pi * r)
        e += (k0**2 * phase)[:, None] * (
            moment
            - longitudinal
            + (1 / (k * r) ** 2 - 1j / (k * r))[:, None] * (3 * longitudinal - moment)
        )
        h += (k0 * k * phase * (1 + 1j / (k * r)))[:, None] * np.cross(direction, moment)
    return e, h


@pytest.mark.parametrize("host", [1.33, 1.33 + 0.01j, 1.33 + 0.5j])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
def test_dipole_fields_and_regular_translation_match_green_tensor(host, dtype, backend):
    source = DipoleCollection(
        600,
        medium_n=host,
        positions=np.array([[20, -30, 10], [20, -30, 16]]),
        dipole_moments=np.array([[1, 0.3j, -0.2], [-0.1j, 0.5, 0.2j]]),
        amplitude=0.7 - 0.2j,
    )
    # Degree-one Green fields and native regular projection need no radial LUT.
    points = source.positions[0] + np.array(
        [[4.1, 0.12, 3.07], [0.05, 0.1, -2.11], [0.01, 0, 106.2], [0.02, 4.03, 3.22]]
    )
    expected_e, expected_h = _green_fields(points, source)
    actual = compute_initial_field(
        points,
        k=2 * np.pi / 600 * host,
        n_medium=host,
        beam=source,
        polar_angles=np.empty(0),
        azimuthal_angles=np.empty(0),
        compute_dtype=dtype,
        backend=backend,
        show_progress=False,
    )
    tolerance = 2e-6 if dtype == np.complex64 else 2e-13
    for value, reference in zip(actual, (expected_e, expected_h), strict=True):
        assert (
            np.max(np.linalg.norm(value - reference, axis=1) / np.linalg.norm(reference, axis=1))
            < tolerance
        )

    # The regular l=1 origin limits recover E and Z0*H. Higher receiving orders
    # must not change this sector or the source's own degree-one representation.
    for lmax in (1, 3):
        translated = source.incident_coeffs(points, lmax, dtype=dtype)
        assert translated.dtype == dtype
        for tau, field in ((2, expected_e), (1, 1j / host * expected_h)):
            reference = np.column_stack(
                (
                    np.sqrt(3) * (field[:, 0] + 1j * field[:, 1]),
                    np.sqrt(6) * field[:, 2],
                    np.sqrt(3) * (field[:, 0] - 1j * field[:, 1]),
                )
            )
            columns = [index_vswf(1, m, tau, lmax) for m in (-1, 0, 1)]
            error = np.linalg.norm(translated[:, columns] - reference, axis=1) / np.linalg.norm(
                reference, axis=1
            )
            assert np.max(error) < tolerance

    singles = [
        DipoleSource(
            600,
            medium_n=host,
            position=tuple(pos),
            dipole_moment=tuple(moment),
            amplitude=source.amplitude,
        )
        for pos, moment in zip(source.positions, source.dipole_moments, strict=True)
    ]
    np.testing.assert_array_equal(
        source.outgoing_coeffs(), np.vstack([s.outgoing_coeffs() for s in singles])
    )
    if complex(host).imag:
        emitters: list[DipoleSource | DipoleCollection] = [source, *singles]
        for emitter in emitters:
            with pytest.raises(ValueError, match=r"self-power.*nonabsorbing host"):
                emitter.dissipated_power_homogeneous_background()


def test_zero_emitters_do_not_set_singularities_or_translation_extent():
    source = DipoleCollection(
        600,
        medium_n=1.33 + 0.5j,
        positions=np.array([[0, 0, 0], [1, 0, 0], [1e9, 1e9, 1e9]]),
        dipole_moments=np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]]),
    )
    expected = replace(
        source, positions=source.positions[1:2], dipole_moments=source.dipole_moments[1:2]
    )
    points = np.array([[0, 0, 0], [2, 1, 0]])
    np.testing.assert_array_equal(
        source.incident_coeffs(points, 2), expected.incident_coeffs(points, 2)
    )
    with pytest.raises(ValueError, match="coincide"):
        source.incident_coeffs(source.positions[1:2], 2)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("n_sources", [2, 3, 9, 33])
def test_native_dipole_field_batches_preserve_compute_and_accumulation(backend, n_sources):
    rng = np.random.default_rng(13)
    source = DipoleCollection(
        550,
        medium_n=1.33 + 0.1j,
        positions=rng.uniform(-5, 5, (n_sources, 3)),
        dipole_moments=rng.normal(size=(n_sources, 3)) + 1j * rng.normal(size=(n_sources, 3)),
    )
    points = rng.uniform(40, 200, (9, 3))
    original = points.copy()
    expected = _green_fields(points, source)
    for compute, accum in (
        (np.complex64, np.complex64),
        (np.complex64, np.complex128),
        (np.complex128, np.complex128),
    ):
        actual = compute_initial_field(
            points,
            k=2 * np.pi / 550 * source.medium_n,
            n_medium=source.medium_n,
            beam=source,
            polar_angles=np.empty(0),
            azimuthal_angles=np.empty(0),
            batch_size=7,
            backend=backend,
            compute_dtype=compute,
            accum_dtype=accum,
            show_progress=False,
        )
        for value, reference in zip(actual, expected, strict=True):
            assert value.dtype == accum
            tol = 2e-6 if compute == np.complex64 else 2e-13
            assert np.linalg.norm(value - reference) / np.linalg.norm(reference) < tol
    np.testing.assert_array_equal(points, original)


@pytest.mark.gpu
def test_dipole_reduction_preserves_weak_moment_and_translated_geometry():
    # The full batch sums across source strides in one lane. The short
    # final batch sums the same three terms across separate warps.
    positions = np.full((65, 3), 2.0**30)
    points = positions[0] + np.arange(1, 6)[:, None] * [0.25, -0.5, 0.125]
    points = np.tile(points, (52, 1))
    moments = np.zeros_like(positions, dtype=complex)
    moments[[0, 32, 64], 0] = [2**26, 1, -(2**26)]
    # Keep intervening lanes active without a net contribution.
    moments[1:32, 1] = 1j
    moments[33:64, 1] = -1j
    expected = dipole_fields(points, positions[:1], [[1, 0, 0]], k=1.2 + 0.1j, k0=1)
    actual = dipole_fields(
        points,
        positions,
        moments,
        k=1.2 + 0.1j,
        k0=1,
        backend="cupy",
        compute_dtype=np.complex64,
        accum_dtype=np.complex128,
        batch_size=256,
    )
    for field, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(field, reference, rtol=2e-6, atol=1e-9)


@pytest.mark.gpu
@pytest.mark.parametrize("exclude_self", [False, True])
def test_dipole_coincidence_distinguishes_exact_reaction_from_bulk_mask(exclude_self):
    points = np.array([[0, 0, 0], [5e-13, 0, 0], [1, 0, 0], [0, 2, 0]])
    positions = points[[0, 0, 2, 3]]
    moments = np.array([[0, 1, 0], [0, 0, 1j], [0, 0, 0], [1, 0, 0]])
    for p, m in [(points, moments), (points[:0], moments), (points, moments * 0)]:
        args = dict(k=1.2 + 0.1j, k0=1, exclude_self=exclude_self)
        expected = dipole_fields(p, positions, m, **args)
        actual = dipole_fields(p, positions, m, backend="cupy", **args)
        for field, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(field, reference, rtol=2e-13, atol=1e-15)
