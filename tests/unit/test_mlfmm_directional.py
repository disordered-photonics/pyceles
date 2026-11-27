from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import lpmv

from pyceles.core.indexing import n_modes, scalar_index
from pyceles.core.operators.mlfmm_directional import (
    _legendre2,
    apply_directional_reflection,
    box_outgoing_to_directional,
    box_outgoing_to_directional_structured,
    directional_anterpolation,
    directional_grid,
    directional_interpolation,
    directional_to_box_regular,
    directional_to_box_regular_structured,
    directional_transforms,
    structured_directional_transforms,
)
from pyceles.core.translation import translate_coefficients


def _directional_legendre_4pi_reference(n: int, x: float) -> np.ndarray:
    vals = []
    for m in range(n + 1):
        norm = math.sqrt(
            (2.0 * n + 1.0) / (4.0 * math.pi) * math.factorial(n - m) / math.factorial(n + m)
        )
        vals.append(norm * float(lpmv(m, n, x)))
    return np.asarray(vals, dtype=np.float64)


def test_directional_transform_maps_are_finite_and_shape_consistent() -> None:
    transforms = directional_transforms(3, grid_order=5)
    rng = np.random.default_rng(21)
    box_state = rng.standard_normal(n_modes(3)) + 1j * rng.standard_normal(n_modes(3))

    channels = box_outgoing_to_directional(transforms, box_state)
    recovered = directional_to_box_regular(transforms, *channels)

    assert len(channels) == 2
    for channel in channels:
        assert channel.shape == (transforms.grid.directions.shape[0],)
        assert np.all(np.isfinite(channel))
    assert recovered.shape == box_state.shape
    assert np.all(np.isfinite(recovered))


def test_high_order_directional_legendre_column_stays_finite() -> None:
    for degree in (153, 291):
        column = _legendre2(degree, 0.3)
        assert column.shape == (degree + 1,)
        assert np.all(np.isfinite(column))


@pytest.mark.reference
def test_directional_legendre_matches_direct_scipy_reference_at_low_order() -> None:
    xs = (0.0, 0.3, -0.7, 0.999, -0.999)
    for x in xs:
        for degree in (1, 2, 3, 5, 8, 16, 24):
            got = _legendre2(degree, x)
            expected = _directional_legendre_4pi_reference(degree, x)
            np.testing.assert_allclose(got, expected, rtol=5e-15, atol=5e-15)


@pytest.mark.reference
def test_directional_transform_basis_matches_direct_scipy_reference() -> None:
    box_order = 6
    transforms = directional_transforms(box_order, grid_order=6)
    directions = np.asarray(transforms.grid.directions[:10], dtype=float)

    for idir, direction in enumerate(directions):
        theta = float(np.arccos(np.clip(direction[2], -1.0, 1.0)))
        phi = float(np.arctan2(direction[1], direction[0]))
        if phi < 0.0:
            phi += 2.0 * np.pi
        sin_theta = max(1.0e-15, float(np.sin(theta)))
        legendre_by_n = {
            n: _directional_legendre_4pi_reference(n, float(np.cos(theta)))
            for n in range(0, box_order + 2)
        }
        for l in range(1, box_order + 1):
            l_arr = legendre_by_n[l]
            l1_arr = legendre_by_n[l + 1]
            l2_arr = legendre_by_n[l - 1] if l > 1 else legendre_by_n[0]
            q = math.sqrt(l * (l + 1.0)) / ((2.0 * l + 1.0) * sin_theta)
            for m in range(-l, l + 1):
                mm = abs(m)
                phase = complex(np.exp(1j * m * phi))
                y = complex(l_arr[mm] * phase)
                y1 = complex(
                    math.sqrt(
                        (2.0 * l + 1.0)
                        / (2.0 * l + 3.0)
                        * (((l + 1.0) * (l + 1.0) - mm * mm) / ((l + 1.0) * (l + 1.0)))
                    )
                    * l1_arr[mm]
                    * phase
                )
                y2 = (
                    0.0j
                    if mm == l
                    else complex(
                        math.sqrt((2.0 * l + 1.0) / (2.0 * l - 1.0) * ((l * l - mm * mm) / (l * l)))
                        * l2_arr[mm]
                        * phase
                    )
                )
                b_theta = (y1 - y2) * q
                b_phi = (1j * m * (2.0 * l + 1.0) / (l * (l + 1.0)) * y) * q
                idx = scalar_index(l, m)
                np.testing.assert_allclose(
                    transforms.Fth[idir, idx],
                    1j * (1j**l) * b_theta,
                    rtol=5e-13,
                    atol=5e-13,
                )
                np.testing.assert_allclose(
                    transforms.Fph[idir, idx],
                    1j * (1j**l) * b_phi,
                    rtol=5e-13,
                    atol=5e-13,
                )


def test_structured_directional_forward_matches_dense() -> None:
    box_order = 5
    dense = directional_transforms(box_order, grid_order=6)
    structured = structured_directional_transforms(box_order, grid_order=6)
    rng = np.random.default_rng(51)
    box_state = rng.standard_normal(n_modes(box_order)) + 1j * rng.standard_normal(
        n_modes(box_order)
    )

    expected = box_outgoing_to_directional(dense, box_state)
    got = box_outgoing_to_directional_structured(structured, box_state)
    for lhs, rhs in zip(got, expected, strict=True):
        np.testing.assert_allclose(lhs, rhs, rtol=2.0e-13, atol=2.0e-13)


def test_structured_directional_adjoint_matches_dense() -> None:
    box_order = 5
    dense = directional_transforms(box_order, grid_order=6)
    structured = structured_directional_transforms(box_order, grid_order=6)
    rng = np.random.default_rng(52)
    n_dir = int(dense.grid.directions.shape[0])
    channels = tuple(
        np.asarray(
            rng.standard_normal(n_dir) + 1j * rng.standard_normal(n_dir),
            dtype=np.complex128,
        )
        for _ in range(2)
    )

    expected = directional_to_box_regular(dense, *channels)
    got = directional_to_box_regular_structured(structured, *channels)
    np.testing.assert_allclose(got, expected, rtol=2.0e-13, atol=2.0e-13)


def test_structured_directional_roundtrip_matches_dense() -> None:
    box_order = 6
    dense = directional_transforms(box_order, grid_order=7)
    structured = structured_directional_transforms(box_order, grid_order=7)
    rng = np.random.default_rng(53)
    box_state = rng.standard_normal(n_modes(box_order)) + 1j * rng.standard_normal(
        n_modes(box_order)
    )

    dense_roundtrip = directional_to_box_regular(
        dense, *box_outgoing_to_directional(dense, box_state)
    )
    structured_roundtrip = directional_to_box_regular_structured(
        structured,
        *box_outgoing_to_directional_structured(structured, box_state),
    )
    np.testing.assert_allclose(structured_roundtrip, dense_roundtrip, rtol=2.0e-13, atol=2.0e-13)


def test_structured_directional_storage_is_smaller_than_dense() -> None:
    box_order = 20
    dense = directional_transforms(box_order)
    structured = structured_directional_transforms(box_order)
    dense_bytes = int(dense.Fth.nbytes + dense.Fph.nbytes)
    structured_bytes = int(
        structured.fth_beta.nbytes + structured.fph_beta.nbytes + structured.m_of_scalar.nbytes
    )

    assert structured_bytes < dense_bytes // 10


def test_directional_interpolation_anterpolation_transpose_relation() -> None:
    interpolation = directional_interpolation(3, 5)
    anterpolation = directional_anterpolation(3, 5)
    rng = np.random.default_rng(7)
    u = rng.standard_normal(interpolation.matrix.shape[1]) + 1j * rng.standard_normal(
        interpolation.matrix.shape[1]
    )
    v = rng.standard_normal(interpolation.matrix.shape[0]) + 1j * rng.standard_normal(
        interpolation.matrix.shape[0]
    )

    lhs = np.vdot(interpolation.matrix @ u, v)
    rhs = np.vdot(u, anterpolation.matrix @ v)
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-12, atol=1.0e-12)


def test_physical_directional_reflection_is_involutive() -> None:
    grid = directional_grid(4)
    rng = np.random.default_rng(9)
    channel_size = int(grid.directions.shape[0])
    channels = (
        np.asarray(
            rng.standard_normal(channel_size) + 1j * rng.standard_normal(channel_size),
            dtype=np.complex128,
        ),
        np.asarray(
            rng.standard_normal(channel_size) + 1j * rng.standard_normal(channel_size),
            dtype=np.complex128,
        ),
        np.asarray(
            rng.standard_normal(channel_size) + 1j * rng.standard_normal(channel_size),
            dtype=np.complex128,
        ),
        np.asarray(
            rng.standard_normal(channel_size) + 1j * rng.standard_normal(channel_size),
            dtype=np.complex128,
        ),
    )

    reflected = apply_directional_reflection(grid.reflection_permutation, *channels)
    recovered = apply_directional_reflection(grid.reflection_permutation, *reflected)
    for got, expected in zip(recovered, channels, strict=True):
        np.testing.assert_allclose(got, expected, rtol=1.0e-12, atol=1.0e-12)

    perm = np.asarray(grid.reflection_permutation, dtype=np.int64)
    np.testing.assert_array_equal(perm[perm], np.arange(perm.size, dtype=np.int64))


def test_directional_grid_cache_reuse() -> None:
    grid_a = directional_grid(4, alpha_factor=1.0, beta_factor=1.0)
    grid_b = directional_grid(4, alpha_factor=1.0, beta_factor=1.0)
    assert grid_a is grid_b


def test_directional_grid_beta_order_matches_validated_multilevel_convention() -> None:
    grid = directional_grid(5)
    beta = np.asarray(grid.beta, dtype=float)
    assert beta[0] > beta[-1]


@pytest.mark.reference
def test_directional_phase_mediation_matches_exact_recenter_channels() -> None:
    """Directional phase mediation oracle against exact regular translation.

    Reference context:
    Dufva et al., PIER B 4 (2008) 79-99, translational addition-theorem
    framework used for the exact regular-translation baseline.
    """
    source_order = 4
    box_order = 15
    transforms = directional_transforms(box_order, grid_order=17)
    rng = np.random.default_rng(31)
    source_state = rng.standard_normal(n_modes(source_order)) + 1j * rng.standard_normal(
        n_modes(source_order)
    )

    k = 2.0 * np.pi / 550.0
    delta = np.array([30.0, 0.0, 130.0], dtype=float)
    phase = np.exp(1j * k * (transforms.grid.directions @ delta))
    # Translating a finite expansion generates higher angular orders.
    box_state = translate_coefficients(
        source_state,
        lmax_in=source_order,
        lmax_out=box_order,
        k=k,
        displacement=np.zeros(3),
        family="interior",
    )

    sampled_channels = tuple(
        channel * phase for channel in box_outgoing_to_directional(transforms, box_state)
    )

    exact_state = translate_coefficients(
        source_state,
        lmax_in=source_order,
        lmax_out=box_order,
        k=k,
        displacement=delta,
        family="interior",
    )
    exact_channels = box_outgoing_to_directional(transforms, exact_state)

    rel = np.linalg.norm(
        np.concatenate(
            [lhs - rhs for lhs, rhs in zip(sampled_channels, exact_channels, strict=True)]
        )
    ) / np.linalg.norm(np.concatenate(exact_channels))
    assert rel < 2e-9


@pytest.mark.parametrize("beta_perm", ([1, 2, 0], [0, 0, 2], [0, 1, 3]))
def test_uploaded_beta_reflection_rejects_invalid_involutions(beta_perm: list[int]) -> None:
    from pyceles.core.operators.mlfmm_directional_cupy import _beta_reflection_permutation

    reflection = (np.arange(2, dtype=np.int32)[:, None] * 3 + beta_perm).reshape(-1)
    with pytest.raises(ValueError, match=r"permutation|involution"):
        _beta_reflection_permutation(reflection, n_alpha=2, n_beta=3)


def test_compact_host_directional_payload_preserves_nondefault_sampling() -> None:
    from pyceles.core.operators.mlfmm_directional_cupy import (
        _copy_directional_host,
        _directional_structured_host_view,
    )

    dense = directional_transforms(4, grid_order=6, alpha_factor=1.5, beta_factor=1.25)
    structured = structured_directional_transforms(
        4, grid_order=6, alpha_factor=1.5, beta_factor=1.25
    )
    cache = _copy_directional_host(dense)
    for payload in (dense, cache):
        grid, theta, phi, modes = _directional_structured_host_view(payload)
        assert grid.n_alpha == dense.grid.alpha.size
        assert grid.n_beta == dense.grid.beta.size
        np.testing.assert_array_equal(grid.alpha, dense.grid.alpha)
        np.testing.assert_array_equal(
            grid.reflection_permutation, dense.grid.reflection_permutation
        )
        np.testing.assert_array_equal(theta, structured.fth_beta)
        np.testing.assert_array_equal(phi, structured.fph_beta)
        np.testing.assert_array_equal(modes, structured.m_of_scalar)


@pytest.mark.parametrize("distance, order", [(0.5, 13), (1e-10, 64)])
def test_sampled_translator_rejects_cancellation_beyond_machine_dynamic_range(
    distance, order
) -> None:
    from pyceles.core.operators.mlfmm import _sampled_rokhlin_translator

    grid = directional_transforms(1, grid_order=3).grid
    with pytest.raises(ValueError, match="dynamic range"):
        _sampled_rokhlin_translator(
            np.array([distance, 0.0, 0.0]),
            k=1.1,
            truncation_order=order,
            directions=grid.directions,
            weights=grid.weights,
            dtype=np.dtype(np.complex128),
        )


def test_sampled_translator_retains_an_ordinary_finite_translation() -> None:
    from pyceles.core.operators.mlfmm import _sampled_rokhlin_translator

    grid = directional_transforms(1, grid_order=5).grid
    actual = _sampled_rokhlin_translator(
        np.array([5.0, 3.0, 2.0]),
        k=1.1,
        truncation_order=5,
        directions=grid.directions,
        weights=grid.weights,
        dtype=np.dtype(np.complex128),
    )
    assert np.all(np.isfinite(actual))


def test_absorbing_sampled_translator_matches_low_order_outgoing_formula() -> None:
    from pyceles.core.operators.mlfmm import _sampled_rokhlin_translator

    grid = directional_transforms(1, grid_order=3).grid
    k = 1.33 + 40j
    # Closed-form h_0 and h_1 avoid cancellation between j_l and i*y_l.
    h0 = -1j * np.exp(1j * k) / k
    h1 = -np.exp(1j * k) / k * (1 + 1j / k)
    expected = (h0 + 3j * h1 * grid.directions[:, 0]) * grid.weights
    actual = _sampled_rokhlin_translator(
        np.array([1, 0, 0]),
        k=k,
        truncation_order=1,
        directions=grid.directions,
        weights=grid.weights,
        dtype=np.dtype(np.complex128),
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
