from __future__ import annotations

import numpy as np
import pytest
from _periodic_reference import translation_contraction_tensor
from scipy.sparse import csr_matrix

import pyceles as pcl
from pyceles.core.indexing import iter_modes, n_modes
from pyceles.core.periodic.directsum import periodic_direct_sum_block
from pyceles.core.periodic.structural import (
    apply_structural_sums_to_vector,
    block_from_structural_sums,
    blocks_from_structural_sums,
    direct_structural_sums_2d,
    free_space_structural_sums,
    periodic_direct_structural_block,
    rectangular_projection_data,
    sparse_translation_contraction,
    square_projection_data,
)
from pyceles.core.translation import (
    _translation_ab5_table_cached,
    translation_ab5_table,
    translation_block_rect,
)


@pytest.mark.parametrize("orders", [(1, 5), (5, 1)])
def test_rectangular_structural_projection_matches_free_space_action(orders):
    out, inc = orders
    degree = out + inc
    k = 1.3 + 0.02j
    displacement = np.array([3.1, -2.0, 0.7])
    rng = np.random.default_rng(16)
    outgoing = rng.normal(size=n_modes(inc)) + 1j * rng.normal(size=n_modes(inc))

    rectangular_projection_data.cache_clear()
    _translation_ab5_table_cached.cache_clear()
    p, m, indptr, columns, entries = rectangular_projection_data(out, inc)
    assert _translation_ab5_table_cached.cache_info().currsize == 0
    projection = csr_matrix((entries, columns, indptr), shape=(len(p) * n_modes(out), n_modes(inc)))
    sums = free_space_structural_sums(max_degree=degree, k=k, displacement=displacement)
    actual = sums[p, m] @ (projection @ outgoing).reshape(len(p), -1)
    expected = translation_block_rect(out, inc, k, displacement) @ outgoing
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)


def test_free_space_structural_sums_retain_nearly_axial_angular_channel():
    # The p=1, m=1 angular function is sqrt(3)/2 sin(theta).
    # Compare against a closed-form outgoing h_1, not another translation builder.
    delta = np.array([1e-9, 0.0, 10.0])
    radius = np.linalg.norm(delta)
    k = 1.1 + 0.01j
    z = k * radius
    h1 = -np.exp(1j * z) / z * (1 + 1j / z)
    expected = h1 * np.sqrt(3.0) / 2 * delta[0] / radius
    actual = free_space_structural_sums(max_degree=1, k=k, displacement=delta)[1, 2]
    assert abs(expected) > 0
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=0)


@pytest.mark.parametrize("k", [0.01, 0.01 + 0.003j])
def test_finite_image_blocks_preserve_bloch_phase_under_cell_representative_changes(k):
    lattice = pcl.RectangularLattice2D(430, 470)
    destination, source = np.array([38.0, 19.0, 24.0]), np.array([-27.0, -13.0, -35.0])
    q = np.array([0.0012, -0.0007])
    shift = lattice.lattice_vector(2, -1)
    phase = np.exp(1j * (q @ shift[:2]))
    kwargs = dict(
        lmax=2,
        k=k,
        lattice=lattice,
        k_parallel=q,
        window=1,
        ab5=translation_ab5_table(2, dtype=np.complex128),
    )
    for block in (periodic_direct_sum_block, periodic_direct_structural_block):
        reference = block(destination=destination, source=source, **kwargs)
        moved_destination = block(destination=destination + shift, source=source, **kwargs)
        moved_source = block(destination=destination, source=source + shift, **kwargs)
        np.testing.assert_allclose(moved_destination, reference * phase, rtol=3e-14, atol=3e-14)
        np.testing.assert_allclose(moved_source, reference / phase, rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize(
    ("destination", "source"),
    [
        (
            np.array([38.0, 19.0, 24.0], dtype=float),
            np.array([-27.0, -13.0, -35.0], dtype=float),
        ),
        (
            np.array([42.0, 11.0, 8.0], dtype=float),
            np.array([-31.0, -17.0, 8.0], dtype=float),
        ),
    ],
)
def test_direct_structural_block_matches_finite_image_sum(
    destination: np.ndarray,
    source: np.ndarray,
) -> None:
    lattice = pcl.RectangularLattice2D(ax=430.0, ay=470.0)
    k_parallel = np.array([0.0012, -0.0007], dtype=float)
    lmax = 2
    k = 2.0 * np.pi / 550.0
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)

    expected = periodic_direct_sum_block(
        lmax=lmax,
        k=k,
        destination=destination,
        source=source,
        lattice=lattice,
        k_parallel=k_parallel,
        window=1,
        ab5=ab5,
        dtype=np.complex128,
    )
    actual = periodic_direct_structural_block(
        lmax=lmax,
        k=k,
        destination=destination,
        source=source,
        lattice=lattice,
        k_parallel=k_parallel,
        window=1,
        ab5=ab5,
        dtype=np.complex128,
    )

    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)


def test_direct_structural_block_matches_self_image_sum() -> None:
    lattice = pcl.RectangularLattice2D(ax=360.0, ay=390.0)
    position = np.array([17.0, -29.0, 41.0], dtype=float)
    k_parallel = np.array([-0.0009, 0.0016], dtype=float)
    lmax = 2
    k = 2.0 * np.pi / 620.0
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)

    expected = periodic_direct_sum_block(
        lmax=lmax,
        k=k,
        destination=position,
        source=position,
        lattice=lattice,
        k_parallel=k_parallel,
        window=1,
        ab5=ab5,
        dtype=np.complex128,
        exclude_zero_shift=True,
    )
    actual = periodic_direct_structural_block(
        lmax=lmax,
        k=k,
        destination=position,
        source=position,
        lattice=lattice,
        k_parallel=k_parallel,
        window=1,
        ab5=ab5,
        dtype=np.complex128,
        exclude_zero_shift=True,
    )

    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)


def test_complex_k_structural_block_matches_finite_image_sum() -> None:
    lattice = pcl.RectangularLattice2D(ax=430.0, ay=470.0)
    destination = np.array([38.0, 19.0, 24.0], dtype=float)
    source = np.array([-27.0, -13.0, -35.0], dtype=float)
    k_parallel = np.array([0.0012, -0.0007], dtype=float)
    lmax = 2
    k = 2.0 * np.pi / 550.0 * (1.0 + 0.1j)
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)

    expected = periodic_direct_sum_block(
        lmax=lmax,
        k=k,
        destination=destination,
        source=source,
        lattice=lattice,
        k_parallel=k_parallel,
        window=1,
        ab5=ab5,
        dtype=np.complex128,
    )
    actual = periodic_direct_structural_block(
        lmax=lmax,
        k=k,
        destination=destination,
        source=source,
        lattice=lattice,
        k_parallel=k_parallel,
        window=1,
        ab5=ab5,
        dtype=np.complex128,
    )

    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)


@pytest.mark.reference
def test_complex_k_structural_channels_match_treams_references() -> None:
    """Low-order structural channels agree with TREAMS for a passive complex k."""
    lattice = pcl.RectangularLattice2D(ax=1.1, ay=1.1)
    k = 1.1 + 1.3j
    k_parallel = np.array([0.13, -0.17], dtype=float)
    references = {
        (0, 0): -0.13162341341421477 - 0.5398330001188543j,
        (1, -1): 1.3245766329564208 + 0.6402455593103076j,
        (1, 1): -1.1970171347512775 + 0.8803182169972379j,
        (2, 0): 5.884788872029801 - 8.570711128291595j,
        (2, 2): 5.832078669350794 + 10.336326471419452j,
        (4, -4): -1918.5385476714225 + 1235.6102993165173j,
        (4, 4): -519.9602098672777 - 2221.507886170242j,
    }

    actual = direct_structural_sums_2d(
        lmax=2,
        k=k,
        destination=np.array([-0.23, 0.14, 0.0]),
        source=np.zeros(3),
        lattice=lattice,
        k_parallel=k_parallel,
        window=12,
    )

    # TREAMS lattice.lsumsw2d uses h_l Y_lm at r + R. The same Bloch phase
    # with pyceles's displacement d - R uses d=-r. CELES P_l^|m| differs
    # from Y_lm by sqrt(2*pi), plus TREAMS's Condon sign for positive m.
    for (degree, order), treams_value in references.items():
        normalization = np.sqrt(2.0 * np.pi)
        if order > 0 and order % 2:
            normalization *= -1.0
        np.testing.assert_allclose(
            actual[degree, order + 4],
            normalization * treams_value,
            rtol=1e-8,
            atol=1e-8,
        )


@pytest.mark.reference
def test_complex_k_vertical_structural_channels_match_treams() -> None:
    """Noncoplanar channels match TREAMS sums in the same SVWF normalization."""
    modes = ((0, 0), (1, -1), (1, 1), (2, 0), (2, 2), (4, -4), (4, 4))
    # Infinite lattice sums, converted from TREAMS's spherical harmonics.
    expected = np.asarray(
        [
            0.1140686385453382 - 0.7923951778392783j,
            0.3506809780661142 + 0.21718978043930304j,
            0.40117163386175303 - 0.18939109915826058j,
            -1.7682307709286018 + 3.2492187050691816j,
            0.5180381396866833 + 1.3991014628741036j,
            -18.69200533427095 + 18.085309890809814j,
            0.08065627987504802 - 25.139478290848793j,
        ]
    )
    actual = direct_structural_sums_2d(
        lmax=2,
        k=1.1 + 1.3j,
        destination=np.asarray([-0.23, 0.14, 0.4]),
        source=np.zeros(3),
        lattice=pcl.RectangularLattice2D(1.1, 1.1),
        k_parallel=np.asarray([0.13, -0.17]),
        window=16,
    )

    np.testing.assert_allclose(
        [actual[degree, order + 4] for degree, order in modes],
        expected,
        rtol=5e-10,
        atol=2e-10,
    )


def test_structural_block_rejects_incompatible_table_shape() -> None:
    ab5 = translation_ab5_table(1, dtype=np.complex128)

    with pytest.raises(ValueError, match="structural_sums"):
        block_from_structural_sums(
            lmax=1,
            structural_sums=np.zeros((2, 5), dtype=np.complex128),
            ab5=ab5,
        )


def test_apply_structural_sums_to_vector_matches_dense_blocks() -> None:
    lmax = 2
    nm = n_modes(lmax)
    order = 2 * lmax
    rng = np.random.default_rng(1234)
    sums = (
        rng.normal(size=(3, order + 1, 2 * order + 1))
        + 1j * rng.normal(size=(3, order + 1, 2 * order + 1))
    ).astype(np.complex128)
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)
    vector = (rng.normal(size=nm) + 1j * rng.normal(size=nm)).astype(np.complex128)

    expected = np.vstack(
        [
            block_from_structural_sums(
                lmax=lmax,
                structural_sums=sums[i],
                ab5=ab5,
                dtype=np.complex128,
            )
            @ vector
            for i in range(sums.shape[0])
        ]
    )

    actual = apply_structural_sums_to_vector(
        lmax=lmax,
        structural_sums=sums,
        ab5=ab5,
        vector=vector,
        dtype=np.complex128,
    )

    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=3e-15)


def test_batched_structural_blocks_match_single_block_assembly() -> None:
    lmax = 2
    order = 2 * lmax
    rng = np.random.default_rng(4321)
    sums = (
        rng.normal(size=(4, order + 1, 2 * order + 1))
        + 1j * rng.normal(size=(4, order + 1, 2 * order + 1))
    ).astype(np.complex128)
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)
    expected = np.zeros((sums.shape[0], n_modes(lmax), n_modes(lmax)), dtype=np.complex128)
    for d in range(sums.shape[0]):
        for _tau_dst, _l_dst, m_dst, dst_idx in iter_modes(lmax):
            for _tau_src, _l_src, m_src, src_idx in iter_modes(lmax):
                expected[d, dst_idx, src_idx] = np.sum(
                    ab5[dst_idx, src_idx, :] * sums[d, :, m_src - m_dst + order]
                )
    actual = blocks_from_structural_sums(
        lmax=lmax,
        structural_sums=sums,
        ab5=ab5,
        dtype=np.complex128,
    )

    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=3e-15)


@pytest.mark.parametrize("lmax", [1, 2, 3, 4, 6])
def test_sparse_translation_contraction_matches_dense_valid_channels(lmax: int) -> None:
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)
    dense = translation_contraction_tensor(lmax=lmax, ab5=ab5)
    order = 2 * lmax
    compact = np.concatenate(
        [dense[:, :, degree, order - degree : order + degree + 1] for degree in range(order + 1)],
        axis=2,
    )
    row_ptr, input_modes, channels, values = sparse_translation_contraction(
        lmax=lmax,
        ab5=ab5,
        dtype=np.complex128,
    )
    reconstructed = np.zeros_like(compact)
    for output_mode in range(n_modes(lmax)):
        start = int(row_ptr[output_mode])
        stop = int(row_ptr[output_mode + 1])
        reconstructed[output_mode, input_modes[start:stop], channels[start:stop]] = values[
            start:stop
        ]
    np.testing.assert_array_equal(reconstructed, compact)


@pytest.mark.parametrize("lmax", [1, 3, 5])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_single_block_and_square_projection_match_dense_reference(lmax, dtype):
    rng = np.random.default_rng(128)
    nm, order = n_modes(lmax), 2 * lmax
    ab5 = translation_ab5_table(lmax, dtype=np.complex128)
    sums = rng.normal(size=(4, order + 1, 2 * order + 1)) + 1j * rng.normal(
        size=(4, order + 1, 2 * order + 1)
    )
    # Physical structural tables have only |m| <= p channels.
    for degree in range(order + 1):
        sums[:, degree, : order - degree] = 0
        sums[:, degree, order + degree + 1 :] = 0
    sums = sums.astype(dtype)
    vector = (rng.normal(size=(nm, 3)) + 1j * rng.normal(size=(nm, 3))).astype(dtype)
    receiver = (rng.normal(size=(4, nm, 3)) + 1j * rng.normal(size=(4, nm, 3))).astype(dtype)
    dense = translation_contraction_tensor(lmax=lmax, ab5=ab5, dtype=dtype)
    blocks = np.einsum("apm,ijpm->aij", sums, dense, optimize=True)
    p, m, indptr, inputs, values = square_projection_data(lmax=lmax, ab5=ab5, dtype=dtype)
    projection = csr_matrix((values, inputs, indptr), shape=(len(p) * nm, nm))
    actual = np.stack(
        [
            block_from_structural_sums(lmax=lmax, structural_sums=s, ab5=ab5, dtype=dtype)
            for s in sums
        ]
    )
    projected = (projection @ vector).reshape(len(p), nm, 3)
    forward = np.einsum("av,vir->air", sums[:, p, m], projected)
    adjoint = np.conjugate(
        projection.T
        @ np.einsum("av,air->vir", sums[:, p, m], receiver.conj()).reshape(len(p) * nm, 3)
    )
    tol = 100 * np.finfo(np.empty((), dtype=dtype).real.dtype).eps
    np.testing.assert_allclose(actual, blocks, rtol=tol, atol=tol)
    np.testing.assert_allclose(forward, blocks @ vector, rtol=tol, atol=tol)
    np.testing.assert_allclose(
        adjoint, np.einsum("aij,air->jr", blocks.conj(), receiver), rtol=tol, atol=tol
    )
    assert forward.dtype == adjoint.dtype == np.dtype(dtype)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_structural_projection_batched_actions(dtype):
    from pyceles.core.periodic.structural import StructuralProjection

    lmax = 3
    nm, order = n_modes(lmax), 2 * lmax
    rng = np.random.default_rng(42)
    ab5 = translation_ab5_table(lmax)
    sums = rng.normal(size=(2, 4, order + 1, 2 * order + 1)) + 1j * rng.normal(
        size=(2, 4, order + 1, 2 * order + 1)
    )
    x = (rng.normal(size=(2, nm, 3)) + 1j * rng.normal(size=(2, nm, 3))).astype(dtype)
    z = (rng.normal(size=(4, nm, 3)) + 1j * rng.normal(size=(4, nm, 3))).astype(dtype)
    dense = translation_contraction_tensor(lmax=lmax, ab5=ab5, dtype=dtype)
    blocks = np.einsum("sdpm,ijpm->sdij", sums.astype(dtype), dense)
    action = StructuralProjection.build(lmax=lmax, ab5=ab5, dtype=dtype)
    packed = action.pack(sums)
    assembly = StructuralProjection.build(lmax=lmax, ab5=ab5, dtype=dtype, block_layout=True)
    tol = 2e-5 if dtype == np.complex64 else 2e-13
    np.testing.assert_allclose(assembly.blocks(packed), blocks, rtol=tol, atol=tol)
    np.testing.assert_allclose(
        action.forward(packed, x), np.einsum("sdij,sjr->dir", blocks, x), rtol=tol, atol=tol
    )
    np.testing.assert_allclose(
        action.transpose(packed, z.conj()).conj(),
        np.einsum("sdij,dir->sjr", blocks.conj(), z),
        rtol=tol,
        atol=tol,
    )
