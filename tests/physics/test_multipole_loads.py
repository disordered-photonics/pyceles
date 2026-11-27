"""Independent field-stress checks of arbitrary multipole coefficient loads."""

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from numpy.testing import assert_allclose

from pyceles.core.indexing import n_modes, n_scalar
from pyceles.core.optical_mechanics import (
    prepare_load_contractions,
    prepare_surface_load_contractions,
)
from pyceles.core.svwf import expansion_fields


def _at_order(values, source_order, target_order):
    """Copy polarization blocks separately when padding or truncating."""
    result = np.zeros(n_modes(target_order), dtype=complex)
    count = n_scalar(min(source_order, target_order))
    result.reshape(2, -1)[:, :count] = values.reshape(2, -1)[:, :count]
    return result


def _field_stress(regular, outgoing, *, order, radius, k, host):
    # The field evaluator and this Cartesian traction use no load maps,
    # angular-momentum generators or finite-radius radial load factors.
    cosine, polar_weights = leggauss(20)
    phi = np.arange(40) * np.pi / 20
    transverse = np.sqrt(1 - cosine[:, None] ** 2)
    normals = np.stack(
        np.broadcast_arrays(transverse * np.cos(phi), transverse * np.sin(phi), cosine[:, None]),
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(polar_weights, len(phi)) * np.pi / 20 * radius**2
    points = radius * normals
    electric, magnetic = expansion_fields(
        points,
        centre=np.zeros(3),
        regular=regular,
        outgoing=outgoing,
        k=k,
        n=host,
        lmax=order,
    )
    eps = complex(host) ** 2
    energy = eps.real * np.sum(abs(electric) ** 2, axis=-1)
    energy += np.sum(abs(magnetic) ** 2, axis=-1)
    traction = (
        0.5
        * (
            eps.conjugate() * electric * np.sum(electric.conj() * normals, axis=-1)[:, None]
            + magnetic * np.sum(magnetic.conj() * normals, axis=-1)[:, None]
        ).real
        - 0.25 * energy[:, None] * normals
    )
    return weights @ traction, weights @ np.cross(points, traction)


@pytest.mark.parametrize("orders", [(1, 2), (3, 2), (2, 4), (0, 3), (3, 0)])
@pytest.mark.parametrize("host", [1.33, 1.33 + 0.08j])
def test_generic_coefficients_match_all_finite_boundary_load_components(orders, host):
    outgoing_order, regular_order = orders
    k = 4 * host / 1.33
    rng = np.random.default_rng(17)
    regular = rng.normal(size=n_modes(regular_order)) + 1j * rng.normal(size=n_modes(regular_order))
    outgoing = 0.2 * (
        rng.normal(size=n_modes(outgoing_order)) + 1j * rng.normal(size=n_modes(outgoing_order))
    )
    order = max(orders)
    padded_regular = _at_order(regular, regular_order, order)
    padded_outgoing = _at_order(outgoing, outgoing_order, order)
    for radius in (0.7, 1.2):
        maps = prepare_surface_load_contractions(
            outgoing_order,
            exciting_lmax=regular_order,
            radius=radius,
            wavelength=2 * np.pi * 1.33 / 4,
            n_medium=host,
        )
        actual = maps.apply(regular, outgoing)
        expected = _field_stress(
            padded_regular,
            padded_outgoing,
            order=order,
            radius=radius,
            k=k,
            host=host,
        )
        assert_allclose(actual[0], expected[0], rtol=2e-11, atol=2e-12)
        assert_allclose(actual[1], expected[1], rtol=2e-11, atol=2e-12)
        if complex(host).imag == 0 and outgoing_order > 0:
            # In a lossless host, regular degrees beyond L+1 add no enclosing
            # load. Missing regular degrees in this fixture have zero amplitude.
            lossless = prepare_load_contractions(outgoing_order).apply(
                _at_order(regular, regular_order, outgoing_order + 1),
                outgoing,
                k=float(np.real(k)),
                n_medium=host,
            )
            assert_allclose(lossless[0], expected[0], rtol=2e-11, atol=2e-12)
            assert_allclose(lossless[1], expected[1], rtol=2e-11, atol=2e-12)
