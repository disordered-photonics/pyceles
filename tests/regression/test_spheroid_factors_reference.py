"""Published EBCM efficiency reference (Somerville et al., JQSRT 123, Table 2)."""

import numpy as np
import pytest

from pyceles.core.spheroid_ebcm import spheroid_tmatrix_block

pytestmark = [pytest.mark.reference, pytest.mark.slow]


def test_prolate_fplus_matches_published_orientation_average():
    # Model 1, h=4, k*c=10.079368, relative index 1.55+0.01i.
    # The efficiencies use the equal-surface-area sphere radius, not the
    # equal-volume sphere or the circumscribing sphere.
    c = 10.079368
    a = c / 4
    e = np.sqrt(1 - (a / c) ** 2)
    radius2 = a * a / 2 * (1 + c / (a * e) * np.arcsin(e))
    T = spheroid_tmatrix_block(32, 1.0, a, c, 1.55 + 0.01j, n_theta=200)
    qsca = 2 * np.vdot(T, T).real / radius2
    qext = -2 * np.trace(T).real / radius2
    np.testing.assert_allclose(qsca, 3.21290554203156, rtol=1e-12)
    np.testing.assert_allclose(qext, 3.36721292620922, rtol=1e-12)


def test_absorbing_prolate_particle_matches_published_orientation_average():
    # Table 1A: equal-surface-area normalization for the host wavelength.
    a, c, n_medium = 10.0, 200.0, 1.33
    k = 2 * np.pi * n_medium / 2560
    eccentricity = np.sqrt(1 - (a / c) ** 2)
    radius2 = a * a / 2 * (1 + c / (a * eccentricity) * np.arcsin(eccentricity))
    T = spheroid_tmatrix_block(32, k, a, c, np.sqrt(-318 + 48.5j), n_medium, n_theta=250)
    qsca = 2 * np.vdot(T, T).real / (k * k * radius2)
    qext = -2 * np.trace(T).real / (k * k * radius2)
    np.testing.assert_allclose(qsca, 2.91644692910476, rtol=1e-10)
    np.testing.assert_allclose(qext, 18.6590264036833, rtol=1e-10)
