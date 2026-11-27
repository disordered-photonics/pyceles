import math
from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from pyceles.core.wigner import wigner_3j, wigner_d

pytestmark = pytest.mark.reference


@pytest.mark.parametrize("degree", [1, 3, 8, 32, 64])
@pytest.mark.parametrize("angle", [-0.7, np.pi / 2])
def test_wigner_rotation_matches_independent_generator_exponential(degree, angle):
    projections = np.arange(-degree, degree + 1)
    ladder = np.sqrt((degree - projections[:-1]) * (degree + projections[:-1] + 1)) / 2
    # exp(-i*beta*Jy), assembled from angular-momentum ladder elements, shares
    # neither Jacobi polynomials nor the factorial summation with wigner_d.
    reference = expm(angle * (np.diag(ladder, 1) - np.diag(ladder, -1)))
    actual = np.array([[wigner_d(degree, m, n, angle) for n in projections] for m in projections])
    assert_allclose(actual, reference, rtol=0, atol=2e-12)
    assert_allclose(actual.T @ actual, np.eye(2 * degree + 1), rtol=0, atol=2e-12)


@pytest.mark.parametrize("degree", [64, 128])
def test_high_order_rotation_has_finite_exact_endpoints(degree):
    assert wigner_d(degree, degree, degree, 0) == 1
    for m in (-degree, -1, 0, 1, degree):
        for n in (-degree, -1, 0, 1, degree):
            assert wigner_d(degree, m, n, 0) == pytest.approx(float(m == n), abs=2e-12)
            expected = (-1) ** (degree - m) if n == -m else 0
            assert wigner_d(degree, m, n, np.pi) == pytest.approx(expected, abs=2e-12)


@pytest.mark.parametrize("j", [32, 64, 96, 128])
def test_high_degree_low_rank_wigner_coefficients_keep_factorial_scales_balanced(j):
    # Closed Clebsch--Gordan identities. The final values are bounded even
    # when reconstructing their separate factorial prefactor would overflow.
    for m in (-j, -j + 1, j - 1, j):
        expected0 = (-1) ** (j - m) / math.sqrt(2 * j + 1)
        expected1 = (-1) ** (j + m - 1) * m / math.sqrt(j * (j + 1) * (2 * j + 1))
        assert wigner_3j(j, 0, j, m, 0, -m) == pytest.approx(expected0, rel=3e-12, abs=0.0)
        assert wigner_3j(j, 1, j, m, 0, -m) == pytest.approx(expected1, rel=3e-12, abs=0.0)


@pytest.mark.parametrize("j", [2, 3, 8, 32, 96, 128])
def test_wigner_rank_two_matches_diagonal_quadrupole_identity(j: int) -> None:
    # The diagonal rank-two tensor is proportional to 3*m**2-j*(j+1).
    # Its normalization follows from https://dlmf.nist.gov/34.3.iv;
    # this closed polynomial does not repeat the Racah summation.
    denominator = math.sqrt((2 * j - 1) * j * (j + 1) * (2 * j + 1) * (2 * j + 3))
    projections = {-j, -j + 1, -(j // 2), -1, 0, 1, j // 2, j - 1, j}
    # Scale absolute error by the unit Clebsch--Gordan bound. In particular,
    # j=3, m=+/-2 are genuine cancellation zeros, not selection-rule zeros.
    tolerance = 3e-12 / math.sqrt(2 * j + 1)
    for m in sorted(projections):
        expected = (-1) ** (j - m) * (3 * m**2 - j * (j + 1)) / denominator
        assert wigner_3j(j, 2, j, m, 0, -m) == pytest.approx(expected, rel=0.0, abs=tolerance)


@pytest.mark.parametrize("j1,j2,total_m", [(1, 1, 0), (2, 3, 1), (3, 4, 0), (4, 3, -2)])
def test_low_order_clebsch_gordan_coupling_is_orthonormal(j1: int, j2: int, total_m: int) -> None:
    # Fixed-total-m change of angular-momentum basis; https://dlmf.nist.gov/34.3.iv.
    # Only a small admissible block is needed, rather than a Cartesian product.
    projections = range(max(-j1, total_m - j2), min(j1, total_m + j2) + 1)
    rows = [
        [
            math.sqrt(2 * degree + 1) * wigner_3j(j1, j2, degree, m1, total_m - m1, -total_m)
            for m1 in projections
        ]
        for degree in range(max(abs(j1 - j2), abs(total_m)), j1 + j2 + 1)
    ]
    for left, row in enumerate(rows):
        for right, other in enumerate(rows):
            overlap = math.fsum(a * b for a, b in zip(row, other, strict=True))
            assert overlap == pytest.approx(float(left == right), rel=0.0, abs=1e-12)


@pytest.mark.parametrize(
    "degrees,orders",
    [
        ((1, 2, 2), (1, 0, -1)),
        ((2, 3, 4), (2, -1, -1)),
        ((3, 4, 5), (3, -2, -1)),
    ],
)
def test_wigner_permutation_and_projection_reversal_phases(
    degrees: tuple[int, int, int], orders: tuple[int, int, int]
) -> None:
    # Even/odd permutations and simultaneous sign reversal:
    # https://dlmf.nist.gov/34.3.ii. Both even and odd degree sums are covered.
    reference = wigner_3j(*degrees, *orders)
    assert reference != 0.0
    phase = (-1) ** sum(degrees)
    for permutation in permutations(range(3)):
        odd = (
            sum(
                permutation[left] > permutation[right]
                for left in range(3)
                for right in range(left + 1, 3)
            )
            % 2
        )
        expected = (phase if odd else 1) * reference
        j = tuple(degrees[index] for index in permutation)
        m = tuple(orders[index] for index in permutation)
        assert wigner_3j(*j, *m) == pytest.approx(expected, rel=1e-12, abs=0.0)
        reversed_m = tuple(-value for value in m)
        assert wigner_3j(*j, *reversed_m) == pytest.approx(phase * expected, rel=1e-12, abs=0.0)


def test_wigner_known_values():
    # (1 1 0; 0 0 0) = -1/sqrt(3)
    v = wigner_3j(1, 1, 0, 0, 0, 0)
    target = -1.0 / math.sqrt(3.0)
    # Host-float64 path should achieve ~1e-12 easily.
    assert abs(v - target) < 1e-12

    # selection rule (m sum != 0) => 0
    assert wigner_3j(1, 1, 1, 1, 0, 0) == 0.0


@pytest.mark.parametrize("l1", range(1, 7))
@pytest.mark.parametrize("l2", range(1, 7))
def test_wigner_zero_m_odd_perimeter_is_exact_zero(l1: int, l2: int) -> None:
    for l3 in range(abs(l1 - l2), l1 + l2 + 1):
        if (l1 + l2 + l3) % 2:
            assert wigner_3j(l1, l2, l3, 0, 0, 0) == 0.0


def test_wigner_odd_perimeter_with_nonzero_m_is_not_removed() -> None:
    assert wigner_3j(1, 1, 1, 1, -1, 0) == pytest.approx(1.0 / math.sqrt(6.0))
