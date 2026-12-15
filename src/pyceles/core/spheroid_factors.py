"""Laurent-regularized radial products for homogeneous spheroid EBCM.

Only the regular part is needed in the spheroidal integral identities;
these are not pointwise replacements for outgoing spherical waves.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from math import ceil, prod

import numpy as np

_DComplex = tuple[Decimal, Decimal]


def _decimal_complex(value: complex) -> _DComplex:
    z = complex(value)
    return Decimal.from_float(z.real), Decimal.from_float(z.imag)


def _multiply(a: _DComplex, b: _DComplex) -> _DComplex:
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def _l1(a: _DComplex) -> Decimal:
    return abs(a[0]) + abs(a[1])


def _positive_coefficients(n: int, k: int, s: complex, terms: int) -> list[_DComplex]:
    """Coefficients of F+ in x^2, for even n-k >= 4, in the active context.

    Expand chi_n = x*y_n and psi_k = x*j_k by their Taylor/Laurent
    series. Project out negative powers before evaluating any size parameter.
    The irregular Riccati function is chi_n(x) = x*y_n(x).
    """
    first = (n - k - 2) // 2
    last = first + terms - 1
    gamma = [Decimal(-prod(range(1, 2 * n, 2)))]
    for a in range(1, last + 1):
        gamma.append(gamma[-1] / (2 * a * (2 * n - 2 * a + 1)))
    beta = Decimal(1) / prod(range(1, 2 * k + 2, 2))
    index = _decimal_complex(s)
    index2 = _multiply(index, index)
    power = (Decimal(1), Decimal(0))
    for _ in range(k + 1):
        power = _multiply(power, index)
    weighted_beta: list[_DComplex] = []
    for b in range(last + 1):
        if b:
            beta = -beta / (2 * b * (2 * k + 2 * b + 1))
            power = _multiply(power, index2)
        weighted_beta.append((beta * power[0], beta * power[1]))
    return [
        (
            sum((gamma[a] * weighted_beta[q - a][0] for a in range(q + 1)), Decimal(0)),
            sum((gamma[a] * weighted_beta[q - a][1] for a in range(q + 1)), Decimal(0)),
        )
        for q in range(first, last + 1)
    ]


def _evaluate_positive_series(
    n: int, k: int, s: complex, x: np.ndarray, terms: int, digits: int
) -> tuple[np.ndarray, bool]:
    """Evaluate the whole seed polynomial, checking an observed tail band."""
    with localcontext() as ctx:
        ctx.prec = digits
        coefficients = _positive_coefficients(n, k, s, terms)
        values = np.empty(x.shape, dtype=np.complex128)
        quiet = True
        for i, size in enumerate(x):
            z = _decimal_complex(complex(size))
            z2 = _multiply(z, z)
            value = (Decimal(0), Decimal(0))
            for coefficient in reversed(coefficients):
                real, imag = _multiply(value, z2)
                value = real + coefficient[0], imag + coefficient[1]
            # Use absolute contributions, not a possibly cancelling tail sum.
            radius2 = z[0] * z[0] + z[1] * z[1]
            tail = sum(
                (_l1(coefficients[j]) * radius2**j for j in range(terms - 16, terms)),
                Decimal(0),
            )
            quiet &= tail <= Decimal("1e-28") + Decimal("1e-22") * _l1(value)
            values[i] = complex(float(value[0]), float(value[1]))
    return values, bool(quiet)


def _positive_series(n: int, k: int, s: complex, x: np.ndarray) -> np.ndarray:
    """Seed F+ with precision and truncation refinement.

    The x-independent coefficients are prepared once per seed row, then the
    polynomial is evaluated at all nodes. Evaluating in the same extended
    precision also avoids cancellation of alternating terms at large |x|.
    The two-refinement check is empirical, not a rigorous tail enclosure.
    """
    scale = float(np.max(np.abs(x))) * (1.0 + abs(s))
    terms = max(48, ceil(2 * scale) + 32)
    digits = max(64, 2 * n + ceil(2 * scale) + 32)
    previous: np.ndarray | None = None
    previous_quiet = False
    while terms <= 2048 and digits <= 4096:
        values, quiet = _evaluate_positive_series(n, k, s, x, terms, digits)
        if (
            previous is not None
            and quiet
            and previous_quiet
            and np.all(np.isfinite(values))
            and np.array_equal(values, previous)
        ):
            return values
        previous, previous_quiet = values, quiet
        terms += max(16, terms // 4)
        digits += 32
    raise ArithmeticError(
        f"Spheroid F+ seed did not converge for n={n}, k={k}; "
        "size/order exceeds the qualified radial-series regime."
    )


def regularized_irregular_products(
    chi: np.ndarray, psi: np.ndarray, s: complex, x: np.ndarray
) -> np.ndarray:
    """Return F+/x on the even-parity domain, without forming singular terms.

    The shallow region needs no Laurent subtraction. Seed the last row of
    the remaining region by the positive series, then sweep fixed n-k
    diagonals downwards (Eq. 51, scheme c). Division by x commutes with
    this recurrence, so the existing EBCM derivative identities can read
    these products directly.
    """
    highest = chi.shape[1] - 1
    products = np.zeros((highest + 1, highest + 1, x.size), dtype=np.complex128)
    for k in range(highest + 1):
        for n in range(k % 2, min(k + 2, highest) + 1, 2):
            products[n, k] = chi[:, n] * psi[:, k]
    for k in range(highest % 2, highest - 3, 2):
        products[highest, k] = _positive_series(highest, k, s, x) / x
    for difference in range(4, highest + 1, 2):
        for n in range(highest - 1, difference - 1, -1):
            k = n - difference
            products[n, k] = (2 * k + 3) / (s * (2 * n + 1)) * (
                products[n + 1, k + 1] + products[n - 1, k + 1]
            ) - products[n, k + 2]
    if not np.all(np.isfinite(products)):
        raise ArithmeticError("Nonfinite regularized spheroid radial products.")
    return products
