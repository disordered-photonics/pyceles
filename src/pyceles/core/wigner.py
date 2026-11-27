"""Wigner angular-momentum coefficients used by translation and rotation kernels.

This deterministic CPU implementation is used during preparation. Translation
tables generally have moderate degree; local field/gradient reception also
couples high-degree native responses to fixed receiving ranks one and two.

Implementation notes
--------------------
- Uses balanced log-factorial Racah terms and compensated summation for
  `wigner_3j`, without separately reconstructing a potentially overflowing
  factorial prefactor.
- `wigner_3j` is cached with `functools.cache` because translation-table calls
  revisit a constrained integer domain.
- `wigner_d` stays uncached here; rotation matrices cache at the block level
  because their keys include Euler angles from a continuous domain.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from scipy.special import eval_jacobi


def _triangle(l1: int, l2: int, l3: int) -> bool:
    """Triangle-condition check for angular-momentum coupling."""
    return abs(l1 - l2) <= l3 <= (l1 + l2)


def _log_factorial(n: int) -> float:
    """Return `log(n!)` for non-negative integer `n`."""

    if n < 0:
        raise ValueError("factorial arguments must be non-negative")
    return math.lgamma(n + 1)


# NOTE:
# This cache is intentionally unbounded. Here, wigner_3j is called only
# by translation-table assembly with CELES-style mode-coupling constraints:
# l1 and l2 come from mode indices (1..lmax), l3 is p or p-1, and m values are
# tied to those modes (including m3 = -m1-m2 in the translated convention).
# So reachable tuples are a constrained subset of all integers, not arbitrary.
# If many distinct lmax values are explored in one long process, call
# clear_caches() between runs to release memory.
@cache
def wigner_3j(l1: int, l2: int, l3: int, m1: int, m2: int, m3: int) -> float:
    """Compute the Wigner 3j symbol (l1 l2 l3; m1 m2 m3) for integer arguments."""

    l1 = int(l1)
    l2 = int(l2)
    l3 = int(l3)
    m1 = int(m1)
    m2 = int(m2)
    m3 = int(m3)

    if (m1 + m2 + m3) != 0:
        return 0.0
    if any(abs(m) > l for m, l in ((m1, l1), (m2, l2), (m3, l3))):
        return 0.0
    if not _triangle(l1, l2, l3):
        return 0.0
    # Exact selection rule, not a tolerance-based truncation. Besides avoiding
    # a cancelling Racah sum, this keeps dense reference translation tables
    # consistent with the parity-packed GPU tables.
    if m1 == m2 == m3 == 0 and (l1 + l2 + l3) % 2:
        return 0.0

    # phase (-1)^(l1-l2-m3)
    phase = -1.0 if ((l1 - l2 - m3) % 2) else 1.0

    a = l1 + l2 - l3
    b = l1 - l2 + l3
    c = -l1 + l2 + l3
    d = l1 + l2 + l3 + 1
    if min(a, b, c) < 0:
        return 0.0

    log_delta = 0.5 * (
        _log_factorial(a) + _log_factorial(b) + _log_factorial(c) - _log_factorial(d)
    )
    log_m = 0.5 * (
        _log_factorial(l1 + m1)
        + _log_factorial(l1 - m1)
        + _log_factorial(l2 + m2)
        + _log_factorial(l2 - m2)
        + _log_factorial(l3 + m3)
        + _log_factorial(l3 - m3)
    )

    kmin = max(0, l2 - l3 - m1, l1 - l3 + m2)
    kmax = min(l1 + l2 - l3, l1 - m1, l2 + m2)
    if kmin > kmax:
        return 0.0

    terms = []
    log_prefactor = log_delta + log_m
    for k in range(kmin, kmax + 1):
        denom_args = [
            k,
            (l1 + l2 - l3 - k),
            (l1 - m1 - k),
            (l2 + m2 - k),
            (l3 - l2 + m1 + k),
            (l3 - l1 - m2 + k),
        ]
        if min(denom_args) < 0:
            continue
        log_denom = sum(_log_factorial(arg) for arg in denom_args)
        sign = -1.0 if (k % 2) else 1.0
        # Combine factorial scales before exponentiation. The separately
        # reconstructed prefactor can overflow even for a bounded 3j symbol.
        terms.append(sign * math.exp(log_prefactor - log_denom))

    return phase * math.fsum(terms)


def wigner_d(l: int, m: int, m_prime: int, beta: float) -> float:
    """Return the real Wigner small-`d` coefficient `d^l_{m,m'}(beta)`.

    A Jacobi polynomial avoids the large alternating factorial sum. Combine
    the factorial normalization and half-angle powers before exponentiation;
    the SVWF rotation layer supplies its own basis-phase conversion. The
    polynomial form is Eq. 10 of Wang et al., Phys. Rev. C 106, 054320 (2022).
    """

    l = int(l)
    m = int(m)
    m_prime = int(m_prime)
    beta = float(beta)
    if l < 0:
        raise ValueError("l must be non-negative.")
    if abs(m) > l or abs(m_prime) > l:
        return 0.0

    mu, nu = abs(m - m_prime), abs(m + m_prime)
    degree = l - max(abs(m), abs(m_prime))
    log_scale = 0.5 * (
        math.lgamma(degree + 1)
        - math.lgamma(degree + mu + 1)
        + math.lgamma(degree + mu + nu + 1)
        - math.lgamma(degree + nu + 1)
    )
    c_half = math.cos(0.5 * beta)
    s_half = math.sin(0.5 * beta)
    for base, power in ((s_half, mu), (c_half, nu)):
        if power:
            if base == 0:
                return 0.0
            log_scale += power * math.log(abs(base))
    phase = -1.0 if max(m - m_prime, 0) % 2 else 1.0
    phase *= math.copysign(1, s_half) ** mu * math.copysign(1, c_half) ** nu
    return float(phase * math.exp(log_scale) * eval_jacobi(degree, mu, nu, math.cos(beta)))


def wigner_D(l: int, m: int, m_prime: int, alpha: float, beta: float, gamma: float) -> complex:
    """Return the Wigner-`D` coefficient in the CELES / Doicu rotation convention."""

    l = int(l)
    m = int(m)
    m_prime = int(m_prime)
    alpha = float(alpha)
    beta = float(beta)
    gamma = float(gamma)

    if m >= 0 and m_prime >= 0:
        delta = 1
    elif m >= 0 and m_prime < 0:
        delta = (-1) ** m_prime
    elif m < 0 and m_prime >= 0:
        delta = (-1) ** m
    else:
        delta = (-1) ** (m + m_prime)

    return complex(
        ((-1) ** (m + m_prime))
        * np.exp(1j * m * alpha)
        * delta
        * wigner_d(l, m, m_prime, beta)
        * np.exp(1j * m_prime * gamma)
    )


def clear_caches() -> None:
    """Clear process-global Wigner caches."""

    wigner_3j.cache_clear()
