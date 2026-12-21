"""Shared normalized Legendre and azimuthal recurrences for CUDA translations."""

from __future__ import annotations

from typing import Any

import numpy as np

from pyceles.core.spherical import _legendre_scalar_tables


def _translation_legendre_coefficients(max_degree: int, dtype: Any = np.float64) -> np.ndarray:
    """Pack canonical angular recurrences for native finite translations."""
    degree = int(max_degree)
    a0, b0, diagonal, a, b = _legendre_scalar_tables(degree)
    rows, columns = np.tril_indices(degree + 1)
    alpha = a[rows, columns]
    beta = b[rows, columns]
    zonal = columns == 0
    alpha[zonal] = a0[rows[zonal]]
    beta[zonal] = b0[rows[zonal]]
    if degree:
        alpha[0] = np.sqrt(3.0)  # P_1^0 from P_0^0; the CPU special-cases this step.
    return np.asarray(np.concatenate((diagonal, alpha, beta)), dtype=dtype)


_TRANSLATION_RADIAL_SUM_SOURCE = r"""
// Same-polarization angular coefficients are real and cross-polarization
// coefficients are imaginary. Accumulate their real multipliers before
// applying the common azimuthal phase and the cross term's factor of i.
template <typename Real>
__device__ __forceinline__ complex<Real> translation_radial_sum(
    int pair, int abs_dm, const int* offsets, const int* starts, const int* counts,
    const Real* weights, const Real* plm, const Real* h_re, const Real* h_im
) {
    const int base = offsets[pair], start = starts[pair];
    Real re = 0, im = 0;
    for (int ip = 0; ip < counts[pair]; ++ip) {
        const int p = start + 2 * ip;
        const Real v = weights[base + ip] * plm[p * (p + 1) / 2 + abs_dm];
        re += v * h_re[p];
        im += v * h_im[p];
    }
    return complex<Real>(re, im);
}
"""


_TRANSLATION_AZIMUTH_SOURCE = r"""
// Positive powers of (x + i y)/rho suffice. On the axis every nonzero
// order vanishes in the Legendre factor. Restart for each displacement.
template <int Orders, typename Accum, typename Real>
__device__ __forceinline__ void translation_azimuth_powers(
    Accum x, Accum y, Accum rho, Real* cosine, Real* sine
) {
    const Accum u = rho > 0 ? x / rho : 1;
    const Accum v = rho > 0 ? y / rho : 0;
    Accum cm = 1, sm = 0;
    #pragma unroll
    for (int m = 0; m < Orders; ++m) {
        cosine[m] = cm;
        sine[m] = sm;
        const Accum next = cm * u - sm * v;
        sm = sm * u + cm * v;
        cm = next;
    }
}
"""


# CELES/Doicu normalized P_l^m, without the Condon--Shortley phase.
# One thread owns one m column, so no inter-thread recurrence dependency exists.
# This avoids cancellation between large monomial coefficients at high l.
_TRANSLATION_LEGENDRE_COLUMN_SOURCE = r"""
template <typename Real>
__device__ void translation_legendre_from_power(
    const int m, const int max_degree, const Real ct, const Real st_power,
    const Real* coefficients, Real* values
) {
    const int n = max_degree + 1;
    const int triangle = n * (n + 1) / 2;
    Real current = coefficients[m] * st_power;
    values[m * (m + 1) / 2 + m] = current;
    Real previous = Real(0);
    for (int l = m; l < max_degree; ++l) {
        const int index = l * (l + 1) / 2 + m;
        const Real a = coefficients[n + index];
        const Real b = coefficients[n + triangle + index];
        const Real next = a * ct * current - b * previous;
        values[(l + 1) * (l + 2) / 2 + m] = next;
        previous = current;
        current = next;
    }
}

// MLFMM assigns columns to independent lanes. A pairwise lane owns all
// columns and can instead carry sin(theta)^m from the preceding column.
template <typename Real>
__device__ void translation_legendre_column(
    const int m, const int max_degree, const Real ct, const Real st,
    const Real* coefficients, Real* values
) {
    Real st_power = Real(1);
    for (int j = 0; j < m; ++j) st_power *= st;
    translation_legendre_from_power(m, max_degree, ct, st_power, coefficients, values);
}
"""
