"""Shared CUDA source for regular and outgoing spherical vector waves."""

from typing import Literal

import numpy as np

from pyceles.core.indexing import index_vswf
from pyceles.core.spherical import _legendre_scalar_tables

RadialBasis = Literal["outgoing", "regular", "layered"]


def _real_literal(value: float) -> str:
    return f"({float(value):.17g})"


def _angular_recurrence_source(lmax: int) -> str:
    """Emit the CELES-normalized angular recurrence with scalar constants inlined."""
    lmax = int(lmax)
    stride = lmax + 1
    a0, b0, c_mm, a_lm, b_lm = _legendre_scalar_tables(lmax)
    lines = [
        f"REAL zonal[{stride}];",
        f"REAL pi_lm[{stride * stride}] = {{(REAL)0}};",
        f"REAL tau_lm[{stride * stride}] = {{(REAL)0}};",
        f"REAL pprime0[{stride}] = {{(REAL)0}};",
        f"zonal[0] = (REAL){_real_literal(np.sqrt(2.0) / 2.0)};",
    ]
    if lmax >= 1:
        lines.extend(
            [
                f"zonal[1] = (REAL){_real_literal(np.sqrt(3.0 / 2.0))} * ct;",
                f"pprime0[1] = (REAL){_real_literal(np.sqrt(3.0))} * zonal[0];",
                f"tau_lm[{stride}] = -st * pprime0[1];",
            ]
        )
    for l in range(1, lmax):
        lp1 = l + 1
        idx = lp1 * stride
        coeff = np.sqrt((2 * lp1 + 1.0) / (2 * lp1 - 1.0))
        lines.extend(
            [
                f"zonal[{lp1}] = (REAL){_real_literal(a0[l])} * ct * zonal[{l}] "
                f"- (REAL){_real_literal(b0[l])} * zonal[{l - 1}];",
                f"pprime0[{lp1}] = (REAL){_real_literal(lp1 * coeff)} * zonal[{l}] "
                f"+ (REAL){_real_literal(coeff)} * ct * pprime0[{l}];",
                f"tau_lm[{idx}] = -st * pprime0[{lp1}];",
            ]
        )
    lines.append("REAL st_pow = (REAL)1;")
    for m in range(1, lmax + 1):
        idx = m * stride + m
        lines.extend(
            [
                f"pi_lm[{idx}] = (REAL){_real_literal(c_mm[m])} * st_pow;",
                f"tau_lm[{idx}] = (REAL){m} * ct * pi_lm[{idx}];",
            ]
        )
        for l in range(m, lmax):
            lp1 = l + 1
            idx_next = lp1 * stride + m
            idx_cur = l * stride + m
            idx_prev = (l - 1) * stride + m
            tau_coeff = (lp1 + m) * np.sqrt(
                (2 * lp1 + 1.0) * (lp1 - m) / ((2 * lp1 - 1.0) * (lp1 + m))
            )
            lines.extend(
                [
                    f"pi_lm[{idx_next}] = (REAL){_real_literal(a_lm[l, m])} * ct * "
                    f"pi_lm[{idx_cur}] - (REAL){_real_literal(b_lm[l, m])} * pi_lm[{idx_prev}];",
                    f"tau_lm[{idx_next}] = (REAL){lp1} * ct * pi_lm[{idx_next}] "
                    f"- (REAL){_real_literal(tau_coeff)} * pi_lm[{idx_cur}];",
                ]
            )
        lines.append("st_pow *= st;")
    return "\n                ".join(lines)


def _mode_accumulation_source(lmax: int, basis: RadialBasis) -> str:
    """Contract signed orders, then apply radial factors once per degree."""
    degrees = []
    for l in range(1, lmax + 1):
        a0 = index_vswf(l, 0, 1, lmax)
        b0 = index_vswf(l, 0, 2, lmax)
        idx = l * (lmax + 1)
        pref = _real_literal(1 / np.sqrt(2 * l * (l + 1)))
        if basis != "outgoing":
            # Regular factors already include the analytic limits at kr = 0.
            factors = f"""
                const long long i = (long long){3 * (l - 1)} * n_pairs + pair;
                const ACC_COMPLEX h = ACC_COMPLEX(samples[i]) * (ACC_REAL){pref};
                const ACC_COMPLEX radial = ACC_COMPLEX(samples[i + n_pairs]) *
                    (ACC_REAL){pref} * (ACC_REAL){l * (l + 1)};
                const ACC_COMPLEX d = ACC_COMPLEX(samples[i + 2 * n_pairs]) * (ACC_REAL){pref};
            """
        else:
            factors = f"""
                const int i = {l} * n_r + radial_i0;
                const REAL lo = (REAL)1 - radial_frac;
                const ACC_COMPLEX h_l(
                    lo * h_re[i] + radial_frac * h_re[i+1],
                    lo * h_im[i] + radial_frac * h_im[i+1]);
                const ACC_COMPLEX d_l(
                    lo * d_re[i] + radial_frac * d_re[i+1],
                    lo * d_im[i] + radial_frac * d_im[i+1]);
                const ACC_COMPLEX h = h_l * (ACC_REAL){pref};
                const ACC_COMPLEX d = (d_l / kr) * (ACC_REAL){pref};
                const ACC_COMPLEX radial = (h_l / kr) * (ACC_REAL){pref} * (ACC_REAL){l * (l + 1)};
            """
        # Only a layered sphere needs independent M and N radial triples.
        if basis == "layered":
            factors += f"""
                const long long j = i + {3 * lmax}LL * n_pairs;
                const ACC_COMPLEX h_n = ACC_COMPLEX(samples[j]) * (ACC_REAL){pref};
                const ACC_COMPLEX radial_n = ACC_COMPLEX(samples[j + n_pairs]) *
                    (ACC_REAL){pref} * (ACC_REAL){l * (l + 1)};
                const ACC_COMPLEX d_n = ACC_COMPLEX(samples[j + 2 * n_pairs]) * (ACC_REAL){pref};
            """
        else:
            factors += "const ACC_COMPLEX h_n = h, radial_n = radial, d_n = d;"
        degrees.append(f"""
            {{
                const long long ia = (long long){a0} * n_sources + source_idx;
                const long long ib = (long long){b0} * n_sources + source_idx;
                const ACC_COMPLEX a0(coeffs[ia]), b0(coeffs[ib]);
                ACC_COMPLEX ap = a0 * (ACC_REAL)zonal[{l}], bp = b0 * (ACC_REAL)zonal[{l}];
                ACC_COMPLEX at = a0 * (ACC_REAL)tau_lm[{idx}], bt = b0 * (ACC_REAL)tau_lm[{idx}];
                ACC_COMPLEX ai(0, 0), bi(0, 0);
                // P and tau are even in m. The i*m*pi term uses the difference.
                #pragma unroll
                for (int m = 1; m <= {l}; ++m) {{
                    const long long offset = (long long)m * n_sources;
                    const ACC_COMPLEX phase = phase_pos[m];
                    const ACC_COMPLEX a_plus = ACC_COMPLEX(coeffs[ia + offset]) * phase;
                    const ACC_COMPLEX a_minus = ACC_COMPLEX(coeffs[ia - offset]) * conj(phase);
                    const ACC_COMPLEX b_plus = ACC_COMPLEX(coeffs[ib + offset]) * phase;
                    const ACC_COMPLEX b_minus = ACC_COMPLEX(coeffs[ib - offset]) * conj(phase);
                    const ACC_REAL pi_v = pi_lm[{idx} + m];
                    const ACC_REAL tau_v = tau_lm[{idx} + m];
                    const ACC_REAL p = st * pi_v;
                    const ACC_COMPLEX impi(0, m * pi_v);
                    const ACC_COMPLEX a_even = a_plus + a_minus;
                    const ACC_COMPLEX b_even = b_plus + b_minus;
                    ap += a_even * p;
                    bp += b_even * p;
                    at += a_even * tau_v;
                    bt += b_even * tau_v;
                    ai += (a_plus - a_minus) * impi;
                    bi += (b_plus - b_minus) * impi;
                }}
                {factors}
                e_r += radial_n * bp;
                e_theta += h * ai + d_n * bt;
                e_phi += d_n * bi - h * at;
                if (magnetic) {{
                    h_r += radial * ap;
                    h_theta += h_n * bi + d * at;
                    h_phi += d * ai - h_n * bt;
                }}
            }}""")
    return "".join(degrees)


def svwf_contraction_source(lmax: int, *, basis: RadialBasis) -> str:
    """Emit the signed-order contraction and one Cartesian rotation per pair."""
    return f"""
            {_angular_recurrence_source(int(lmax))}

            ACC_COMPLEX phase_pos[{int(lmax) + 1}];
            phase_pos[0] = ACC_COMPLEX((ACC_REAL)1, (ACC_REAL)0);
            const ACC_COMPLEX phase_unit((ACC_REAL)cos_phi, (ACC_REAL)sin_phi);
            #pragma unroll
            for (int m = 1; m <= {int(lmax)}; ++m) {{
                phase_pos[m] = phase_pos[m - 1] * phase_unit;
            }}
            ACC_COMPLEX e_r(0, 0), e_theta(0, 0), e_phi(0, 0);
            ACC_COMPLEX h_r(0, 0), h_theta(0, 0), h_phi(0, 0);
            {_mode_accumulation_source(lmax, basis)}

            // All degrees of this source share a single spherical frame.
            ex += e_r * (ACC_REAL)erx + e_theta * (ACC_REAL)etx + e_phi * (ACC_REAL)epx;
            ey += e_r * (ACC_REAL)ery + e_theta * (ACC_REAL)ety + e_phi * (ACC_REAL)epy;
            ez += e_r * (ACC_REAL)erz + e_theta * (ACC_REAL)etz;
            if (magnetic) {{
                hx += h_r * (ACC_REAL)erx + h_theta * (ACC_REAL)etx + h_phi * (ACC_REAL)epx;
                hy += h_r * (ACC_REAL)ery + h_theta * (ACC_REAL)ety + h_phi * (ACC_REAL)epy;
                hz += h_r * (ACC_REAL)erz + h_theta * (ACC_REAL)etz;
            }}
    """
