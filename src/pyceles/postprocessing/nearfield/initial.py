from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import j0, j1, jv
from tqdm.auto import tqdm

from pyceles._dtypes import as_supported_complex_dtype
from pyceles._optional import asnumpy, import_cupy
from pyceles.core.angular import (
    beam_axis_and_frame,
    is_uniform_periodic_azimuth,
    periodic_azimuthal_weights,
    trapezoidal_weights,
)
from pyceles.core.geometry_bounds import coincident_point_mask
from pyceles.core.radial import passive_wavenumber
from pyceles.core.sources import (
    BlochPlaneWave,
    DipoleCollection,
    DipoleSource,
    FinitePlaneSpectrumSource,
    GaussianBeam,
    LocalExpansionSource,
    PlaneWave,
    is_normal_incidence,
)
from pyceles.core.sources.dipole_fields import dipole_fields
from pyceles.core.sources.plane_wave import _plane_wave_geometry

from .scattered import compute_scattered_field

_SPECTRAL_PHASE_WORKSPACE_BYTES = 128 * 1024**2


@cache
def _gaussian_moment_kernel(compute: str, accum: str) -> Any:
    """Integrate three cylindrical harmonics in registers, one point per lane."""
    cp, _ = import_cupy()
    single = compute == "complex64"
    real = "float" if single else "double"
    suffix = "f" if single else ""
    wide = "float" if accum == "complex64" else "double"
    return cp.ElementwiseKernel(
        "float64 rho, float64 z, raw float64 kr, raw float64 kz, raw W weights",
        f"{accum} m0, {accum} m1, {accum} m2",
        f"""
        using Real = {real};
        using Sum = complex<{wide}>;
        Sum a(0, 0), b(0, 0), c(0, 0);
        for (long long j = 0; j < kr.size(); ++j) {{
            const Real q = kr[j] * rho;
            const Real f0 = j0{suffix}(q);
            const Real f1 = j1{suffix}(q);
            Real f2;
            if (fabs(q) < Real(1)) {{
                // J2(q) starts at q^2/8. Avoid cancellation in 2 J1/q - J0
                // and handle the axis without a division by zero.
                const Real t = q * q / Real(4);
                Real series = 1;
                #pragma unroll
                for (int n = {5 if single else 9}; n > 0; --n)
                    series = 1 - t * series / Real(n * (n + 2));
                f2 = t * series / Real(2);
            }} else {{
                f2 = Real(2) * f1 / q - f0;
            }}
            double sn, cs;
            sincos(kz[j] * z, &sn, &cs);
            const Sum phase(cs, sn);
            a += phase * (({wide})weights[3*j] * f0);
            b += phase * (({wide})weights[3*j+1] * f1);
            c += phase * (({wide})weights[3*j+2] * f2);
        }}
        m0 = a;
        m1 = b;
        m2 = c;
        """,
        "pyceles_gaussian_moments",
    )


def _gaussian_moments(
    rho: np.ndarray,
    z: np.ndarray,
    kr: np.ndarray,
    kz: np.ndarray,
    weights: np.ndarray,
    *,
    compute_dtype: np.dtype,
    accum_dtype: np.dtype,
    backend: str,
    show_progress: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the common J0, J1 and J2 integrals before Jones projection.

    Bessel values and weights use compute precision. Longitudinal phases
    are evaluated in double precision, and the moments use accum_dtype.
    The fused device launch has no angular-row progress subdivisions.
    """
    if str(backend).lower() == "cupy":
        cp, _ = import_cupy()
        kernel = _gaussian_moment_kernel(compute_dtype.name, accum_dtype.name)
        a, b, c = kernel(*(cp.asarray(v) for v in (rho, z, kr, kz, weights)))
        return asnumpy(a), asnumpy(b), asnumpy(c)

    a, b, c = np.zeros((3, len(rho)), dtype=accum_dtype)
    wide_weights = weights.astype(a.real.dtype, copy=False)
    for j in tqdm(range(len(kr)), desc="Initial field (polar angles)", disable=not show_progress):
        q = (kr[j] * rho).astype(weights.dtype, copy=False)
        phase = np.exp(1j * kz[j] * z).astype(accum_dtype, copy=False)
        a += phase * (wide_weights[j, 0] * j0(q))
        b += phase * (wide_weights[j, 1] * j1(q))
        c += phase * (wide_weights[j, 2] * jv(2, q))
    return a, b, c


def _compute_initial_field_gaussian_rotated_fast(
    field_points: np.ndarray,
    *,
    k: float,
    n_medium: complex,
    beam: GaussianBeam,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    show_progress: bool,
    backend: str,
    compute_dtype: np.dtype,
    accum_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Rotate tilted Gaussian beams to local +z, evaluate, rotate back."""
    pts = np.asarray(field_points, dtype=np.float64)
    fp = np.asarray(getattr(beam, "focal_point", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
    rel = pts - fp[None, :]

    if is_normal_incidence(float(beam.polar_angle)):
        local = rel
        rot_back = None
        prop_sign = float(np.sign(np.cos(float(beam.polar_angle))))
        polarization_azimuth = float(beam.azimuthal_angle)
    else:
        n0, u, v = beam_axis_and_frame(float(beam.polar_angle), float(beam.azimuthal_angle))
        q = np.stack([u, v, n0], axis=0)
        local = rel @ q.T
        rot_back = q
        prop_sign = 1.0
        polarization_azimuth = 0.0

    beta = np.asarray(polar_angles, dtype=float).reshape(-1)
    if beta.size < 2 or not is_uniform_periodic_azimuth(azimuthal_angles):
        return None
    width = float(beam.beam_width)
    if not np.isfinite(width) or width <= 0.0:
        return None

    # Integrate the azimuth analytically. The transverse harmonics have
    # weights 1 +/- |cos(beta)| and the longitudinal one has 2 sin(beta).
    sb, cb = np.sin(beta), np.cos(beta)
    scale = (k * width / 2.0) ** 2
    weight = float(beam.amplitude) * scale * np.abs(cb) * sb * trapezoidal_weights(beta)
    weight *= np.exp(-scale * sb**2)
    plus = 1.0 + np.abs(cb)
    real_dtype = np.float32 if compute_dtype == np.dtype(np.complex64) else np.float64
    weights = (weight[:, None] * np.column_stack((plus, 2 * sb, sb**2 / plus))).astype(real_dtype)
    active = (prop_sign * cb > 0) & np.any(weights != 0, axis=1)
    x, y, z = local.T
    rho = np.hypot(x, y)
    a, b, c = _gaussian_moments(
        rho,
        z,
        k * sb[active],
        k * cb[active],
        weights[active],
        compute_dtype=compute_dtype,
        accum_dtype=accum_dtype,
        backend=backend,
        show_progress=show_progress,
    )

    # The Jones vector enters only here. Both longitudinal terms vanish on
    # axis, as does the second harmonic, so no azimuth is needed there.
    ca, sa = np.cos(polarization_azimuth), np.sin(polarization_azimuth)
    te, tm = beam.jones_coefficients()
    px = prop_sign * tm * ca - te * sa
    py = prop_sign * tm * sa + te * ca
    cos_phi = np.divide(x, rho, out=np.zeros_like(x), where=rho != 0)
    sin_phi = np.divide(y, rho, out=np.zeros_like(y), where=rho != 0)
    cos2 = cos_phi**2 - sin_phi**2
    sin2 = 2 * cos_phi * sin_phi
    u = (px * cos2 + py * sin2) * c
    v = (py * cos2 - px * sin2) * c
    e = np.column_stack(
        (
            px * a + u,
            py * a - v,
            -1j * prop_sign * (px * cos_phi + py * sin_phi) * b,
        )
    )
    h = np.column_stack(
        (
            -prop_sign * (py * a + v),
            prop_sign * (px * a - u),
            1j * (py * cos_phi - px * sin_phi) * b,
        )
    )
    h *= n_medium
    if rot_back is not None:
        e, h = e @ rot_back, h @ rot_back
    return e.astype(accum_dtype, copy=False), h.astype(accum_dtype, copy=False)


def compute_initial_field(
    field_points: np.ndarray,
    *,
    k: complex,
    n_medium: complex,
    beam,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    batch_size: int = 2048,
    lut_dr: float = 0.0,
    show_progress: bool = True,
    force_general_initial_field: bool = False,
    backend: str = "numpy",
    compute_dtype: npt.DTypeLike = np.complex128,
    accum_dtype: npt.DTypeLike = np.complex128,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute incident E and Z0*H for the configured source.

    Plane-wave phases use double precision. The general spectral path uses
    compute_dtype for contractions and accum_dtype for angular-row sums of
    both fields; the magnetic material factor follows angular accumulation.
    ``lut_dr`` controls general local-multipole field tables; electric dipoles
    and plane waves use analytic fields without radial interpolation.
    """
    compute_dtype = as_supported_complex_dtype(compute_dtype, name="compute_dtype")
    accum_dtype = as_supported_complex_dtype(accum_dtype, name="accum_dtype")
    k_valid = passive_wavenumber(k)
    k = k_valid.real if k_valid.imag == 0 else k_valid
    if (
        (not bool(force_general_initial_field))
        and isinstance(beam, GaussianBeam)
        and k_valid.imag == 0
    ):
        fast = _compute_initial_field_gaussian_rotated_fast(
            field_points,
            k=k_valid.real,
            n_medium=complex(n_medium),
            beam=beam,
            polar_angles=np.asarray(polar_angles, float),
            azimuthal_angles=np.asarray(azimuthal_angles, float),
            show_progress=show_progress,
            backend=backend,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
        )
        if fast is not None:
            return fast

    return _compute_initial_field_general(
        field_points,
        k=k,
        n_medium=complex(n_medium),
        beam=beam,
        polar_angles=np.asarray(polar_angles, float),
        azimuthal_angles=np.asarray(azimuthal_angles, float),
        batch_size=int(batch_size),
        lut_dr=lut_dr,
        show_progress=show_progress,
        backend=backend,
        compute_dtype=compute_dtype,
        accum_dtype=accum_dtype,
    )


def _compute_initial_field_general(
    field_points: np.ndarray,
    *,
    k: complex,
    n_medium: complex,
    beam,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    batch_size: int,
    lut_dr: float,
    show_progress: bool,
    backend: str,
    compute_dtype: np.dtype,
    accum_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """General alpha-beta quadrature evaluator kept for flexible fallback paths."""
    pts = np.asarray(field_points, np.float64)
    n_medium_c = complex(n_medium)

    if isinstance(beam, (DipoleSource, DipoleCollection)):
        moments = (
            beam.dipole_moments() if isinstance(beam, DipoleSource) else beam.dipole_moments_array()
        )
        return dipole_fields(
            pts,
            beam.source_positions(),
            moments,
            k=k,
            k0=beam.angular_frequency(),
            backend=backend,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
            batch_size=batch_size,
        )

    if isinstance(beam, LocalExpansionSource):
        src_pos = np.asarray(beam.source_positions(), dtype=float).reshape(-1, 3)
        src_coeffs = np.asarray(beam.outgoing_coeffs(dtype=compute_dtype), dtype=compute_dtype)
        active = np.any(src_coeffs != 0, axis=1)
        src_pos, src_coeffs = src_pos[active], src_coeffs[active]
        hit = coincident_point_mask(pts, src_pos)
        has_hits = bool(np.any(hit))
        e, h = compute_scattered_field(
            pts,
            src_pos,
            src_coeffs,
            active_mask=~hit if has_hits else None,
            k=k,
            lmax=beam.outgoing_lmax,
            n_medium=n_medium_c,
            particle_distance_resolution=lut_dr,
            batch_size=int(batch_size),
            show_progress=show_progress,
            backend=backend,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
        )
        if has_hits:
            # The evaluator returns owned arrays; mark singular points
            # directly instead of copying both complete field arrays.
            e[hit] = np.nan + 0j
            h[hit] = np.nan + 0j
        return np.asarray(e, dtype=accum_dtype), np.asarray(h, dtype=accum_dtype)

    if isinstance(beam, (PlaneWave, BlochPlaneWave)):
        amp = complex(beam.amplitude)
        geometry = _plane_wave_geometry(beam, k=k)
        cb, sb = geometry.cos_beta, geometry.sin_beta
        alpha_pw = geometry.azimuth
        kvec = geometry.wavevector
        khat = kvec / complex(k)
        fp = np.asarray(geometry.reference_point, dtype=np.float64)
        ca = np.cos(alpha_pw)
        sa = np.sin(alpha_pw)
        vector_dtype = np.result_type(cb, sb, np.float64)
        ehat_te = np.array([-sa, ca, 0.0], dtype=vector_dtype)
        ehat_tm = np.array([cb * ca, cb * sa, -sb], dtype=np.result_type(vector_dtype, cb, sb))
        a_te, a_tm = beam.jones_coefficients()
        ehat = a_te * ehat_te + a_tm * ehat_tm
        hhat = np.cross(khat, ehat)

        phase = np.exp(1j * ((pts - fp[None, :]) @ kvec))
        e = amp * phase[:, None] * ehat[None, :]
        h = amp * phase[:, None] * (n_medium_c * hhat)[None, :]
        return e.astype(accum_dtype, copy=False), h.astype(accum_dtype, copy=False)

    if isinstance(beam, FinitePlaneSpectrumSource):
        spectrum_plane = beam.plane_spectrum()
        if spectrum_plane.k != k:
            raise ValueError("Plane boundary spectrum must match the field wavenumber")
        frame = beam.plane_frame()
        vectors = spectrum_plane.wavevectors() @ frame.T
        electric = spectrum_plane.electric_vectors() @ frame.T
        magnetic = np.cross(vectors / k, electric)
        weighted_fields = (
            np.concatenate((electric, magnetic), axis=-1) * spectrum_plane.weights[..., None]
        )
        e, h = _plane_wave_field(
            pts - beam.reference_point,
            wavevectors=tuple(vectors[..., axis] for axis in range(3)),
            weighted_fields=weighted_fields,
            batch_size=batch_size,
            show_progress=show_progress,
            backend=backend,
            compute_dtype=compute_dtype,
            accum_dtype=accum_dtype,
        )
        h *= n_medium_c
        return e, h

    if hasattr(beam, "angular_spectrum"):
        spectrum = beam.angular_spectrum(
            k=k,
            polar_angles=np.asarray(polar_angles, float),
            azimuthal_angles=np.asarray(azimuthal_angles, float),
        )
    else:
        raise TypeError(
            "Initial-field evaluation is unavailable for source type "
            f"{type(beam).__name__}. Supported initial-field sources are PlaneWave, BlochPlaneWave, "
            "local outgoing-expansion sources, finite-plane sources, and angular-spectrum sources."
        )

    spectrum.require_homogeneous_wavevectors(k)
    alpha_weights = periodic_azimuthal_weights(spectrum.alpha)

    beta = np.asarray(spectrum.beta, dtype=float)
    alpha = np.asarray(spectrum.alpha, dtype=float)
    coeff_te = np.asarray(spectrum.coeff_te, dtype=compute_dtype)
    coeff_tm = np.asarray(spectrum.coeff_tm, dtype=compute_dtype)

    sinb = np.sin(beta).astype(np.float64)
    cosb = np.cos(beta).astype(np.float64)
    beta_weights = trapezoidal_weights(beta).astype(np.float64)

    n_alpha = alpha.shape[0]

    sin_a = np.sin(alpha)[:, None]
    cos_a = np.cos(alpha)[:, None]
    sinb_row = sinb[None, :]
    cosb_row = cosb[None, :]

    weighted_beta = (sinb_row * beta_weights[None, :]).astype(compute_dtype, copy=False)
    w_te_all = coeff_te * weighted_beta
    w_tm_all = coeff_tm * weighted_beta

    ex_te = -sin_a
    ey_te = cos_a
    ez_te = np.zeros_like(ex_te)
    ex_tm = cosb_row * cos_a
    ey_tm = cosb_row * sin_a
    ez_tm = -sinb_row

    v_all = np.empty((n_alpha, beta.size, 6), dtype=compute_dtype)
    v_all[:, :, 0] = w_te_all * ex_te + w_tm_all * ex_tm
    v_all[:, :, 1] = w_te_all * ey_te + w_tm_all * ey_tm
    v_all[:, :, 2] = w_te_all * ez_te + w_tm_all * ez_tm
    # d cross e_phi = -e_theta; d cross e_theta = e_phi.
    v_all[:, :, 3] = -w_te_all * ex_tm + w_tm_all * ex_te
    v_all[:, :, 4] = -w_te_all * ey_tm + w_tm_all * ey_te
    v_all[:, :, 5] = -w_te_all * ez_tm + w_tm_all * ez_te
    v_all *= alpha_weights[:, None, None]
    e, h = _plane_wave_field(
        pts,
        wavevectors=(spectrum.kx, spectrum.ky, spectrum.kz),
        weighted_fields=v_all,
        batch_size=batch_size,
        show_progress=show_progress,
        backend=backend,
        compute_dtype=compute_dtype,
        accum_dtype=accum_dtype,
    )
    h *= n_medium_c
    return e, h


def _plane_wave_field(
    field_points: np.ndarray,
    *,
    wavevectors: tuple[np.ndarray, ...],
    weighted_fields: np.ndarray,
    batch_size: int,
    show_progress: bool,
    backend: str,
    compute_dtype: np.dtype,
    accum_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Contract vector densities and phases for either spectral measure."""
    pts = np.asarray(field_points, dtype=np.float64)
    v_all = np.asarray(weighted_fields, dtype=compute_dtype)
    kx_all, ky_all, kz_all = wavevectors
    n_alpha, n_radial = v_all.shape[:2]
    n_points = len(pts)
    e = np.zeros((n_points, 3), dtype=accum_dtype)
    h = np.zeros_like(e)
    if not n_radial:
        return e, h
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    # The argument, complex exponential input/output and compute-precision
    # phase may coexist. This is a soft tile target, not a total memory cap.
    bytes_per_pair = 3 * np.dtype(np.complex128).itemsize + compute_dtype.itemsize
    max_by_memory = max(1, _SPECTRAL_PHASE_WORKSPACE_BYTES // (n_radial * bytes_per_pair))
    batch_size_eff = min(int(batch_size), max_by_memory)

    if str(backend).lower() == "cupy":
        cupy, _ = import_cupy()
        compute_dtype_cp = (
            cupy.complex64 if compute_dtype == np.dtype(np.complex64) else cupy.complex128
        )
        accum_dtype_cp = (
            cupy.complex64 if accum_dtype == np.dtype(np.complex64) else cupy.complex128
        )
        pts_gpu = cupy.asarray(pts, dtype=cupy.float64)
        e_gpu = cupy.zeros((pts.shape[0], 3), dtype=accum_dtype_cp)
        h_gpu = cupy.zeros_like(e_gpu)
        alpha_iter: Iterable[int] = range(n_alpha)
        if show_progress:
            alpha_iter = tqdm(
                range(n_alpha),
                desc="Initial field (alpha)",
                total=n_alpha,
            )
        for ja in alpha_iter:
            active_beta = np.flatnonzero(np.any(v_all[ja] != 0, axis=-1))
            if active_beta.size == 0:
                continue
            kx = cupy.asarray(kx_all[ja, active_beta])
            ky = cupy.asarray(ky_all[ja, active_beta])
            kz = cupy.asarray(kz_all[ja, active_beta])
            v = cupy.asarray(v_all[ja, active_beta, :], dtype=compute_dtype_cp)
            for s in range(0, n_points, batch_size_eff):
                e_idx = min(n_points, s + batch_size_eff)
                p = pts_gpu[s:e_idx, :]
                phase_arg = (
                    p[:, 0, None] * kx[None, :]
                    + p[:, 1, None] * ky[None, :]
                    + p[:, 2, None] * kz[None, :]
                )
                phase = cupy.exp(1j * phase_arg).astype(compute_dtype_cp, copy=False)
                del phase_arg
                weighted = phase @ v
                del phase
                weighted_acc = weighted.astype(accum_dtype_cp, copy=False)
                e_gpu[s:e_idx, 0] += weighted_acc[:, 0]
                e_gpu[s:e_idx, 1] += weighted_acc[:, 1]
                e_gpu[s:e_idx, 2] += weighted_acc[:, 2]
                h_gpu[s:e_idx] += weighted_acc[:, 3:]
        return asnumpy(e_gpu).astype(accum_dtype, copy=False), asnumpy(h_gpu).astype(
            accum_dtype, copy=False
        )

    for ja in tqdm(
        range(n_alpha), desc="Initial field (alpha)", total=n_alpha, disable=not show_progress
    ):
        active_beta = np.flatnonzero(np.any(v_all[ja] != 0, axis=-1))
        if active_beta.size == 0:
            continue
        kx = kx_all[ja, active_beta]
        ky = ky_all[ja, active_beta]
        kz = kz_all[ja, active_beta]
        v = v_all[ja, active_beta, :]
        for s in range(0, n_points, batch_size_eff):
            e_idx = min(n_points, s + batch_size_eff)
            p = pts[s:e_idx, :]
            phase_arg = (
                p[:, 0, None] * kx[None, :]
                + p[:, 1, None] * ky[None, :]
                + p[:, 2, None] * kz[None, :]
            )
            phase = np.exp(1j * phase_arg).astype(compute_dtype, copy=False)
            del phase_arg
            weighted = phase @ v
            del phase
            weighted_acc = weighted.astype(accum_dtype, copy=False)
            e[s:e_idx, 0] += weighted_acc[:, 0]
            e[s:e_idx, 1] += weighted_acc[:, 1]
            e[s:e_idx, 2] += weighted_acc[:, 2]
            h[s:e_idx] += weighted_acc[:, 3:]

    return e, h


__all__ = ["compute_initial_field"]
