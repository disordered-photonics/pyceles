"""Canonical basis-conversion helpers for SVWF/PVWF workflows."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from tqdm.auto import tqdm

from .angular import periodic_azimuthal_weights, trapezoidal_weights
from .fourier_plane import FourierPlaneSpectrum
from .indexing import iter_modes, n_modes
from .plane_wave_spectrum import PlaneWaveSpectrum
from .radial import passive_wavenumber
from .spherical import spherical_functions_trigon
from .svwf_rotation import svwf_rotation_matrix

if TYPE_CHECKING:
    from .sources import AngularSpectrumSource


def plane_wave_basis(
    *,
    k: complex,
    k_parallel: np.ndarray,
    kz: complex | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return TE/TM vectors and H factors, broadcasting leading wavevector axes.

    The final `k_parallel` axis contains x/y components; preceding axes
    broadcast against `kz`. Scalar wavevectors return vectors of shape (3,).
    """
    kpar = np.asarray(k_parallel, dtype=float)
    kx, ky, kz = np.broadcast_arrays(
        kpar[..., 0], kpar[..., 1], np.asarray(kz, dtype=np.complex128)
    )
    alpha = np.arctan2(ky, kx)
    ca, sa = np.cos(alpha), np.sin(alpha)
    kp = np.hypot(kx, ky)
    sb = kp / complex(k)
    cb = kz / complex(k)

    e_te = np.stack((-sa, ca, np.zeros_like(alpha)), axis=-1).astype(np.complex128, copy=False)
    e_tm = np.stack((cb * ca, cb * sa, -sb), axis=-1)
    khat = np.stack((sb * ca, sb * sa, cb), axis=-1)
    h_te = np.cross(khat, e_te)
    h_tm = np.cross(khat, e_tm)
    return e_te, e_tm, h_te, h_tm


# Arbitrary user angular grids now reach this cache from both backends.
# Limit the number of retained grids; this is not a byte-level memory cap.
@lru_cache(maxsize=8)
def _cached_pwp_conversion_tables(
    lmax: int, alpha_bytes: bytes, beta_bytes: bytes, dtype_str: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cache only the forward angular factors on real, double-precision grids."""
    alpha = np.frombuffer(alpha_bytes, dtype=np.float64)
    beta = np.frombuffer(beta_bytes, dtype=np.float64)
    ctype = np.dtype(dtype_str)
    lmax_i = int(lmax)
    Nm = n_modes(lmax_i)

    cb = np.cos(beta)
    sb = np.sin(beta)
    PI, TAU = spherical_functions_trigon(cb, sb, lmax_i, xp=np)

    B_te = np.zeros((Nm, beta.size), dtype=ctype)
    B_tm = np.zeros((Nm, beta.size), dtype=ctype)
    m_of_mode = np.zeros((Nm,), dtype=np.int32)
    for tau, l, m, n in iter_modes(lmax_i):
        m_of_mode[n] = m
        B_te[n, :] = transformation_coefficients(PI, TAU, tau, l, m, pol=1, dagger=False)
        B_tm[n, :] = transformation_coefficients(PI, TAU, tau, l, m, pol=2, dagger=False)

    eima = np.exp(1j * alpha[:, None] * m_of_mode[None, :]).astype(ctype, copy=False)
    return B_te, B_tm, eima


def _pwp_angular_tables(
    lmax: int, alpha: np.ndarray, beta: np.ndarray, dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _cached_pwp_conversion_tables(
        lmax,
        np.asarray(alpha, dtype=float).tobytes(),
        np.asarray(beta, dtype=float).tobytes(),
        dtype.str,
    )


def _pwp_wavevectors(
    k: complex, alpha: np.ndarray, beta: np.ndarray, *, xp: Any = np
) -> tuple[Any, Any, Any]:
    """Build the canonical real-angle grid in double precision for both backends."""
    value = passive_wavenumber(k)
    wavenumber = value.real if value.imag == 0 else value
    # Transfer only the one-dimensional factors when expanding on device.
    transverse = xp.asarray(wavenumber * np.sin(beta[None, :]))
    kx = transverse * xp.asarray(np.cos(alpha[:, None]))
    ky = transverse * xp.asarray(np.sin(alpha[:, None]))
    return kx, ky, xp.broadcast_to(xp.asarray(wavenumber * np.cos(beta)), kx.shape)


def transformation_coefficients(
    pilm: np.ndarray,
    taulm: np.ndarray,
    tau: int,
    l: int,
    m: int,
    pol: int,
    dagger: bool,
) -> np.ndarray:
    """Transformation coefficient between PVWF and SVWF bases.

    Parameters
    ----------
    tau
        SVWF polarization index (`1`=M, `2`=N).
    pol
        PVWF polarization index (`1`=TE, `2`=TM).
    dagger
        If True, returns the adjoint-side coefficient (`B^dagger`), otherwise
        the forward-side coefficient (`B`).
    """
    ifac = (-1j) if dagger else (1j)
    mabs = abs(int(m))
    spher_fun = taulm[l, mabs] if int(tau) == int(pol) else int(m) * pilm[l, mabs]
    return np.asarray(
        -1
        / (ifac ** (l + 1))
        / np.sqrt(2 * l * (l + 1))
        * (ifac * (pol == 1) + (pol == 2))
        * spher_fun,
        dtype=np.result_type(spher_fun, np.complex128),
    )


def pwp_to_svwf_regular(
    positions: np.ndarray,
    lmax: int,
    *,
    k: complex,
    spectrum: PlaneWaveSpectrum,
    dtype: npt.DTypeLike = np.complex128,
) -> np.ndarray:
    """Project one TE/TM plane-wave spectrum to regular SVWF coefficients."""
    pos = np.asarray(positions, dtype=float)
    lmax = int(lmax)
    Ns = pos.shape[0]
    Nm = n_modes(lmax)
    ctype = np.dtype(dtype)

    spectrum.require_homogeneous_wavevectors(k)

    alpha = spectrum.alpha
    beta = spectrum.beta
    gte = np.asarray(spectrum.coeff_te, dtype=ctype)
    gtm = np.asarray(spectrum.coeff_tm, dtype=ctype)
    kx = spectrum.kx
    ky = spectrum.ky
    kz = spectrum.kz

    # For real angles the angular functions are real. The dagger convention
    # conjugates only the factors of i and the azimuthal phase. This identity
    # does not extend to the complex directions of a Fourier plane.
    te, tm, azimuth = _pwp_angular_tables(lmax, alpha, beta, ctype)
    Bdag_pol1, Bdag_pol2 = te.conj(), tm.conj()
    wa = periodic_azimuthal_weights(alpha)
    wb = trapezoidal_weights(beta) * np.sin(beta)

    aI = np.zeros((Ns, Nm), dtype=ctype)
    for ia, _alpha_a in enumerate(alpha):
        if wa[ia] == 0.0:
            continue
        gte_row = gte[ia, :]
        gtm_row = gtm[ia, :]
        active_beta = np.flatnonzero((gte_row != 0) | (gtm_row != 0))
        if active_beta.size == 0:
            continue

        phase = np.exp(
            1j
            * (
                pos[:, 0][:, None] * kx[ia, active_beta][None, :]
                + pos[:, 1][:, None] * ky[ia, active_beta][None, :]
                + pos[:, 2][:, None] * kz[ia, active_beta][None, :]
            )
        )

        g1 = gte_row[active_beta][None, :] * Bdag_pol1[:, active_beta]
        g2 = gtm_row[active_beta][None, :] * Bdag_pol2[:, active_beta]
        mode_beta = (g1 + g2) * wb[active_beta][None, :]

        weight_row = azimuth[ia].conj() * wa[ia]
        contrib = phase @ mode_beta.T
        aI += contrib * weight_row[None, :]

    return np.asarray(4.0 * aI, dtype=ctype)


def fourier_plane_to_svwf_regular(
    positions: np.ndarray,
    lmax: int,
    *,
    spectrum: FourierPlaneSpectrum,
    polar_angle: float = 0.0,
    azimuthal_angle: float = 0.0,
    dtype: npt.DTypeLike = np.complex128,
) -> np.ndarray:
    """Project a finite-plane boundary at plane-frame receiver positions.

    Complex direction cosines enter the analytic SVWF transformation without
    conjugation. Tangential TM density becomes e_theta density through k/kz.
    Rotate the coefficients from the plane frame into lab CELES ordering and
    cast only after this setup calculation in double precision.
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    ct, st = spectrum.kz / spectrum.k, spectrum.q / spectrum.k
    pi, tau = spherical_functions_trigon(ct, st, int(lmax), xp=np)
    bte = np.empty((n_modes(lmax), len(st)), dtype=np.complex128)
    btm = np.empty_like(bte)
    orders = np.empty(len(bte), dtype=int)
    for mode, degree, order, index in iter_modes(lmax):
        orders[index] = order
        bte[index] = transformation_coefficients(pi, tau, mode, degree, order, 1, dagger=True)
        btm[index] = transformation_coefficients(pi, tau, mode, degree, order, 2, dagger=True)
    vectors, weights = spectrum.wavevectors(), spectrum.weights
    gtm = spectrum.coeff_tm * spectrum.k / spectrum.kz
    out = np.zeros((len(pos), len(bte)), dtype=np.complex128)
    for ia, alpha in enumerate(spectrum.alpha):
        active = (weights[ia] != 0) & ((spectrum.coeff_te[ia] != 0) | (gtm[ia] != 0))
        phase = np.exp(1j * (pos @ vectors[ia, active].T))
        coefficients = (
            bte[:, active] * spectrum.coeff_te[ia, active] + btm[:, active] * gtm[ia, active]
        ) * weights[ia, active]
        out += (phase @ coefficients.T) * np.exp(-1j * orders * alpha)
    if (polar_angle, azimuthal_angle) != (0.0, 0.0):
        out = out @ svwf_rotation_matrix(lmax, 0.0, -polar_angle, -azimuthal_angle)
    return np.asarray(4 * out, dtype=np.dtype(dtype))


def angular_spectrum_to_svwf_regular(
    positions: np.ndarray,
    lmax: int,
    source: AngularSpectrumSource,
    *,
    k: complex,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    dtype: npt.DTypeLike = np.complex128,
) -> np.ndarray:
    """Project any angular-spectrum source to regular SVWF coefficients."""
    spectrum = source.angular_spectrum(
        k=k,
        polar_angles=np.asarray(polar_angles, dtype=float),
        azimuthal_angles=np.asarray(azimuthal_angles, dtype=float),
    )
    return pwp_to_svwf_regular(
        positions,
        lmax,
        k=k,
        spectrum=spectrum,
        dtype=dtype,
    )


def _svwf_to_pwp_common(
    positions: np.ndarray,
    coeffs: np.ndarray,
    *,
    k: complex,
    lmax: int,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    prefactor: float,
    dtype: npt.DTypeLike = np.complex128,
    show_progress: bool = False,
) -> PlaneWaveSpectrum:
    """Shared SVWF->PWP kernel used by regular/outgoing conversion helpers."""
    ctype = np.dtype(dtype)
    positions = np.asarray(positions, dtype=float)
    coeffs = np.asarray(coeffs, dtype=ctype)
    beta = np.asarray(polar_angles, dtype=float).reshape(-1)
    alpha = np.asarray(azimuthal_angles, dtype=float).reshape(-1)

    Ns = positions.shape[0]
    if coeffs.shape != (Ns, n_modes(lmax)):
        raise ValueError("coeffs must have shape (Ns, Nm)")
    active = np.any(coeffs != 0, axis=1)
    positions, coeffs = positions[active], coeffs[active]
    Ns = len(positions)

    Nb = beta.size
    Na = alpha.size

    kx, ky, kz = _pwp_wavevectors(k, alpha, beta)
    B_te, B_tm, eima = _pwp_angular_tables(lmax, alpha, beta, ctype)

    coeff_te = np.zeros((Na, Nb), dtype=ctype)
    coeff_tm = np.zeros((Na, Nb), dtype=ctype)

    sphere_iter: Iterable[int] = range(Ns)
    if show_progress:
        sphere_iter = tqdm(sphere_iter, desc="Far field (SVWF->PWP)")

    for jS in sphere_iter:
        rj = positions[jS]
        phase = np.asarray(np.exp(-1j * (rj[0] * kx + rj[1] * ky + rj[2] * kz)), dtype=ctype)
        cj = coeffs[jS, :]
        beima = eima * cj[None, :]
        coeff_te += np.asarray((beima @ B_te) * phase * prefactor, dtype=ctype)
        coeff_tm += np.asarray((beima @ B_tm) * phase * prefactor, dtype=ctype)

    return PlaneWaveSpectrum(alpha, beta, kx, ky, kz, coeff_te, coeff_tm)


def svwf_outgoing_to_pwp(
    positions: np.ndarray,
    coeffs: np.ndarray,
    *,
    k: complex,
    lmax: int,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    dtype: npt.DTypeLike = np.complex128,
    show_progress: bool = False,
) -> PlaneWaveSpectrum:
    """Convert outgoing SVWFs to real-angle TE/TM angular amplitudes.

    Positions are relative to the reference origin. At origin + R*d,
    E_s ~ exp(i*k*R)/(k*R) * F(d), where
    F = -2*pi*i*(coeff_te*e_phi + coeff_tm*e_theta) in CELES conventions.
    Moving the reference origin by delta multiplies F by exp(i*k*d.delta).

    The amplitude is defined for passive complex k, but lossless power and
    cross-section normalization do not apply in an absorbing host.
    """
    return _svwf_to_pwp_common(
        positions,
        coeffs,
        k=k,
        lmax=lmax,
        polar_angles=polar_angles,
        azimuthal_angles=azimuthal_angles,
        prefactor=1.0 / (2.0 * np.pi),
        dtype=dtype,
        show_progress=show_progress,
    )


def svwf_regular_to_pwp(
    positions: np.ndarray,
    coeffs: np.ndarray,
    *,
    k: complex,
    lmax: int,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    dtype: npt.DTypeLike = np.complex128,
    show_progress: bool = False,
) -> PlaneWaveSpectrum:
    """Convert regular SVWF coefficients to TE/TM plane-wave spectrum."""
    return _svwf_to_pwp_common(
        positions,
        coeffs,
        k=k,
        lmax=lmax,
        polar_angles=polar_angles,
        azimuthal_angles=azimuthal_angles,
        prefactor=1.0 / (4.0 * np.pi),
        dtype=dtype,
        show_progress=show_progress,
    )
