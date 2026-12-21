"""SVWF projection routines (PWP -> incident coefficients)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
from scipy.special import j0, j1, jv

from .angular import gaussian_polar_quadrature
from .conversions import transformation_coefficients
from .indexing import n_modes, n_scalar, scalar_index
from .spherical import spherical_functions_trigon

if TYPE_CHECKING:
    from .sources import BlochPlaneWave, GaussianBeam, JonesPolarizedSource, PlaneWave, Source


Polarization = Literal["TE", "TM"]


def project_source_to_svwf(
    positions: np.ndarray,
    lmax: int,
    source: Source,
    *,
    polar_angles: np.ndarray | None = None,
    azimuthal_angles: np.ndarray | None = None,
    dtype: npt.DTypeLike = np.complex128,
) -> np.ndarray:
    """Canonical incident-source projector to SVWF coefficients.

    This is the single high-level entry point for source projection.
    Source-specific optimized kernels are used internally.

    Parameters
    ----------
    polar_angles, azimuthal_angles:
        Angular quadrature grid for source projection (RHS assembly) when the
        source requires angular-spectrum integration (for example Gaussian
        wavebundles). Plane-wave projection is analytic and does not use these
        arrays.
    """
    if not hasattr(source, "incident_coeffs"):
        raise TypeError(f"Unsupported source type: {type(source).__name__}")
    coeffs = source.incident_coeffs(
        positions,
        lmax,
        polar_angles=polar_angles,
        azimuthal_angles=azimuthal_angles,
        dtype=np.dtype(dtype),
    )
    return np.asarray(coeffs, dtype=np.dtype(dtype))


def project_source_basis_to_svwf(
    positions: np.ndarray,
    lmax: int,
    source: JonesPolarizedSource,
    *,
    polar_angles: np.ndarray | None = None,
    azimuthal_angles: np.ndarray | None = None,
    dtype: npt.DTypeLike = np.complex128,
) -> dict[str, np.ndarray]:
    """Project unit TE/TM source basis to SVWF coefficients.

    Returns
    -------
    dict
        ``{"te": b_te, "tm": b_tm}``, each shaped ``(Ns, Nm)``.

    Notes
    -----
    This complements `project_source_to_svwf`:
    - `project_source_to_svwf` returns the mixed excitation selected by source
      polarization.
    - `project_source_basis_to_svwf` always returns both pure basis channels.
    - `polar_angles`/`azimuthal_angles` are source-projection quadrature nodes;
      they are conceptually independent from any far-field display grid.
    """
    src_te = source.with_polarization("TE")
    src_tm = source.with_polarization("TM")
    b_te = project_source_to_svwf(
        positions,
        lmax,
        src_te,
        polar_angles=polar_angles,
        azimuthal_angles=azimuthal_angles,
        dtype=dtype,
    )
    b_tm = project_source_to_svwf(
        positions,
        lmax,
        src_tm,
        polar_angles=polar_angles,
        azimuthal_angles=azimuthal_angles,
        dtype=dtype,
    )
    return {"te": b_te, "tm": b_tm}


def incident_coeffs_planewave(
    positions: np.ndarray,
    lmax: int,
    source: PlaneWave | BlochPlaneWave,
    *,
    dtype: npt.DTypeLike = np.complex128,
    polarization_override: Polarization | None = None,
) -> np.ndarray:
    """Compute incident regular SVWF coefficients for a plane wave.

    Returns
    -------
    np.ndarray
        Shape `(Ns, n_modes(lmax))`.
    """
    from .sources.plane_wave import _plane_wave_geometry

    lmax = int(lmax)
    pos = np.asarray(positions, dtype=float)
    Ns = pos.shape[0]
    Nm = n_modes(lmax)
    Nscl = n_scalar(lmax)
    ctype = np.dtype(dtype)

    E0 = complex(source.amplitude)
    geometry = _plane_wave_geometry(source)
    alpha = geometry.azimuth
    cb, sb = geometry.cos_beta, geometry.sin_beta

    if polarization_override is None:
        a_te, a_tm = source.jones_coefficients()
    else:
        a_te, a_tm = (1.0, 0.0) if polarization_override == "TE" else (0.0, 1.0)

    PI, TAU = spherical_functions_trigon(np.asarray(cb), np.asarray(sb), lmax, xp=np)

    fp = np.asarray(geometry.reference_point, dtype=float).reshape(3)
    rel = pos - fp
    eikr = np.exp(1j * (rel @ geometry.wavevector))

    aI = np.zeros((Ns, Nm), dtype=ctype)
    for m in range(-lmax, lmax + 1):
        phase_m = np.exp(-1j * m * alpha)
        for tau in (1, 2):
            for l in range(max(1, abs(m)), lmax + 1):
                sidx = scalar_index(l, m)
                idx = (tau - 1) * Nscl + sidx
                # Combine Jones weights before the storage cast, including c64 output.
                Bdag = np.asarray(0.0j)
                for pol, weight in ((1, a_te), (2, a_tm)):
                    if weight != 0:
                        Bdag += weight * transformation_coefficients(
                            PI, TAU, tau, l, m, pol, dagger=True
                        )
                aI[:, idx] = 4.0 * E0 * phase_m * eikr * Bdag
    return np.asarray(aI, dtype=ctype)


_GAUSSIAN_WORKSPACE_BYTES = 32 * 1024**2


def incident_coeffs_wavebundle_normal_incidence(
    positions: np.ndarray,
    lmax: int,
    beam: GaussianBeam,
    polar_angles_array: np.ndarray,
    *,
    dtype: npt.DTypeLike = np.complex128,
    polarization_override: Polarization | None = None,
) -> np.ndarray:
    """Compute incident regular SVWF coefficients for a normal-incidence Gaussian wavebundle.

    Returns
    -------
    np.ndarray
        Shape `(Ns, n_modes(lmax))`.
    """
    lmax = int(lmax)
    pos = np.asarray(positions, dtype=float)
    Ns = pos.shape[0]
    Nm = n_modes(lmax)
    Nscl = n_scalar(lmax)
    ctype = np.dtype(dtype)

    wavelength = float(beam.wavelength)
    k0 = 2 * np.pi / wavelength
    nM = complex(beam.medium_n)
    if abs(nM.imag) > 0:
        raise ValueError(
            f"Embedding medium refractive index must be real for wavebundle incidence. Got {nM}."
        )
    k = k0 * float(nM.real)
    E0 = float(beam.amplitude)
    w = float(beam.beam_width)
    if not np.isclose(np.sin(float(beam.polar_angle)), 0.0, atol=1e-12):
        raise ValueError(
            "incident_coeffs_wavebundle_normal_incidence requires polar_angle = 0 or pi."
        )

    if polarization_override is None:
        a_te, a_tm = beam.jones_coefficients()
    else:
        a_te, a_tm = (1.0, 0.0) if polarization_override.upper() == "TE" else (0.0, 1.0)

    direction = float(np.sign(np.cos(float(beam.polar_angle))))
    sb, cb, weight = gaussian_polar_quadrature(polar_angles_array, k * w, E0, direction)
    if not Ns or not Nm or not cb.size:
        return np.zeros((Ns, Nm), dtype=ctype)

    pilm, taulm = spherical_functions_trigon(cb, sb, lmax, xp=np)
    # The two azimuthal harmonics h = +/-1 have Bessel order |m-h|.
    # For B = Bdag_TE - i*h*direction*Bdag_TM, B_M is invariant under
    # (m,h) -> (-m,-h) and B_N = h*direction*B_M. Keep one representative
    # of each pair (m-h positive, or h positive at zero).
    alpha = float(beam.azimuthal_angle)
    jones_plus = np.exp(-1j * alpha) * (a_te + 1j * direction * a_tm)
    jones_minus = np.exp(1j * alpha) * (a_te - 1j * direction * a_tm)
    tables = []
    for q in range(lmax + 2):
        rows, indices, reflected, harmonics = [], [], [], []
        for h in (1, -1):
            if q == 0 and h == -1:
                continue
            m = q + h
            for l in range(max(1, m), lmax + 1):
                te = transformation_coefficients(pilm, taulm, 1, l, m, 1, dagger=True)
                tm = transformation_coefficients(pilm, taulm, 1, l, m, 2, dagger=True)
                rows.append(te - 1j * h * direction * tm)
                indices.append(scalar_index(l, m))
                reflected.append(scalar_index(l, -m))
                harmonics.append(h)
        # The SVWF projection contributes a factor of four.
        table = np.stack(rows, axis=1) * (4 * 1j**q * weight[:, None])
        signs = np.asarray(harmonics)
        direct_jones = np.where(signs > 0, jones_plus, jones_minus)
        mirror_jones = np.where(signs > 0, jones_minus, jones_plus)
        projections = (
            (np.asarray(indices), signs * direction, direct_jones),
            (np.asarray(reflected), -signs * direction, mirror_jones),
        )
        tables.append((table, projections))

    # Budget the radial argument, Bessel values, axial phase, their product
    # and complex128 mode accumulation independently of the output dtype.
    tile = max(1, _GAUSSIAN_WORKSPACE_BYTES // (48 * cb.size + 16 * (Nm + 6 * lmax)))
    fp = np.asarray(beam.focal_point, dtype=float).reshape(3)
    result = np.empty((Ns, Nm), dtype=ctype)
    for start in range(0, Ns, tile):
        x, y, z = (pos[start : start + tile] - fp).T
        phi = np.arctan2(y, x)
        radial = (k * np.hypot(x, y))[:, None] * sb
        axial = np.exp((1j * k * z)[:, None] * cb)
        coeffs = np.zeros((x.size, Nm), dtype=np.complex128)
        for q, (table, projections) in enumerate(tables):
            if q == 0:
                bessel = j0(radial)
            elif q == 1:
                bessel = j1(radial)
            else:
                bessel = jv(q, radial)
            integral = (axial * bessel) @ table
            phase = np.exp((-1j * q) * phi)[:, None]
            # Both harmonics contribute to m=0, so accumulate the two signs separately.
            for (idx, n_factor, jones), rotation in zip(
                projections, (phase, phase.conj()), strict=True
            ):
                values = integral * rotation * jones
                coeffs[:, idx] += values
                coeffs[:, idx + Nscl] += values * n_factor
        result[start : start + tile] = coeffs
    return result
