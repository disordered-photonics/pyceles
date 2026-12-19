from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
from tqdm.auto import tqdm

from pyceles._dtypes import as_supported_complex_dtype
from pyceles._optional import import_cupy
from pyceles.core.conversions import _pwp_angular_tables, _pwp_wavevectors, svwf_outgoing_to_pwp
from pyceles.core.indexing import n_modes
from pyceles.core.plane_wave_spectrum import PlaneWaveSpectrum
from pyceles.core.sources import AngularSpectrumSource, LocalExpansionSource, Source

_OUTGOING_TILE_BYTES = 64 * 1024**2


@dataclass(frozen=True, slots=True)
class FarFieldPatterns:
    """Plane-wave spectra for one finite-scattering channel.

    Outgoing angular amplitudes refer to the global coordinate origin. In an
    absorbing host these amplitudes are defined after factoring out exp(i*k*R)/R;
    lossless power and cross-section normalization are unavailable.
    """

    initial: PlaneWaveSpectrum | None
    scattered: PlaneWaveSpectrum

    @property
    def total(self) -> PlaneWaveSpectrum | None:
        """Return the derived total spectrum when an incident field exists."""
        if self.initial is None:
            return None
        return total_field_plane_wave_pattern(self.initial, self.scattered)


def scattered_field_plane_wave_pattern(
    positions: np.ndarray,
    coeffs: np.ndarray,
    k: complex,
    lmax: int,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    *,
    backend: str = "numpy",
    dtype: npt.DTypeLike = np.complex128,
    show_progress: bool = False,
) -> PlaneWaveSpectrum:
    """Compute outgoing angular amplitudes relative to the coordinate origin.

    See ``svwf_outgoing_to_pwp`` for the asymptotic field normalization.
    Both backends return a NumPy spectrum. ``dtype`` controls coefficient
    computation, accumulation and storage. Both backends evaluate geometric
    phase arguments and wavevector coordinates in double precision.
    """
    dtype = as_supported_complex_dtype(dtype, name="dtype")
    backend_name = str(backend).lower()
    if backend_name == "cupy":
        return _scattered_field_plane_wave_pattern_cupy(
            positions=positions,
            coeffs=coeffs,
            k=k,
            lmax=lmax,
            polar_angles=polar_angles,
            azimuthal_angles=azimuthal_angles,
            dtype=dtype,
            show_progress=show_progress,
        )
    return svwf_outgoing_to_pwp(
        positions=positions,
        coeffs=coeffs,
        k=k,
        lmax=lmax,
        polar_angles=polar_angles,
        azimuthal_angles=azimuthal_angles,
        dtype=dtype,
        show_progress=show_progress,
    )


@cache
def _outgoing_kernels(dtype: str, absorbing: bool) -> tuple[Any, Any]:
    """Fuse the geometric phase and the two final polarization projections."""
    cp, _ = import_cupy()
    wave = "complex128" if absorbing else "float64"
    scalar = "float" if dtype == "complex64" else "double"
    # Evaluate the phase on the original double-precision geometry. Rounding
    # coordinates first can lose whole oscillations far from the origin.
    phase = cp.ElementwiseKernel(
        f"float64 x, float64 y, float64 z, {wave} kx, {wave} ky, {wave} kz",
        f"{dtype} out",
        f"""
        const auto dot = x*kx + y*ky + z*kz;
        double s, c;
        sincos(-{("dot.real()" if absorbing else "dot")}, &s, &c);
        {"const double scale = exp(dot.imag()); c *= scale; s *= scale;" if absorbing else ""}
        out = complex<{scalar}>(c, s);
        """,
        "pyceles_outgoing_phase",
    )
    project = cp.ElementwiseKernel(
        "raw T modes, raw T azimuth, raw T te, raw T tm, int64 start, int64 nb",
        "T out_te, T out_tm",
        """
        const long long ia = (start + i) / nb;
        const long long ib = (start + i) % nb;
        const long long nm = modes.shape()[0];
        const long long width = modes.shape()[1];
        const long long column = width == 1 ? 0 : i;
        T a(0, 0), b(0, 0);
        for (long long m = 0; m < nm; ++m) {
            const T value = modes[m * width + column] * azimuth[ia * nm + m];
            a += value * te[m * nb + ib];
            b += value * tm[m * nb + ib];
        }
        out_te = a;
        out_tm = b;
        """,
        "pyceles_outgoing_polarizations",
    )
    return phase, project


def _scattered_field_plane_wave_pattern_cupy(
    *,
    positions: np.ndarray,
    coeffs: np.ndarray,
    k: complex,
    lmax: int,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    dtype: npt.DTypeLike,
    show_progress: bool,
) -> PlaneWaveSpectrum:
    """Sum source phases once per mode before projecting onto TE and TM."""
    cp, _ = import_cupy()
    ctype = np.dtype(dtype)
    positions = np.asarray(positions, dtype=float)
    coeffs = np.asarray(coeffs, dtype=ctype)
    alpha = np.asarray(azimuthal_angles, dtype=float).reshape(-1)
    beta = np.asarray(polar_angles, dtype=float).reshape(-1)
    nm = n_modes(lmax)
    if coeffs.shape != (len(positions), nm):
        raise ValueError("coeffs must have shape (Ns, Nm)")
    active = np.any(coeffs != 0, axis=1)
    grid = _pwp_wavevectors(k, alpha, beta)
    shape = (alpha.size, beta.size)
    if not active.any() or not alpha.size or not beta.size:
        return PlaneWaveSpectrum(alpha, beta, *grid, np.zeros(shape, ctype), np.zeros(shape, ctype))

    phase, project = _outgoing_kernels(ctype.name, np.iscomplexobj(grid[0]))
    te, tm, azimuth = (cp.asarray(t) for t in _pwp_angular_tables(lmax, alpha, beta, ctype))
    x, y, z = cp.asarray(positions[active]).T[:, :, None]
    coefficients = cp.asarray(coeffs[active]).T
    directions = alpha.size * beta.size
    vectors = tuple(component.reshape(-1) for component in _pwp_wavevectors(k, alpha, beta, xp=cp))
    out = cp.empty((2, directions), dtype=ctype)

    # Target the combined phase matrix and mode-sum payload, not total device
    # memory. Full direction vectors, angular tables, coefficients, output and
    # backend contraction workspace are separate; at least one direction must
    # fit. Each tile owns complete directions, so no reductions across tiles
    # are needed.
    single = len(x) == 1
    rows = len(x) if single else len(x) + nm
    tile = max(1, _OUTGOING_TILE_BYTES // (rows * ctype.itemsize))
    with tqdm(total=directions, desc="Far field (directions)", disable=not show_progress) as bar:
        for start in range(0, directions, tile):
            stop = min(directions, start + tile)
            waves = phase(x, y, z, *(v[None, start:stop] for v in vectors))
            # A single source has one common phase for all modes. Apply it
            # after projection to avoid the full mode-by-direction product.
            modes = coefficients if single else coefficients @ waves
            project(
                modes,
                azimuth,
                te,
                tm,
                np.int64(start),
                np.int64(beta.size),
                out[0, start:stop],
                out[1, start:stop],
            )
            if single:
                out[:, start:stop] *= waves
            del modes, waves
            bar.update(stop - start)
    out /= 2.0 * np.pi
    a, b = cp.asnumpy(out.reshape(2, *shape))
    return PlaneWaveSpectrum(alpha, beta, *grid, a, b)


def total_field_plane_wave_pattern(
    initial: PlaneWaveSpectrum,
    scattered: PlaneWaveSpectrum,
) -> PlaneWaveSpectrum:
    """Combine initial and scattered spectra into the total field."""
    return initial.linear_combination(
        scattered,
        weight_self=1.0,
        weight_other=1.0,
        dtype=np.result_type(
            initial.coeff_te,
            initial.coeff_tm,
            scattered.coeff_te,
            scattered.coeff_tm,
        ),
    )


def compute_far_field_patterns(
    positions: np.ndarray,
    coeffs: np.ndarray,
    *,
    k: complex,
    lmax: int,
    polar_angles: np.ndarray,
    azimuthal_angles: np.ndarray,
    source: Source | None = None,
    backend: str = "numpy",
    dtype: npt.DTypeLike = np.complex128,
    show_progress: bool = False,
) -> FarFieldPatterns:
    """Compute scattered PWPs and, when available, initial/total PWPs."""
    ctype = np.dtype(dtype)

    scattered = scattered_field_plane_wave_pattern(
        positions=positions,
        coeffs=coeffs,
        k=k,
        lmax=lmax,
        polar_angles=polar_angles,
        azimuthal_angles=azimuthal_angles,
        backend=backend,
        dtype=ctype,
        show_progress=show_progress,
    )

    initial = None
    if isinstance(source, LocalExpansionSource):
        src_pos = np.asarray(source.source_positions(), dtype=float).reshape(-1, 3)
        src_coeffs = np.asarray(source.outgoing_coeffs(dtype=ctype), dtype=ctype)
        initial = scattered_field_plane_wave_pattern(
            positions=src_pos,
            coeffs=src_coeffs,
            k=k,
            lmax=source.outgoing_lmax,
            polar_angles=polar_angles,
            azimuthal_angles=azimuthal_angles,
            backend=backend,
            dtype=ctype,
            show_progress=False,
        )
    elif isinstance(source, AngularSpectrumSource):
        initial = source.angular_spectrum(
            k=k,
            polar_angles=np.asarray(polar_angles, dtype=float),
            azimuthal_angles=np.asarray(azimuthal_angles, dtype=float),
        )
        initial = initial.astype(ctype)

    return FarFieldPatterns(
        initial=initial,
        scattered=scattered,
    )


__all__ = [
    "FarFieldPatterns",
    "compute_far_field_patterns",
    "scattered_field_plane_wave_pattern",
    "total_field_plane_wave_pattern",
]
