"""Configuration payloads for periodic operator preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from pyceles._arrays import expose_read_only_view, owned_read_only_view
from pyceles.core.geometry_bounds import snapshot_particle_positions
from pyceles.core.lattice import RectangularLattice2D, real_transverse_wavevector
from pyceles.core.sources import BlochPlaneWave, DipoleCollection, DipoleSource, PlaneWave, Source


def snapshot_periodic_geometry(
    positions: np.ndarray,
    k_parallel: np.ndarray,
    radii: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Own geometry shared by periodic plans, certificates and pair caches."""
    points = snapshot_particle_positions(positions)
    bloch = expose_read_only_view(real_transverse_wavevector(k_parallel))
    if radii is None:
        return points, bloch, None
    radius = np.asarray(radii, dtype=float)
    if radius.shape != (len(points),) or np.any(~np.isfinite(radius)) or np.any(radius < 0):
        raise ValueError(
            "Circumscribing radii must be finite, nonnegative and match the particles."
        )
    return points, bloch, owned_read_only_view(radius)


@dataclass(frozen=True)
class PeriodicOptions:
    """Numerical policy for periodic coupling and output evaluation.

    ``eta`` is an inverse-length Ewald splitting parameter. Leaving it as
    ``None`` screens a deterministic ladder around the canonical rectangular
    value ``sqrt(pi / area)``. The full requested scalar degree is evaluated
    on representative physical source/target pairs and the regular self row.
    Adjacent passing splits must agree; the smaller finite-window workload
    is preferred. ``real_shells`` and ``reciprocal_shells`` are optional
    explicit Chebyshev-index shell truncation counts. Missing counts use
    adaptive pilots followed by two independently quiet padding bands.
    Verification bands do not have to be retained in the execution windows.
    NumPy and CuPy use the resulting fixed windows. ``shell_tolerance`` sets
    a degree-local mixed scale (absolute floor ``0.01 * shell_tolerance``);
    shell masses screen cancellation, not a rigorous forward error bound.
    Unresolved automatic preparation raises at the ``max_shells`` cap rather
    than silently using an unqualified plan. Explicit values are held fixed;
    supplying eta and both counts bypasses the screen entirely, including the
    automatic cap, for expert-controlled discretizations. Such choices are
    the caller's accuracy responsibility.

    ``method="rayleigh"`` enables the hybrid repeated-apply operator: the
    translationally invariant periodic self block and all non-self pairs with
    ``|z_destination-z_source| <= rayleigh_z_cut`` use exact Ewald sums, while
    vertically separated pairs use reciprocal Rayleigh orders and linear-time
    upward/downward scans. The default half-band is one phase wavelength,
    ``2*pi/Re(k)``, and is enlarged to twice the largest circumscribing radius
    when necessary.
    ``rayleigh_reciprocal_shells`` fixes the reciprocal square half-width; when
    it is ``None``, an evanescent-envelope estimate uses the normalized
    associated-Legendre growth at the complex evanescent angle, together with
    the structural prefactor and the same ``shell_tolerance`` and
    ``max_shells`` controls as Ewald accumulation. Reciprocal work is chunked
    automatically from a bounded temporary-memory budget rather than exposed
    as a user-facing tuning knob. ``method="directsum"`` evaluates exactly
    the finite image window set by ``directsum_window``; convergence of that
    truncation is the caller's responsibility. Finite windows use particle,
    source and query representatives in ``[0, ax) x [0, ay)`` with their Bloch
    phases restored, so changing cell representatives preserves the operator.
    In-slab periodic near-field
    evaluation reuses this exact-near/Rayleigh-far policy for source-point
    coupling.

    ``output_bmax`` controls optional evanescent diffraction orders in periodic
    output bases. ``None`` means propagating orders only for far-field power
    balances; near-field exterior evaluation still requires an explicit output
    basis because evanescent content is an expert convergence knob. CPU
    directsum and CPU/CuPy Ewald and Rayleigh coupling accept passive complex
    hosts with real Bloch vectors. Angle-based ``PlaneWave`` sources remain
    limited to exact normal incidence in an absorbing host; use
    ``BlochPlaneWave`` to set a nonzero real transverse wavevector explicitly.
    Finite-position fields are available without absorbing-host power
    diagnostics.
    """

    method: Literal["ewald", "directsum", "rayleigh"] = "ewald"
    eta: float | None = None
    real_shells: int | None = None
    reciprocal_shells: int | None = None
    directsum_window: int = 3
    shell_tolerance: float = 1.0e-10
    max_shells: int = 32
    output_bmax: float | None = None
    rayleigh_z_cut: float | None = None
    rayleigh_reciprocal_shells: int | None = None

    def __post_init__(self) -> None:
        if self.method not in {"ewald", "directsum", "rayleigh"}:
            raise ValueError(
                "`method` must be one of {'ewald', 'directsum', 'rayleigh'}. "
                f"Got {self.method!r}."
            )
        if self.eta is not None and (not np.isfinite(float(self.eta)) or float(self.eta) <= 0.0):
            raise ValueError(f"`eta` must be finite and positive when set. Got {self.eta!r}.")
        if self.rayleigh_z_cut is not None:
            z_cut = float(self.rayleigh_z_cut)
            if not np.isfinite(z_cut) or z_cut <= 0.0:
                raise ValueError(
                    "`rayleigh_z_cut` must be finite and positive when set. "
                    f"Got {self.rayleigh_z_cut!r}."
                )
            object.__setattr__(self, "rayleigh_z_cut", z_cut)
        if self.rayleigh_reciprocal_shells is not None:
            raw = self.rayleigh_reciprocal_shells
            value = int(raw)
            if value != raw or value < 0:
                raise ValueError(
                    "`rayleigh_reciprocal_shells` must be a non-negative integer or None. "
                    f"Got {raw!r}."
                )
            object.__setattr__(self, "rayleigh_reciprocal_shells", value)
        if self.output_bmax is not None:
            bmax = float(self.output_bmax)
            if not np.isfinite(bmax) or bmax <= 0.0:
                raise ValueError(
                    f"`output_bmax` must be finite and positive when set. Got {self.output_bmax!r}."
                )
            object.__setattr__(self, "output_bmax", bmax)
        for name in ("real_shells", "reciprocal_shells"):
            raw = getattr(self, name)
            if raw is None:
                continue
            value = int(raw)
            if value != raw:
                raise ValueError(f"`{name}` must be an integer or None. Got {raw!r}.")
            if value < 0:
                raise ValueError(f"`{name}` must be >= 0 when set. Got {raw!r}.")
            object.__setattr__(self, name, value)
        for name in ("directsum_window", "max_shells"):
            raw = getattr(self, name)
            value = int(raw)
            if value != raw:
                raise ValueError(f"`{name}` must be an integer. Got {raw!r}.")
            if name == "max_shells":
                if value <= 0:
                    raise ValueError(f"`{name}` must be > 0. Got {raw!r}.")
            elif value < 0:
                raise ValueError(f"`{name}` must be >= 0. Got {raw!r}.")
            object.__setattr__(self, name, value)
        shell_tolerance = float(self.shell_tolerance)
        if not np.isfinite(shell_tolerance) or shell_tolerance <= 0.0:
            raise ValueError(
                f"`shell_tolerance` must be finite and positive. Got {self.shell_tolerance!r}."
            )
        object.__setattr__(self, "shell_tolerance", shell_tolerance)


@dataclass(frozen=True)
class PeriodicSpec:
    """Boundary condition for one reduced unit cell.

    Fields obey ``F(r+R) = exp(i*k_parallel.R)*F(r)``. An explicit real
    ``k_parallel`` fixes this boundary independently of the source. When omitted,
    plane waves supply their transverse wavevector and dipole arrays use zero.
    Dipoles describe a coherently driven array, not an isolated emitter next to
    a periodic structure.
    """

    lattice: RectangularLattice2D
    options: PeriodicOptions = field(default_factory=PeriodicOptions)
    k_parallel: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.lattice, RectangularLattice2D):
            raise TypeError(
                "`periodic.lattice` must be a RectangularLattice2D instance. "
                f"Got {type(self.lattice).__name__}."
            )
        if not isinstance(self.options, PeriodicOptions):
            raise TypeError(
                "`periodic.options` must be a PeriodicOptions instance. "
                f"Got {type(self.options).__name__}."
            )
        if self.k_parallel is not None:
            q = real_transverse_wavevector(self.k_parallel)
            object.__setattr__(self, "k_parallel", (float(q[0]), float(q[1])))


def periodic_source_k_parallel(periodic: PeriodicSpec, source: Source) -> np.ndarray:
    """Resolve the boundary vector and check a source's intrinsic Bloch phase."""
    if isinstance(source, (PlaneWave, BlochPlaneWave)):
        q = plane_wave_k_parallel(source)
        if periodic.k_parallel is not None and not np.array_equal(q, periodic.k_parallel):
            raise ValueError("Source wavevector disagrees with periodic.k_parallel")
        return q
    if isinstance(source, (DipoleSource, DipoleCollection)):
        return np.asarray((0.0, 0.0) if periodic.k_parallel is None else periodic.k_parallel)
    raise NotImplementedError(
        "Periodic workflows support PlaneWave, BlochPlaneWave, DipoleSource and DipoleCollection"
    )


def plane_wave_k_parallel(source: PlaneWave | BlochPlaneWave) -> np.ndarray:
    """Return the real incident in-plane Bloch wavevector for a plane wave."""
    if isinstance(source, BlochPlaneWave):
        return np.asarray(source.k_parallel, dtype=float)
    k = 2.0 * np.pi / float(source.wavelength) * float(np.real(source.medium_n))
    beta = float(source.polar_angle)
    alpha = float(source.azimuthal_angle)
    if beta == 0.0 or beta == np.pi:
        return np.zeros((2,), dtype=float)
    if complex(source.medium_n).imag != 0.0:
        raise NotImplementedError(
            "Complex-host periodic PlaneWave excitation currently requires exact "
            "normal incidence. Oblique illumination needs an explicit transverse "
            "Bloch-wavevector source instead of a real-angle conversion."
        )
    return np.array(
        [
            k * np.sin(beta) * np.cos(alpha),
            k * np.sin(beta) * np.sin(alpha),
        ],
        dtype=float,
    )


__all__ = ["PeriodicOptions", "PeriodicSpec", "periodic_source_k_parallel", "plane_wave_k_parallel"]
