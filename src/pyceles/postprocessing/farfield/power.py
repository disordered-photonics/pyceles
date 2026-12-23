from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from typing import Literal

import numpy as np

from pyceles._arrays import owned_read_only_view
from pyceles._optional import import_cupy, is_cupy_array
from pyceles.core.plane_wave_spectrum import PlaneWaveSpectrum
from pyceles.core.radial import passive_wavenumber
from pyceles.core.sources import Source, ensure_finite_power_diagnostics_supported

from .common import solid_angle_weights
from .patterns import total_field_plane_wave_pattern


@dataclass(frozen=True, slots=True)
class PowerFluxDecomposition:
    """Initial, scattered, interference, and coherent total flux in one hemisphere.

    The total is integrated from the summed field amplitudes, not reconstructed
    from the other powers, which can lose deep destructive nulls.
    """

    direction: Literal["forward", "backward"]
    initial_power: float
    scattered_power: float
    interference_power: float
    total_power: float

    def __post_init__(self) -> None:
        if self.direction not in {"forward", "backward"}:
            raise ValueError("`direction` must be 'forward' or 'backward'.")
        for name in (
            "initial_power",
            "scattered_power",
            "interference_power",
            "total_power",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"`{name}` must be finite. Got {value!r}.")
            if name != "interference_power" and value < 0:
                raise ValueError(f"`{name}` must be nonnegative.")
            object.__setattr__(self, name, value)

    def to_mapping(self) -> dict[str, str | float]:
        """Return the canonical serialization mapping."""
        return {
            "direction": self.direction,
            "initial_power": self.initial_power,
            "scattered_power": self.scattered_power,
            "interference_power": self.interference_power,
            "total_power": self.total_power,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class PowerBalance:
    """Common local and flux power accounting for simulation results.

    ``flux_defect`` is the raw flux balance
    ``incident - outgoing``. One-sided illumination also resolves the outgoing
    power into reflection and transmission. The stored outgoing powers always
    refer to the laboratory +z and -z hemispheres; reflection and transmission
    are derived using ``transmission_direction``. ``closure_error`` subtracts the
    local exciting/scattered-coefficient absorption estimate. It is therefore
    the residual between two independent power identities and can expose
    coupling-operator approximation, far-field/quadrature, basis-truncation,
    or normalization inconsistency. For an inexact solve,
    ``local_absorbed_power`` also contains the solve-equation defect; this is
    intentional because it makes convergence failures visible instead of
    silently forcing nominally lossless materials to zero absorption.

    Dipole workflows may provide only ``local_absorbed_power`` and its
    per-particle decomposition. Flux-derived properties then return ``None``.
    """

    forward: PowerFluxDecomposition | None = None
    backward: PowerFluxDecomposition | None = None
    local_absorbed_power: float | None = None
    local_absorbed_power_per_particle: np.ndarray | None = None

    def __post_init__(self) -> None:
        if (self.forward is None) != (self.backward is None):
            raise ValueError("Both laboratory hemispheres must be provided together.")
        if self.forward is not None and self.backward is not None:
            if self.forward.direction != "forward" or self.backward.direction != "backward":
                raise ValueError("Flux directions must match their laboratory hemispheres.")
            _positive_incident_power(self.forward.initial_power + self.backward.initial_power)
            if not np.isfinite(self.forward.total_power + self.backward.total_power):
                raise ValueError("Outgoing powers must have a finite sum.")
        if self.local_absorbed_power is not None:
            scalar = float(self.local_absorbed_power)
            if not np.isfinite(scalar):
                raise ValueError("`local_absorbed_power` must be finite when provided.")
            object.__setattr__(self, "local_absorbed_power", scalar)
        if self.local_absorbed_power_per_particle is not None:
            if self.local_absorbed_power is None:
                raise ValueError(
                    "`local_absorbed_power` is required with a per-particle decomposition."
                )
            values = np.asarray(self.local_absorbed_power_per_particle, dtype=np.float64).reshape(
                -1
            )
            if not bool(np.all(np.isfinite(values))):
                raise ValueError("Per-particle local absorbed powers must be finite.")
            object.__setattr__(
                self,
                "local_absorbed_power_per_particle",
                owned_read_only_view(values, dtype=np.dtype(np.float64)),
            )

    @property
    def has_flux_balance(self) -> bool:
        """Return whether both hemispheres were measured."""
        return self.forward is not None

    @property
    def incident_power(self) -> float | None:
        if self.forward is None or self.backward is None:
            return None
        return self.forward.initial_power + self.backward.initial_power

    @property
    def outgoing_power(self) -> float | None:
        if self.forward is None or self.backward is None:
            return None
        return self.forward.total_power + self.backward.total_power

    @property
    def transmission_direction(self) -> Literal["forward", "backward"] | None:
        """Identify one-sided illumination from the measured incident powers."""
        if self.forward is None or self.backward is None:
            return None
        major, minor = self.forward, self.backward
        if minor.initial_power > major.initial_power:
            major, minor = minor, major
        # Roundoff in a grazing amplitude contributes quadratically to power.
        # This test controls labels only. Both fields always enter the flux.
        if minor.initial_power <= np.finfo(float).eps ** 2 * major.initial_power:
            return major.direction
        return None

    @property
    def reflected_power(self) -> float | None:
        direction = self.transmission_direction
        side = self.backward if direction == "forward" else self.forward
        return None if direction is None or side is None else side.total_power

    @property
    def transmitted_power(self) -> float | None:
        direction = self.transmission_direction
        side = self.forward if direction == "forward" else self.backward
        return None if direction is None or side is None else side.total_power

    @property
    def flux_defect(self) -> float | None:
        """Return incident minus outgoing power with one final rounding."""
        if self.forward is None or self.backward is None:
            return None
        return fsum(
            (
                self.forward.initial_power,
                self.backward.initial_power,
                -self.forward.total_power,
                -self.backward.total_power,
            )
        )

    @property
    def closure_error(self) -> float | None:
        """Return ``flux_defect - local_absorbed_power`` in power units."""
        defect = self.flux_defect
        if defect is None or self.local_absorbed_power is None:
            return None
        return float(defect - self.local_absorbed_power)

    @property
    def reflectance(self) -> float | None:
        """Return reflected/incident power when flux data are available."""
        if self.reflected_power is None or self.incident_power is None:
            return None
        return float(self.reflected_power / self.incident_power)

    @property
    def transmittance(self) -> float | None:
        """Return transmitted/incident power when flux data are available."""
        if self.transmitted_power is None or self.incident_power is None:
            return None
        return float(self.transmitted_power / self.incident_power)

    @property
    def local_absorptance(self) -> float | None:
        """Return local absorbed/incident power when both are available."""
        if self.local_absorbed_power is None or self.incident_power is None:
            return None
        return float(self.local_absorbed_power / self.incident_power)

    @property
    def flux_defect_fraction(self) -> float | None:
        """Return the raw flux defect normalized by incident power."""
        defect = self.flux_defect
        if defect is None or self.incident_power is None:
            return None
        return float(defect / self.incident_power)

    @property
    def closure_error_fraction(self) -> float | None:
        """Return the power-closure error normalized by incident power."""
        closure = self.closure_error
        if closure is None or self.incident_power is None:
            return None
        return float(closure / self.incident_power)

    @property
    def local_absorptance_per_particle(self) -> np.ndarray | None:
        """Return per-particle local absorbed-power fractions when available."""
        if self.local_absorbed_power_per_particle is None or self.incident_power is None:
            return None
        return np.asarray(
            self.local_absorbed_power_per_particle / self.incident_power,
            dtype=np.float64,
        )

    def to_mapping(self, *, flat: bool = False) -> dict[str, object]:
        """Return the canonical serialization mapping without redundant arrays.

        Use ``flat=True`` for array archives without nested groups.
        Scalar derived diagnostics are included for readable output files. The
        normalized per-particle vector is intentionally omitted because it is
        exactly derivable from ``local_absorbed_power_per_particle`` and
        ``incident_power`` and can otherwise double large diagnostic payloads.
        """
        result: dict[str, object] = {
            "incident_power": self.incident_power,
            "transmission_direction": self.transmission_direction,
            "outgoing_power": self.outgoing_power,
            "reflected_power": self.reflected_power,
            "transmitted_power": self.transmitted_power,
            "local_absorbed_power": self.local_absorbed_power,
            "local_absorbed_power_per_particle": self.local_absorbed_power_per_particle,
            "flux_defect": self.flux_defect,
            "closure_error": self.closure_error,
            "reflectance": self.reflectance,
            "transmittance": self.transmittance,
            "local_absorptance": self.local_absorptance,
            "flux_defect_fraction": self.flux_defect_fraction,
            "closure_error_fraction": self.closure_error_fraction,
        }
        for side in (self.forward, self.backward):
            if side is None:
                continue
            if flat:
                result.update(
                    {
                        f"{side.direction}_{key}": value
                        for key, value in side.to_mapping().items()
                        if key != "direction"
                    }
                )
            else:
                result[side.direction] = side.to_mapping()
        return result


def _validate_power_normalization_inputs(*, k0: float, n_medium: complex) -> tuple[float, float]:
    """Validate finite-power normalization inputs and return `(k_medium, n_real)`."""
    n_m = complex(n_medium)
    if abs(n_m.imag) > 0:
        raise ValueError("Power diagnostics are undefined for absorbing embedding media.")
    n_real = float(np.real(n_m))
    if n_real <= 0:
        raise ValueError("n_medium must be positive and real for power normalization.")
    return float(k0) * n_real, n_real


def local_absorbed_power_from_exciting(
    exciting_coeffs: np.ndarray,
    scattered_coeffs: np.ndarray,
    *,
    k0: float,
    n_medium: complex,
) -> float:
    """Local absorbed power from exciting/scattered SVWF coefficients.

    This evaluates

    `P_abs_local = (pi * n_m / (2 k_m^2)) * (-Re<e, x> - <x, x>)`

    where `e` are local exciting coefficients and `x` are solved scattered
    coefficients in the same flattened mode ordering.
    """
    power = local_power_balance_from_exciting(
        exciting_coeffs,
        scattered_coeffs,
        k0=k0,
        n_medium=n_medium,
    )
    assert power.local_absorbed_power is not None
    return float(power.local_absorbed_power)


def local_power_balance_from_exciting(
    exciting_coeffs: np.ndarray,
    scattered_coeffs: np.ndarray,
    *,
    k0: float,
    n_medium: complex,
    n_particles: int | None = None,
    nmodes_per_particle: int | None = None,
) -> PowerBalance:
    """Return a local-only power balance with optional particle decomposition."""
    if (n_particles is None) != (nmodes_per_particle is None):
        raise ValueError(
            "`n_particles` and `nmodes_per_particle` must be provided together "
            "for per-particle diagnostics."
        )
    ns = None if n_particles is None else int(n_particles)
    nm = None if nmodes_per_particle is None else int(nmodes_per_particle)
    if ns is not None and nm is not None and (ns < 0 or nm < 0):
        raise ValueError("`n_particles` and `nmodes_per_particle` must be nonnegative.")

    k_medium, n_real = _validate_power_normalization_inputs(k0=k0, n_medium=n_medium)
    pref = (np.pi * n_real) / (2.0 * (k_medium**2))
    particle_power: np.ndarray | None = None

    if is_cupy_array(exciting_coeffs) or is_cupy_array(scattered_coeffs):
        cupy, _ = import_cupy()
        e_gpu = cupy.asarray(exciting_coeffs, dtype=cupy.complex128).reshape(-1)
        x_gpu = cupy.asarray(scattered_coeffs, dtype=cupy.complex128).reshape(-1)
        if e_gpu.shape != x_gpu.shape:
            raise ValueError(
                "`exciting_coeffs` and `scattered_coeffs` must have matching shapes. "
                f"Got {e_gpu.shape} and {x_gpu.shape}."
            )
        term_ex = cupy.real(cupy.vdot(e_gpu, x_gpu))
        term_xx = cupy.real(cupy.vdot(x_gpu, x_gpu))
        total_power = float(cupy.asnumpy(pref * (-term_ex - term_xx)))
        if ns is not None and nm is not None:
            if ns == 0:
                particle_power = np.zeros((0,), dtype=np.float64)
            elif int(e_gpu.size) != ns * nm:
                raise ValueError(
                    "Flattened coefficient size does not match requested "
                    "`(n_particles, nmodes_per_particle)` shape. "
                    f"Got size {int(e_gpu.size)} vs {ns * nm}."
                )
            else:
                e_mat = e_gpu.reshape(ns, nm)
                x_mat = x_gpu.reshape(ns, nm)
                ex = cupy.real(cupy.sum(cupy.conj(e_mat) * x_mat, axis=1))
                xx = cupy.real(cupy.sum(cupy.conj(x_mat) * x_mat, axis=1))
                particle_power = np.asarray(
                    cupy.asnumpy(pref * (-ex - xx)),
                    dtype=np.float64,
                )
        return PowerBalance(
            local_absorbed_power=total_power,
            local_absorbed_power_per_particle=particle_power,
        )

    e = np.asarray(exciting_coeffs, dtype=np.complex128).reshape(-1)
    x = np.asarray(scattered_coeffs, dtype=np.complex128).reshape(-1)
    if e.shape != x.shape:
        raise ValueError(
            "`exciting_coeffs` and `scattered_coeffs` must have matching shapes. "
            f"Got {e.shape} and {x.shape}."
        )
    term_ex = float(np.real(np.vdot(e, x)))
    term_xx = float(np.real(np.vdot(x, x)))
    total_power = float(pref * (-term_ex - term_xx))
    if ns is not None and nm is not None:
        if ns == 0:
            particle_power = np.zeros((0,), dtype=np.float64)
        elif int(e.size) != ns * nm:
            raise ValueError(
                "Flattened coefficient size does not match requested "
                "`(n_particles, nmodes_per_particle)` shape. "
                f"Got size {int(e.size)} vs {ns * nm}."
            )
        else:
            e_mat = e.reshape(ns, nm)
            x_mat = x.reshape(ns, nm)
            ex = np.real(np.sum(np.conj(e_mat) * x_mat, axis=1))
            xx = np.real(np.sum(np.conj(x_mat) * x_mat, axis=1))
            particle_power = np.asarray(pref * (-ex - xx), dtype=np.float64)
    return PowerBalance(
        local_absorbed_power=total_power,
        local_absorbed_power_per_particle=particle_power,
    )


def pwp_power_decomposition(
    initial: PlaneWaveSpectrum,
    scattered: PlaneWaveSpectrum,
    *,
    k0: float,
    k_medium: float,
    direction: Literal["forward", "backward"] = "forward",
    source: Source | None = None,
) -> PowerFluxDecomposition:
    """Decompose one hemispherical flux into physical field contributions."""
    if source is not None:
        ensure_finite_power_diagnostics_supported(
            source,
            diagnostic="Power decomposition",
        )
    total = total_field_plane_wave_pattern(initial, scattered)
    return _power_decomposition(initial, scattered, total, k0, k_medium, direction)


def _power_decomposition(
    initial: PlaneWaveSpectrum,
    scattered: PlaneWaveSpectrum,
    total: PlaneWaveSpectrum,
    k0: float,
    k_medium: float,
    direction: Literal["forward", "backward"],
) -> PowerFluxDecomposition:
    weights = _flux_weights(initial, k0, k_medium, direction)
    # Integrate the cross term directly. Subtracting integrated powers loses
    # weak interference when the incident and scattered amplitudes differ.
    return PowerFluxDecomposition(
        direction=direction,
        initial_power=_flux_product(initial, initial, weights),
        scattered_power=_flux_product(scattered, scattered, weights),
        interference_power=2 * _flux_product(initial, scattered, weights),
        total_power=_flux_product(total, total, weights),
    )


def _flux_weights(
    spectrum: PlaneWaveSpectrum, k0: float, k_medium: complex, direction: str | None
) -> tuple[np.ndarray, slice, np.ndarray]:
    value = passive_wavenumber(k_medium)
    if value.imag != 0 or any(
        np.any(np.imag(grid) != 0) for grid in (spectrum.kx, spectrum.ky, spectrum.kz)
    ):
        raise ValueError(
            "Power flux normalization requires a nonabsorbing host and real wavevectors."
        )
    wa, selection, wb = solid_angle_weights(spectrum.alpha, spectrum.beta, direction)
    return wa, selection, wb * (2 * np.pi**2 / (k0 * value.real))


def _flux_product(
    left: PlaneWaveSpectrum,
    right: PlaneWaveSpectrum,
    weights: tuple[np.ndarray, slice, np.ndarray],
) -> float:
    """Real part of the weighted TE/TM inner product, accumulated in float64."""
    wa, selection, wb = weights
    density = np.zeros_like(wb)
    for a, b in ((left.coeff_te, right.coeff_te), (left.coeff_tm, right.coeff_tm)):
        x, y = a[:, selection], b[:, selection]
        density += np.einsum("a,ab,ab->b", wa, x.real, y.real, dtype=np.float64)
        density += np.einsum("a,ab,ab->b", wa, x.imag, y.imag, dtype=np.float64)
    return float(density @ wb)


def pwp_power_flux(
    spectrum: PlaneWaveSpectrum,
    *,
    k0: float,
    k_medium: complex,
    direction: Literal["forward", "backward"],
) -> float:
    """Lossless-host power flux through one hemisphere of a TE/TM spectrum."""
    if direction not in {"forward", "backward"}:
        raise ValueError("direction must be 'forward' or 'backward'")
    return _flux_product(spectrum, spectrum, _flux_weights(spectrum, k0, k_medium, direction))


def incident_power_from_pwp(
    initial: PlaneWaveSpectrum,
    *,
    k0: float,
    k_medium: float,
) -> float:
    """Incident beam power from its initial TE/TM spectrum."""
    return _positive_incident_power(
        _flux_product(initial, initial, _flux_weights(initial, k0, k_medium, None))
    )


def _positive_incident_power(p_initial: float) -> float:
    if (not np.isfinite(p_initial)) or (p_initial <= 0.0):
        raise ValueError(
            "Incident power is non-finite or non-positive; "
            "transmitted/reflected fractions are undefined."
        )
    return float(p_initial)


def finite_beam_power_balance(
    source: Source,
    initial: PlaneWaveSpectrum,
    scattered: PlaneWaveSpectrum,
    *,
    k0: float,
    k_medium: float,
    local_absorbed_power: float | None = None,
    local_absorbed_power_per_particle: np.ndarray | None = None,
) -> PowerBalance:
    """Return R/T only for illumination from a single laboratory hemisphere."""
    ensure_finite_power_diagnostics_supported(
        source,
        diagnostic="Finite-beam power balance",
    )

    total = total_field_plane_wave_pattern(initial, scattered)
    forward = _power_decomposition(initial, scattered, total, k0, k_medium, "forward")
    backward = _power_decomposition(initial, scattered, total, k0, k_medium, "backward")
    return PowerBalance(
        forward=forward,
        backward=backward,
        local_absorbed_power=local_absorbed_power,
        local_absorbed_power_per_particle=local_absorbed_power_per_particle,
    )


__all__ = [
    "PowerBalance",
    "PowerFluxDecomposition",
    "finite_beam_power_balance",
    "incident_power_from_pwp",
    "local_absorbed_power_from_exciting",
    "local_power_balance_from_exciting",
    "pwp_power_decomposition",
    "pwp_power_flux",
]
