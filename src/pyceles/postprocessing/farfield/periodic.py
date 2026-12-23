"""Periodic diffraction-order amplitudes and flux diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pyceles.core.conversions import plane_wave_basis, transformation_coefficients
from pyceles.core.indexing import iter_modes, n_modes
from pyceles.core.lattice import RectangularLattice2D, real_transverse_wavevector
from pyceles.core.particles import ParticleCollection
from pyceles.core.periodic import plane_wave_k_parallel
from pyceles.core.periodic.types import periodic_source_k_parallel
from pyceles.core.radial import passive_wavenumber
from pyceles.core.sources import BlochPlaneWave, DipoleCollection, DipoleSource, PlaneWave
from pyceles.core.sources.embedded import locate_dipole_source
from pyceles.core.sources.plane_wave import _plane_wave_geometry
from pyceles.core.spherical import spherical_functions_trigon

from .orders import DiffractionOrders, enumerate_diffraction_orders_rectangular
from .power import PowerBalance, PowerFluxDecomposition

if TYPE_CHECKING:
    from pyceles.simulation import ChannelResult


@dataclass(frozen=True)
class PeriodicOutgoingAmplitudes:
    """TE/TM outgoing orders at finite upper/lower reference planes.

    Upward waves use +kz, downward waves use -kz. Their phases are
    exp(i*(q_mn.rho +/- kz*(z-reference_z))). Reference planes are ordered
    (upper, lower). No incident wave or plane-wave power normalization is
    implied, and absorbing hosts require an explicit reciprocal cutoff.
    """

    orders: DiffractionOrders
    up_amplitudes: np.ndarray
    down_amplitudes: np.ndarray
    reference_z: tuple[float, float]
    k_parallel: np.ndarray
    unit_cell_area: float
    output_bmax: float | None

    def to_mapping(self) -> dict[str, object]:
        """Return field amplitudes and their finite-plane interpretation for I/O."""
        return dict(
            order_mn=np.column_stack((self.orders.m, self.orders.n)),
            order_k_parallel=self.orders.k_parallel,
            order_kz=self.orders.kz,
            order_propagating=self.orders.propagating,
            up_amplitudes=self.up_amplitudes,
            down_amplitudes=self.down_amplitudes,
            reference_z=self.reference_z,
            k_parallel=self.k_parallel,
            unit_cell_area=self.unit_cell_area,
            output_bmax=self.output_bmax,
        )


@dataclass(frozen=True)
class PeriodicOrderAmplitudes:
    """Order-domain periodic amplitudes before flux normalization.

    The scattered payload is expressed on the two longitudinal branches:
    - `scattered_up_amplitudes`: order waves with `+kz`
    - `scattered_down_amplitudes`: order waves with `-kz`

    `reflected_amplitudes` and `transmitted_amplitudes` are derived from the
    branch amplitudes plus incidence direction bookkeeping, and include the
    incident `(m, n) = (0, 0)` component in `transmitted_amplitudes`.
    """

    order_mn: np.ndarray
    order_k_parallel: np.ndarray
    order_kz: np.ndarray
    order_propagating: np.ndarray
    scattered_up_amplitudes: np.ndarray
    scattered_down_amplitudes: np.ndarray
    incident_polarization: np.ndarray
    incidence_sign: float
    incident_k_parallel: np.ndarray
    unit_cell_area: float
    output_bmax: float | None

    def to_mapping(self) -> dict[str, object]:
        """Serialize the independent amplitudes in their global-origin frame."""
        return {
            "order_mn": self.order_mn,
            "order_k_parallel": self.order_k_parallel,
            "order_kz": self.order_kz,
            "order_propagating": self.order_propagating,
            "scattered_up_amplitudes": self.scattered_up_amplitudes,
            "scattered_down_amplitudes": self.scattered_down_amplitudes,
            "incident_polarization": self.incident_polarization,
            "incidence_sign": self.incidence_sign,
            "incident_k_parallel": self.incident_k_parallel,
            "unit_cell_area": self.unit_cell_area,
            "output_bmax": self.output_bmax,
        }

    @property
    def reflected_amplitudes(self) -> np.ndarray:
        return (
            self.scattered_down_amplitudes
            if self.incidence_sign > 0
            else self.scattered_up_amplitudes
        )

    @property
    def _transmitted_scatter(self) -> np.ndarray:
        return (
            self.scattered_up_amplitudes
            if self.incidence_sign > 0
            else self.scattered_down_amplitudes
        )

    @property
    def transmitted_amplitudes(self) -> np.ndarray:
        """Add the incident wave only to the specular order."""
        total = self._transmitted_scatter.copy()
        total[np.all(self.order_mn == 0, axis=1)] += self.incident_polarization
        return total


@dataclass(frozen=True)
class PeriodicFarFieldPayload(PeriodicOrderAmplitudes):
    """Discrete periodic-order amplitudes plus cell-normalized power balance."""

    lattice_a1: np.ndarray
    lattice_a2: np.ndarray
    reflected_flux_per_order: np.ndarray
    transmitted_flux_per_order: np.ndarray
    incident_flux: float
    power: PowerBalance

    def to_mapping(self, *, flat: bool = False) -> dict[str, object]:
        """Serialize independent amplitudes and normalized flux diagnostics."""
        result = super().to_mapping()
        result.update(
            lattice_a1=self.lattice_a1,
            lattice_a2=self.lattice_a2,
            reflected_flux_per_order=self.reflected_flux_per_order,
            transmitted_flux_per_order=self.transmitted_flux_per_order,
            incident_flux=self.incident_flux,
        )
        if flat:
            result.update(self.power.to_mapping(flat=True))
        else:
            result["power"] = self.power.to_mapping()
        return result


def _incidence_sign(source: PlaneWave | BlochPlaneWave) -> float:
    return _plane_wave_geometry(source).direction_sign


def _incidence_cosine(source: PlaneWave | BlochPlaneWave) -> float:
    return abs(float(complex(_plane_wave_geometry(source).cos_beta).real))


def _incident_order_polarization(source: PlaneWave | BlochPlaneWave, *, k: complex) -> np.ndarray:
    """Express the incident zero order in its global-origin TE/TM frame.

    The source amplitude is specified at its own finite reference point. At
    an exact pole its azimuth also rotates the source Jones axes relative to
    the zero order's fixed Cartesian frame.
    """
    geometry = _plane_wave_geometry(source, k=k)
    a_te, a_tm = source.jones_coefficients()
    if isinstance(source, PlaneWave) and source.polar_angle in (0.0, np.pi):
        ca, sa = np.cos(geometry.azimuth), np.sin(geometry.azimuth)
        sign = geometry.direction_sign
        a_te, a_tm = ca * a_te + sign * sa * a_tm, -sign * sa * a_te + ca * a_tm
    phase = np.exp(-1j * np.dot(geometry.wavevector, geometry.reference_point))
    return np.asarray(
        complex(source.amplitude) * phase * np.asarray([a_te, a_tm]), dtype=np.complex128
    )


def _order_mode_coefficients(
    *,
    lmax: int,
    k: complex,
    k_parallel: np.ndarray,
    kz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return upward TE/TM tables and the TE reflection sign for each mode."""
    kp = np.linalg.norm(k_parallel, axis=1)
    alpha = np.arctan2(k_parallel[:, 1], k_parallel[:, 0])
    pi, tau = spherical_functions_trigon(kz / k, kp / k, lmax, xp=np)
    te = np.empty((len(kp), n_modes(lmax)), dtype=np.complex128)
    tm = np.empty_like(te)
    reflection = np.empty(n_modes(lmax), dtype=float)
    # Azimuthal phases depend on m alone, not degree or SVWF polarization.
    phases = np.exp(1j * alpha[:, None] * np.arange(-lmax, lmax + 1))
    for svwf_pol, l, m, idx in iter_modes(lmax):
        phase = phases[:, m + lmax]
        te[:, idx] = transformation_coefficients(pi, tau, svwf_pol, l, m, 1, dagger=False) * phase
        tm[:, idx] = transformation_coefficients(pi, tau, svwf_pol, l, m, 2, dagger=False) * phase
        # At fixed sin(beta), reversing kz multiplies pi by (-1)^(l+m)
        # and tau by its negative, also for complex kz. TM has opposite parity.
        reflection[idx] = (-1) ** (l + m + svwf_pol)
    return te, tm, reflection


# Soft CPU tile targets: 32,768 entries per angular table, 65,536
# particle/order pairs per phase tile (about 1 MiB in complex128).
_ORDER_TABLE_ENTRIES = 32768
_ORDER_PHASE_PAIRS = 65536


def _add_outgoing_amplitudes(
    outgoing: PeriodicOutgoingAmplitudes,
    *,
    positions: np.ndarray,
    coeffs: np.ndarray,
    lmax: int,
    k: complex,
) -> None:
    """Add one outgoing expansion family to an owned order-amplitude sink."""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    x = np.asarray(coeffs, dtype=np.complex128).reshape(len(pos), n_modes(lmax))
    active = np.any(x != 0, axis=1)
    if not np.all(active):
        pos, x = pos[active], x[active]
    if not len(pos):
        return
    k_c = complex(k)
    area = outgoing.unit_cell_area
    orders = outgoing.orders
    n_orders = len(orders.m)
    if np.any(orders.kz == 0):
        raise ValueError(
            "Outgoing amplitudes at a grazing Rayleigh-threshold order need a limiting prescription"
        )
    # Bound both order-by-mode tables and the order-by-particle phases.
    batch_size = max(1, _ORDER_TABLE_ENTRIES // n_modes(lmax))
    for start in range(0, n_orders, batch_size):
        batch = slice(start, start + batch_size)
        kp, kz = orders.k_parallel[batch], orders.kz[batch]
        te, tm, reflection = _order_mode_coefficients(lmax=lmax, k=k_c, k_parallel=kp, kz=kz)
        up = np.zeros_like(te)
        down = np.zeros_like(te)
        step = max(1, _ORDER_PHASE_PAIRS // len(kz))
        for first in range(0, len(pos), step):
            particles = slice(first, first + step)
            xyz = pos[particles]
            transverse = kp @ xyz[:, :2].T
            # Keep each exponential relative to its own plane to avoid growing
            # evanescent intermediates when the whole cell is translated.
            for sign, z0, modes in (
                (1, outgoing.reference_z[0], up),
                (-1, outgoing.reference_z[1], down),
            ):
                phase = (sign * kz[:, None]) * (xyz[:, 2] - z0)
                phase += transverse
                np.multiply(phase, -1j, out=phase)
                np.exp(phase, out=phase)
                modes += phase @ x[particles]
                del phase

        down *= reflection
        pref = (2 * np.pi) / (area * k_c * kz)
        outgoing.up_amplitudes[batch, 0] += pref * np.einsum("ij,ij->i", up, te)
        outgoing.up_amplitudes[batch, 1] += pref * np.einsum("ij,ij->i", up, tm)
        outgoing.down_amplitudes[batch, 0] += pref * np.einsum("ij,ij->i", down, te)
        outgoing.down_amplitudes[batch, 1] -= pref * np.einsum("ij,ij->i", down, tm)


def periodic_outgoing_amplitudes(
    *,
    lattice: RectangularLattice2D,
    positions: np.ndarray,
    coeffs: np.ndarray,
    lmax: int,
    k: complex,
    k_parallel: np.ndarray,
    output_bmax: float | None = None,
    reference_z: tuple[float, float] = (0.0, 0.0),
) -> PeriodicOutgoingAmplitudes:
    """Transform outgoing SVWF arrays without imposing an incident source.

    The prefactor is 2*pi/(area*k*kz). Finite reference planes avoid growing
    evanescent phase factors when a source is far from the global origin.
    Choose them outside the source slab when reconstructing physical fields.
    """
    wave_number = passive_wavenumber(k)
    if len(reference_z) != 2 or not np.all(np.isfinite(reference_z)):
        raise ValueError("reference_z must contain two finite heights")
    q = real_transverse_wavevector(k_parallel)
    orders = enumerate_diffraction_orders_rectangular(
        lattice=lattice,
        k_parallel_incident=q,
        k=wave_number,
        output_bmax=output_bmax,
    )
    out = PeriodicOutgoingAmplitudes(
        orders,
        np.zeros((len(orders.m), 2), dtype=np.complex128),
        np.zeros((len(orders.m), 2), dtype=np.complex128),
        (float(reference_z[0]), float(reference_z[1])),
        q,
        float(lattice.area),
        output_bmax,
    )
    _add_outgoing_amplitudes(out, positions=positions, coeffs=coeffs, lmax=lmax, k=wave_number)
    return out


def compute_periodic_outgoing_amplitudes(
    run: ChannelResult,
    *,
    output_bmax: float | None = None,
) -> PeriodicOutgoingAmplitudes:
    """Outgoing orders of one periodic channel at its source-slab boundaries.

    Plane-wave channels contain particle-scattered waves. Dipole arrays also
    include direct host-source emission; embedded emission is already part of
    the solved outgoing coefficients. The same amplitude definition applies
    in absorbing hosts without assigning infinite-distance radiation power.
    """
    periodic = run.config.periodic
    if periodic is None:
        raise ValueError("Outgoing periodic orders require a periodic channel")
    q = periodic_source_k_parallel(periodic, run.source)
    host = None
    heights = np.r_[
        run.positions[:, 2] - run.circumscribing_radii,
        run.positions[:, 2] + run.circumscribing_radii,
    ]
    if isinstance(run.source, (DipoleSource, DipoleCollection)):
        # Outgoing waves already contain embedded emission. Only the host
        # subset is needed here, so no local interface solve is prepared.
        prepared = run._dipole_source
        placement = (
            prepared.placement
            if prepared is not None
            else locate_dipole_source(
                ParticleCollection.from_particles(run.particles),
                run.source,
                lattice=periodic.lattice,
                k_parallel=q,
            )
        )
        host = placement.host_source
        active = np.any(host.outgoing_coeffs() != 0, axis=1)
        heights = np.r_[heights, host.source_positions()[active, 2]]
    reference_z = (float(heights.max()), float(heights.min())) if len(heights) else (0.0, 0.0)
    out = periodic_outgoing_amplitudes(
        lattice=periodic.lattice,
        positions=run.positions,
        coeffs=run.coeffs,
        lmax=run.config.lmax,
        k=run.k,
        k_parallel=q,
        reference_z=reference_z,
        output_bmax=periodic.options.output_bmax if output_bmax is None else output_bmax,
    )
    if host is not None:
        _add_outgoing_amplitudes(
            out, positions=host.source_positions(), coeffs=host.outgoing_coeffs(), lmax=1, k=run.k
        )
    return out


def periodic_outgoing_flux(
    outgoing: PeriodicOutgoingAmplitudes,
    *,
    k: complex,
    n_medium: complex,
    z_above: float | None = None,
    z_below: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward power per cell/order through finite upper and lower planes.

    Integrating one cell eliminates cross-order interference for real q.
    Evaluate the full complex TE/TM Maxwell basis, retaining evanescent flux
    in absorbing hosts. This is finite-plane flux, not R/T normalization.
    """
    upper, lower = outgoing.reference_z
    z_above = upper if z_above is None else float(z_above)
    z_below = lower if z_below is None else float(z_below)
    if not np.all(np.isfinite([z_above, z_below])) or z_above < upper or z_below > lower:
        raise ValueError("Flux planes must be finite and outside the outgoing reference slab")
    fluxes = []
    for sign, amplitude, distance in (
        (1, outgoing.up_amplitudes, z_above - upper),
        (-1, outgoing.down_amplitudes, z_below - lower),
    ):
        flux = np.zeros(len(outgoing.orders.m), dtype=float)
        # Keep Maxwell-vector work bounded, as in exterior E/H reconstruction.
        for start in range(0, len(flux), 4096):
            stop = min(start + 4096, len(flux))
            kz = sign * outgoing.orders.kz[start:stop]
            e_te, e_tm, h_te, h_tm = plane_wave_basis(
                k=k, k_parallel=outgoing.orders.k_parallel[start:stop], kz=kz
            )
            weights = amplitude[start:stop] * np.exp(1j * kz * distance)[:, None]
            e = weights[:, 0, None] * e_te + weights[:, 1, None] * e_tm
            h = complex(n_medium) * (weights[:, 0, None] * h_te + weights[:, 1, None] * h_tm)
            flux[start:stop] = sign * outgoing.unit_cell_area / 2 * np.cross(e, h.conj())[:, 2].real
        fluxes.append(flux)
    return fluxes[0], fluxes[1]


def periodic_order_amplitudes(
    *,
    source: PlaneWave | BlochPlaneWave,
    lattice: RectangularLattice2D,
    positions: np.ndarray,
    coeffs: np.ndarray,
    lmax: int,
    k: complex,
    output_bmax: float | None = None,
) -> PeriodicOrderAmplitudes:
    """Compute branch-resolved periodic order amplitudes.

    This returns branch-resolved amplitudes for periodic exterior field
    reconstruction. Lossless-host power diagnostics are built on this payload;
    complex-host amplitudes are meaningful at finite distance but are not
    normalized into infinite-distance power.

    The SVWF-to-PVWF prefactor follows the CELES/SMUTHI convention:
    `2*pi / (A * k * kz)`, where `A` is the unit-cell area.
    """
    k_c = passive_wavenumber(k)
    kp_inc = plane_wave_k_parallel(source)
    outgoing = periodic_outgoing_amplitudes(
        lattice=lattice,
        positions=positions,
        coeffs=coeffs,
        lmax=lmax,
        k=k_c,
        k_parallel=kp_inc,
        output_bmax=output_bmax,
    )
    orders = outgoing.orders
    n_orders = len(orders.m)
    return PeriodicOrderAmplitudes(
        order_mn=np.column_stack((orders.m, orders.n)).astype(np.int32, copy=False),
        order_k_parallel=np.asarray(orders.k_parallel, dtype=float).reshape(n_orders, 2),
        order_kz=np.asarray(orders.kz, dtype=np.complex128).reshape(n_orders),
        order_propagating=np.asarray(orders.propagating, dtype=bool).reshape(n_orders),
        scattered_up_amplitudes=outgoing.up_amplitudes,
        scattered_down_amplitudes=outgoing.down_amplitudes,
        incident_polarization=_incident_order_polarization(source, k=k_c),
        incidence_sign=_incidence_sign(source),
        incident_k_parallel=np.asarray(kp_inc, dtype=float).reshape(2),
        unit_cell_area=outgoing.unit_cell_area,
        output_bmax=outgoing.output_bmax,
    )


def _flux_parameters(
    source: PlaneWave | BlochPlaneWave, k: float, n_medium: complex
) -> tuple[float, float, float]:
    if complex(k).imag != 0.0:
        raise ValueError(
            "Periodic power normalization requires a lossless host; use "
            "`periodic_order_amplitudes` for finite-distance complex-host fields."
        )
    k_f = float(complex(k).real)
    if k_f <= 0.0 or not np.isfinite(k_f):
        raise ValueError(f"`k` must be finite and positive. Got {k!r}.")
    n_c = complex(n_medium)
    if n_c.imag != 0.0:
        raise ValueError("Periodic power normalization requires a lossless host medium.")
    n_real = float(n_c.real)
    if n_real <= 0.0 or not np.isfinite(n_real):
        raise ValueError(f"`n_medium` must be positive and real. Got {n_medium!r}.")
    cosine = _incidence_cosine(source)
    if cosine == 0:
        raise ValueError(
            "Periodic power normalization requires a propagating BlochPlaneWave incidence."
        )
    return k_f, n_real, n_real * cosine / 2


def _periodic_payload(
    orders: PeriodicOrderAmplitudes,
    *,
    lattice_a1: np.ndarray,
    lattice_a2: np.ndarray,
    k: float,
    n_medium: float,
    incident_weight: float,
) -> PeriodicFarFieldPayload:
    """Normalize direct and coherently mixed amplitudes by the same flux measure."""
    area = orders.unit_cell_area
    weight = np.where(
        orders.order_propagating, n_medium * np.abs(orders.order_kz.real) / (2 * k), 0.0
    )
    zero = np.all(orders.order_mn == 0, axis=1)
    if np.count_nonzero(zero) != 1 or not np.all(orders.order_propagating[zero]):
        raise ValueError(
            "Periodic power normalization requires the propagating specular order; "
            "increase `output_bmax` or use `periodic_order_amplitudes` for a truncated table."
        )
    incident = orders.incident_polarization
    incident_flux = incident_weight * float(np.sum(np.abs(incident) ** 2))
    if incident_flux <= 0.0 or not np.isfinite(incident_flux):
        raise ValueError("Incident periodic power normalization is non-finite or non-positive.")

    def flux(amplitudes: np.ndarray) -> np.ndarray:
        return weight * np.sum(np.abs(amplitudes) ** 2, axis=1)

    reflected = flux(orders.reflected_amplitudes)
    transmitted = flux(orders.transmitted_amplitudes)
    # Only the specular order interferes. Retain its scattered amplitude
    # directly, even when adding it to the incident wave rounds it away.
    scatter = orders._transmitted_scatter
    cross = 2 * np.sum(weight[zero, None] * (incident.conj() * scatter[zero]).real)
    up = orders.incidence_sign > 0
    transmission = PowerFluxDecomposition(
        direction="forward" if up else "backward",
        initial_power=incident_flux * area,
        scattered_power=float(np.sum(flux(scatter)) * area),
        interference_power=float(cross * area),
        total_power=float(np.sum(transmitted) * area),
    )
    reflected_power = float(np.sum(reflected) * area)
    reflection = PowerFluxDecomposition(
        direction="backward" if up else "forward",
        initial_power=0,
        scattered_power=reflected_power,
        interference_power=0,
        total_power=reflected_power,
    )
    return PeriodicFarFieldPayload(
        lattice_a1=lattice_a1,
        lattice_a2=lattice_a2,
        unit_cell_area=area,
        incident_k_parallel=orders.incident_k_parallel,
        output_bmax=orders.output_bmax,
        order_mn=orders.order_mn,
        order_k_parallel=orders.order_k_parallel,
        order_kz=orders.order_kz,
        order_propagating=orders.order_propagating,
        scattered_up_amplitudes=orders.scattered_up_amplitudes,
        scattered_down_amplitudes=orders.scattered_down_amplitudes,
        incidence_sign=orders.incidence_sign,
        incident_polarization=incident,
        reflected_flux_per_order=reflected,
        transmitted_flux_per_order=transmitted,
        incident_flux=incident_flux,
        power=PowerBalance(
            forward=transmission if up else reflection,
            backward=reflection if up else transmission,
        ),
    )


def mix_periodic_farfield_payloads(
    first: PeriodicFarFieldPayload,
    second: PeriodicFarFieldPayload,
    *,
    source: PlaneWave | BlochPlaneWave,
    a_first: complex,
    a_second: complex,
    k: float,
    n_medium: complex,
) -> PeriodicFarFieldPayload:
    """Coherently combine two order-aligned periodic channel payloads.

    The two inputs must share one diffraction-order geometry, as TE/TM basis
    channels from the same periodic block solve do. Mixing their order
    amplitudes is exactly equivalent to re-evaluating the periodic far-field
    transform on the mixed coefficient vector.
    """
    structural_arrays = (
        "lattice_a1",
        "lattice_a2",
        "incident_k_parallel",
        "order_mn",
        "order_k_parallel",
        "order_kz",
        "order_propagating",
    )
    for name in structural_arrays:
        lhs = np.asarray(getattr(first, name))
        rhs = np.asarray(getattr(second, name))
        if lhs.shape != rhs.shape or not np.array_equal(lhs, rhs):
            raise ValueError(
                "Cannot mix periodic channels with different order geometry: "
                f"field '{name}' differs."
            )
    if first.unit_cell_area != second.unit_cell_area:
        raise ValueError("Cannot mix periodic channels with different unit-cell areas.")
    if first.output_bmax != second.output_bmax:
        raise ValueError("Cannot mix periodic channels with different output_bmax values.")

    if first.incidence_sign != second.incidence_sign or first.incidence_sign != _incidence_sign(
        source
    ):
        raise ValueError("Cannot mix periodic channels with different incidence directions.")

    def mix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a_first * a + a_second * b

    orders = PeriodicOrderAmplitudes(
        unit_cell_area=first.unit_cell_area,
        incident_k_parallel=first.incident_k_parallel,
        output_bmax=first.output_bmax,
        order_mn=first.order_mn,
        order_k_parallel=first.order_k_parallel,
        order_kz=first.order_kz,
        order_propagating=first.order_propagating,
        scattered_up_amplitudes=mix(first.scattered_up_amplitudes, second.scattered_up_amplitudes),
        scattered_down_amplitudes=mix(
            first.scattered_down_amplitudes, second.scattered_down_amplitudes
        ),
        incident_polarization=mix(first.incident_polarization, second.incident_polarization),
        incidence_sign=first.incidence_sign,
    )
    k_f, n_real, incident_weight = _flux_parameters(source, k, n_medium)
    return _periodic_payload(
        orders,
        lattice_a1=first.lattice_a1,
        lattice_a2=first.lattice_a2,
        k=k_f,
        n_medium=n_real,
        incident_weight=incident_weight,
    )


def periodic_plane_wave_orders(
    *,
    source: PlaneWave | BlochPlaneWave,
    lattice: RectangularLattice2D,
    positions: np.ndarray,
    coeffs: np.ndarray,
    lmax: int,
    k: float,
    n_medium: complex,
    output_bmax: float | None = None,
) -> PeriodicFarFieldPayload:
    """Compute periodic reflected/transmitted order amplitudes and `R/T/A`.

    This follows the CELES/SMUTHI SVWF-to-PVWF convention for periodic orders:
    each order coefficient uses the `2*pi/(A*k*kz)` prefactor, where `A` is
    unit-cell area and `kz` is the branch-selected longitudinal wavevector with
    non-negative imaginary part.

    The default table contains all propagating orders. An explicit cutoff
    may add evanescent orders but must retain every propagating order.
    Use `periodic_order_amplitudes` for truncated or complex-host fields.
    """
    k_f, n_real, incident_weight = _flux_parameters(source, k, n_medium)
    orders_payload = periodic_order_amplitudes(
        source=source,
        lattice=lattice,
        positions=positions,
        coeffs=coeffs,
        lmax=int(lmax),
        k=k_f,
        output_bmax=output_bmax,
    )

    # A sub-k cutoff can still be complete on a sparse reciprocal lattice.
    # Only this case needs a geometry check. Mixed channels reuse the same
    # validated order table, and no scattered amplitudes are recomputed.
    if output_bmax is not None and output_bmax < k_f:
        propagating = enumerate_diffraction_orders_rectangular(
            lattice=lattice, k_parallel_incident=orders_payload.incident_k_parallel, k=k_f
        )
        if np.count_nonzero(orders_payload.order_propagating) != len(propagating.m):
            raise ValueError(
                "Periodic power requires all propagating orders, including the specular order. "
                "Increase `output_bmax` or use `periodic_order_amplitudes` for a truncated table."
            )
    return _periodic_payload(
        orders_payload,
        lattice_a1=np.asarray(lattice.a1, dtype=float),
        lattice_a2=np.asarray(lattice.a2, dtype=float),
        k=k_f,
        n_medium=n_real,
        incident_weight=incident_weight,
    )


__all__ = [
    "PeriodicFarFieldPayload",
    "PeriodicOrderAmplitudes",
    "PeriodicOutgoingAmplitudes",
    "compute_periodic_outgoing_amplitudes",
    "mix_periodic_farfield_payloads",
    "periodic_order_amplitudes",
    "periodic_outgoing_amplitudes",
    "periodic_outgoing_flux",
    "periodic_plane_wave_orders",
]
