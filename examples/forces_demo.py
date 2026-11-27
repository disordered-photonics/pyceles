"""Plot relative and net forces on two separated spheres in uniform light.

Each separation is a static solve under normal or tilted illumination.
Hollow markers identify restoring zeros along the separation coordinate.
Lengths are in nanometres; one field unit represents 1 MV/m. The figure
is saved to ``outputs/forces_demo``.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
from matplotlib.figure import Figure

import pyceles as pcl

WAVELENGTH = 800.0
HOST_INDEX = 1.33
RADIUS = 75.0
PARTICLE_INDEX = 2.5 + 0.02j
ANGLES = (0.0, 0.25)
N_POINTS = 61
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "forces_demo"


def _restoring_crossings(separation: np.ndarray, force: np.ndarray) -> np.ndarray:
    """Interpolate positive-to-negative crossings of the separation force."""
    rows = np.flatnonzero((force[:-1] >= 0) & (force[1:] < 0))
    return cast(
        np.ndarray,
        separation[rows]
        - force[rows]
        * ((separation[rows + 1] - separation[rows]) / (force[rows + 1] - force[rows])),
    )


def _force(
    config: pcl.SimulationConfig, source: pcl.PlaneWave, positions: np.ndarray
) -> np.ndarray:
    simulation = pcl.Simulation(
        config,
        particles=[pcl.Sphere(tuple(point), RADIUS, PARTICLE_INDEX) for point in positions],
    )
    run = simulation.run(source, include_farfield=False, retention=pcl.ResultRetention.minimal())
    loads = pcl.compute_force_torque(run)
    force, _ = loads.in_si(length_unit_m=1e-9, field_unit_v_per_m=1e6)
    return force


def main() -> None:
    config = pcl.SimulationConfig(
        wavelength=WAVELENGTH,
        n_medium=HOST_INDEX,
        lmax=5,
        solver_method="direct",
        operator_backend="numpy",
        compute_dtype="complex128",
        accum_dtype="complex128",
        radial_lut_dr=WAVELENGTH / 4096,
        verbose=False,
    )
    separations = np.linspace(0.5, 3.5, N_POINTS) * WAVELENGTH / HOST_INDEX
    figure = Figure(figsize=(8, 3.5), layout="constrained")
    relative_axis, net_axis = figure.subplots(1, 2)
    distance = separations * HOST_INDEX / WAVELENGTH
    marked_crossings = False
    for angle, color in zip(ANGLES, ("C0", "C1"), strict=True):
        source = pcl.PlaneWave(WAVELENGTH, medium_n=HOST_INDEX, polar_angle=angle)
        forces = []
        for separation in separations:
            # A geometry change requires new simulation and receiving state.
            positions = np.array([[-separation / 2, 0, 0], [separation / 2, 0, 0]])
            forces.append(_force(config, source, positions))
        values = np.asarray(forces)
        # At fixed pair centre, virtual work is F_relative * delta(separation).
        relative = (values[:, 1, 0] - values[:, 0, 0]) / 2
        net = values[:, :, 0].sum(axis=1)
        label = rf"$\theta={np.degrees(angle):.1f}^\circ$"
        relative_axis.plot(distance, relative / 1e-12, color=color, label=label)
        net_axis.plot(distance, net / 1e-12, color=color, label=label)
        crossings = _restoring_crossings(distance, relative)
        if len(crossings):
            relative_axis.plot(
                crossings,
                np.zeros_like(crossings),
                "o",
                color=color,
                markerfacecolor="white",
                label=None if marked_crossings else "Restoring zero",
            )
            marked_crossings = True
        if angle:
            isolated = _force(config, source, np.zeros((1, 3)))[0, 0]
            net_axis.axhline(
                2 * isolated / 1e-12, color="0.4", linestyle=":", label="Two isolated spheres"
            )
    for axis, label in ((relative_axis, "Relative force"), (net_axis, "Net force")):
        axis.axhline(0, color="0.5", linewidth=0.7)
        axis.set(xlabel="Separation / host wavelength", ylabel=f"{label} along x [pN]")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / "forces.png", dpi=160)


if __name__ == "__main__":
    main()
