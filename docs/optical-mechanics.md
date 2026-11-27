# Optical force and torque

`compute_force_torque` calculates time-averaged electromagnetic loads after a
scattering solve. Analytic contractions of the wave coefficients give force
and torque without sampling a stress surface.

## Basic calculation

```python
import pyceles as pcl

simulation = pcl.Simulation(
    pcl.SimulationConfig(wavelength=550, n_medium=1.33, lmax=4, verbose=False),
    particles=[pcl.Sphere((0, 0, 0), 80, 1.59)],
)
source = pcl.PlaneWave(550, medium_n=1.33)
run = simulation.run(source, include_farfield=False)
loads = pcl.compute_force_torque(run)
force_N, torque_N_m = loads.in_si(length_unit_m=1e-9, field_unit_v_per_m=1e6)
```

Each result has Cartesian `force` and `torque` arrays with one row per selected
particle. Torque defaults to the particle's expansion centre. The example uses
nanometres for coordinates and assigns one source field unit to 1 MV/m.
`in_si` returns new arrays in newtons and newton metres; it does not infer laser
power from a field amplitude.

Force and torque are evaluated only when requested. A channel retained with
`ResultRetention.minimal()` contains the required solution data. The calculation
follows the run's postprocessing backend.

## Selection and repeated calculations

```python
import numpy as np

prepared = pcl.prepare_force_torque(run, particle_indices=np.array([0]))
first = prepared.compute(run)
other_run = simulation.run(source.with_polarization("TM"), include_farfield=False)
second = prepared.compute(other_run)
about_origin = second.about_origin(np.array([0.0, 0.0, 0.0]))
```

Preparation fixes selection, receiving order and load scope. Reuse it for
channels sharing the same configuration and particle-collection objects,
including channels of a block solve. Each call reads the current source and
solved coefficients and returns independent load arrays. New geometry requires
new preparation. Finite receiving tables are reused; periodic reception uses
the current channel's Bloch vector on each evaluation.

Selection preserves order and repeated indices. `about_origin` accepts one
common three-vector or one per selected particle and applies
`tau_O = tau_c + (c-O) cross F`. Force is shared with the original result; torque
is a new array. A one-shot calculation can instead pass `torque_origins`.

## Medium, particles and enclosed sources

The exterior host must be homogeneous, isotropic, nonmagnetic and passive.
Particle absorption is allowed.

| Exterior host | Supported load targets |
|---|---|
| Lossless | All supported particle responses, including spheroids and imported T matrices |
| Absorbing | Native spheres, layered spheres and PEC spheres at their actual outer boundaries |

Only selected targets need the boundary information in the second row. Other
supported particle types may still contribute to the scattering solution.
In an absorbing host, moving an enclosing surface adds host material that also
receives momentum and angular momentum. A circumscribing radius alone does not
identify an arbitrary particle's material surface.

The default `load_scope="particle"` reports the load on particle material.
`load_scope="particle_and_emitters"` includes enclosed prescribed emitters;
for a rigid body with attached emitters this gives their combined electromagnetic
load. Both scopes return one row per selected particle and agree when no source
is enclosed. The usual source-placement restrictions still apply.

Material-only loads subtract the local emitter load and its force moment about
the body centre. This separation requires a lossless immediate emitter region,
even though other layers and the exterior may absorb. An ideal point emitter
directly in absorbing material needs finite-emitter or local-cavity data for a
separate material load, as it does for absolute self-power/LDOS. The combined
finite-body load remains available.

Fully host-matched lossless material has exactly zero material load; its
enclosed sources can still give a combined load. A host-matched absorbing
volume also absorbs momentum, so it has no zero-load shortcut.

## Orders and convergence

Force in a lossless host requires the actual regular exciting field through
degree L+1, where L is the solved outgoing order. Pyceles receives this extra
shell during postprocessing without extending the particle T matrix or
inverting it. An under-resolved outgoing response still requires a new solve
at higher L.

| Control | Quantity refined | Where to set it |
|---|---|---|
| `SimulationConfig.lmax` | Solved outgoing response | Simulation configuration |
| `field_lmax` | Regular boundary field and transmitted emitter excitation | `compute_force_torque` or `prepare_force_torque` |
| `reaction_lmax` | Native emitter/interface response for material-only subtraction | `compute_force_torque` or `PreparedForceTorque.compute` |

The two postprocessing orders default independently to L+1. `field_lmax` must
be at least L+1; `reaction_lmax` must be at least L. Neither changes the solved
outgoing coefficients.

In an absorbing host, the regular field's self term contributes to the load,
so check `field_lmax` convergence. This order also resolves host-matched
enclosed radiation about the body centre. Native interface-dressed emission
remains at the solved order L. For material-only embedded loads, higher
`field_lmax` can refine transmitted excitation even in a lossless exterior;
ordinary enclosing loads there use only the regular degrees through L+1.
`reaction_lmax` separately refines the local source/interface response. Small
material loads obtained by subtraction need their own convergence check.

Solver residual, source projection, radial interpolation, MLFMM approximation
and periodic sums retain their existing accuracy controls. A tight residual
alone does not bound the errors from these other approximations.

## Methods and periodic cells

| Geometry | NumPy reception | CuPy reception |
|---|---|---|
| Finite | Pairwise, MLFMM | Pairwise, MLFMM |
| Periodic, fixed real Bloch vector | Ewald, Rayleigh, finite-image sums | Ewald, Rayleigh |

Reception follows the solve method by default. To check a few targets from an
MLFMM solution, use `reception="pairwise"`; this costs O(selected particles *
all particles) and does not correct errors already in the solved coefficients.
Periodic overrides are `"ewald"`, `"rayleigh"` and NumPy `"directsum"`, with the
configured shell/window controls. Periodic self images remain included.

A periodic row describes its object in the stated cell representative. A
whole-cell torque balance also needs angular momentum crossing the lateral
faces: cancelling face forces can still have different moments. Coherent
illumination requires a matching source superposition and solved coefficients;
for incoherent channels, average their calculated loads. Different Bloch
vectors are separate channels.

## Stress and units

All loads use the same Minkowski electromagnetic stress. With peak phasors
E and Hbar=Z0 H, relative permittivity epsilon=n^2 and outward unit normal u,
the traction divided by epsilon0 is

```text
tbar = Re[conj(epsilon) E (E*.u) + Hbar (Hbar*.u)] / 2
       - [Re(epsilon) |E|^2 + |Hbar|^2] u / 4.
```

Force integrates this traction and torque integrates its moment. Angular
selection rules yield sparse coefficient contractions. Absorbing-host radial
factors are evaluated at each selected spherical boundary. This supplies the
electromagnetic load; fluid pressure, hydrodynamics, Brownian motion and
layer-resolved mechanical loads require separate models.

`in_si` scales force by `epsilon0 * E_unit**2 * length_unit**2` and torque by
one additional length unit. For a dipole, the SI moment is
`epsilon0 * E_unit * length_unit**3 * amplitude * dipole_moment`; the amplitude
does not specify a finite field at the singular source point.

`OpticalForceTorque` retains host index, scope, origins, receiving method and
orders. Absorbing-host results also retain `boundary_radii` and, where used,
`enclosed_source_lmax`. `stress_model` records the fixed Minkowski definition.
These quantities accompany the arrays in `to_mapping()`:

```python
pcl.io.save_mapping_h5("loads.h5", mapping=loads.to_mapping(), group="optical_loads")
```

For a small separation scan with explicit force units and an isolated-particle
baseline, see [`examples/forces_demo.py`](../examples/forces_demo.py).
