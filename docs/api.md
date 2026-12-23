# API map

This page is a curated map of the intended public API. It is not generated from
docstrings yet, and it intentionally does not list every importable internal
module.

## Simulation workflow

Most user workflows start from:

- `pyceles.SimulationConfig`
- `pyceles.Simulation`
- `pyceles.SimulationResult` for one directly solved source
- `pyceles.ChannelResult` for a channel owned by a block result
- `pyceles.MultiSourceResult` and `pyceles.MultiSourceSolveResult`
- `pyceles.PolarizationResult`
- `pyceles.ResultRetention`

The high-level pattern is:

```python
import pyceles as pcl

config = pcl.SimulationConfig(...)
simulation = pcl.Simulation(config, particles=[...])
result = simulation.run(source)

multi = simulation.run_sources({"left": source_a, "right": source_b})
polarized = simulation.run_polarizations(jones_source)
```

## Linear solvers and precision

`SimulationConfig.solver_method` accepts `direct`, `gmres`, `fgmres`, `lgmres`,
`bicgstab`, `gcro`, `gcrotmk`, and `lsqr` (default: `gmres`). NumPy/SciPy provides direct,
GMRES, BiCGSTAB, LGMRES, GCROTMK, and reference LSQR; CuPy provides direct and
native GMRES, FGMRES, LGMRES, BiCGSTAB, harmonic GCRO-DR, and LSQR. CuPy GMRES
also handles a two-dimensional right-hand side with native block GMRES. For
this block path, both the operator and an optional preconditioner must accept
the `(n, nrhs)` input directly; vector-only callables should use one
independent solve per right-hand side. `fgmres` and `gcro` are CuPy-only,
while `gcrotmk` is SciPy-only. LSQR is a single-RHS
method and requires an exact Hermitian-adjoint prepared operator. Exact adjoints
are available for pairwise finite coupling and periodic Rayleigh, Ewald, and
direct-sum operators when the selected particle-T representation provides its
forward and adjoint actions (including explicit dense blocks). Built-in
spheroids and imported T matrices use the same explicit dense-block actions,
including the exact conjugate transpose. Finite MLFMM
coupling exposes the Hermitian adjoint of its sampled approximation on both
NumPy and CuPy. At every sampled depth, CuPy streams bounded reverse
frontiers and reuses the device translation tables for exact-near work.
Imported `TMatrixParticle` blocks are explicit dense groups, so their exact
conjugate-transpose action is available even though their underlying geometry
and internal fields are opaque. This algebraic capability should not be
confused with shape/material derivatives, which require additional model data.
Periodic direct-sum remains a NumPy/reference-only coupling
path; CuPy periodic preparation accepts Ewald and Rayleigh. LSQR uses
`solver_maxiter` as its iteration budget;
the common `solver_restart` setting has no effect. GCRO is a forward-only
harmonic-recycling method with a single-RHS recurrence; multi-RHS workflows
solve each column independently rather than using block GCRO. It exposes only
`solver_gcro_recycle_dim` in addition to the common restart/tolerance/budget
controls, while its extraction policy remains fixed internally. The initial
GCRO path does not accept a custom preconditioner. Solver selection is always
explicit (with restarted GMRES as the high-level default); pyceles does not
guess a method from system size. Explicit `direct` assembles and factorizes the
full dense operator, so callers are responsible for ensuring that it fits
available memory.

Backend-native CuPy recurrence functions and result records are implementation
details. Applications should use the high-level solver functions and their
common `LinearSolveResult` contract.

`compute_dtype` controls compact operator and contraction arithmetic, while
`accum_dtype` sets the wider precision budget for reductions on paths that
support it. Native CuPy Krylov routines honor this policy; SciPy Krylov
routines retain SciPy's own internal arithmetic. Periodic Ewald scalar lattice
sums retain complex128 arithmetic to mitigate cancellation even when compact
operator data use complex64. This is not a guarantee of lattice-sum accuracy.

Automatic Ewald preparation resolves eta and both finite shell windows jointly
at the requested scalar degree, using representative physical pairs, the
regular self term, independent shell-tail checks and adjacent-split agreement.
Verification extends the shell series beyond the retained execution windows;
those extra shells need not be paid for during every action. The resulting
windows are shared by NumPy and CuPy. The conditioning screen
uses `shell_tolerance` with a degree-local absolute floor of one hundredth of
that tolerance; it is empirical, not a rigorous error bound. Missing parameters
must qualify within `max_shells`, otherwise preparation raises a
`PeriodicEwaldConvergenceError`. Explicit parameters remain fixed; specifying
eta and both shell counts bypasses automatic screening.

## Finite MLFMM configuration

Select `coupling_backend="mlfmm"` for finite particle clusters. For explicit
hierarchy and sampling controls, use `MLFMMOptions` from
`pyceles.core.operators`:

```python
from pyceles import SimulationConfig
from pyceles.core.operators import MLFMMOptions

config = SimulationConfig(
    operator_backend="cupy",
    coupling_backend="mlfmm",
    compute_dtype="complex64",
    accum_dtype="complex128",
    mlfmm_options=MLFMMOptions(max_leaf_particles=32),
)
```

If `mlfmm_options=None`, NumPy uses an occupancy target of 8 and CuPy uses 32.
An explicit `MLFMMOptions()` uses its own default of 8 on either backend.
`max_depth=12` caps the uniform hierarchy; `leaf_size_radius_factor=4.0`
constrains leaf size using the largest circumscribing radius. These constraints
can prevent reaching the occupancy target. Resolved depths 0 and 1 use direct
pairwise coupling, depth 2 uses one sampled level, and deeper trees use all
active sampled levels. `accuracy_level=3`, `order_additive=2` and
`angular_grid_factor=1.0` are the default angular controls. See
[performance.md](performance.md#finite-cluster-mlfmm) for their numerical meaning.

Finite pairwise, finite MLFMM, and periodic coupling actions accept a
linear-system vector or a matrix with shape `(n_unknowns, nrhs)` for the
supported backends. Block Krylov solver support depends on the selected
solver. Sampled-far MLFMM transport uses complex128. `compute_dtype` controls
exact-near arithmetic and the coupling output precision.

## Periodic Ewald cache policies

`SimulationConfig.cache_translation_blocks=True` with standalone periodic
Ewald retains the expanded modal matrix for BLAS actions. With caching off,
Ewald computes structural sums in bounded source batches. Rayleigh instead
retains its selected exact-near structural channels and uses reciprocal scans
for the far action.

The low-level `PeriodicCouplingOperator` and `CuPyPeriodicCouplingOperator`
also accept `cache_structural_sums=True` for standalone Ewald, mutually
exclusive with `cache_blocks=True`. This experimental interface retains compact
structural channels and contracts them on each action. It is available through
the low-level constructors. Storage grows quadratically with particle count.
See [the periodic performance notes](performance.md#periodic-reference-phases).

## Particles

Particle descriptors are passed to `Simulation`:

- `pyceles.Sphere`
- `pyceles.PECSphere`
- `pyceles.LayeredSphere`
- `pyceles.Spheroid`
- `pyceles.TMatrixParticle`
- `pyceles.ParticleCollection`
- `pyceles.spheres_from_arrays`
- `pyceles.pec_spheres_from_arrays`
- `pyceles.layered_spheres_from_arrays`
- `pyceles.spheroids_from_arrays`

`ParticleCollection.from_archetypes(...)` is the generic constructor for many
instances that reuse immutable particle metadata. See
[particle_storage.md](particle_storage.md) for storage and preparation
semantics.

Use `pyceles.load_tmatrix_h5(path, wavelength=...)` (or
`wavelength_index=...`) to import a standard spectral dense T-matrix file. The
returned `TMatrixData.as_particle(...)` descriptor can be reused for multiple
instances; callers provide the simulation wavelength, host index, and
circumscribing radius. The conversion validates that context before metadata
is discarded. Callers may rotate the dense block explicitly with
`pyceles.core.rotate_svwf_tmatrix_block`.

## Sources

Common source descriptors include:

- `pyceles.PlaneWave`
- `pyceles.BlochPlaneWave`
- `pyceles.GaussianBeam`
- `pyceles.LaguerreGaussianBeam`
- `pyceles.FocusedLaguerreGaussianBeam`
- `pyceles.BesselBeam`
- `pyceles.CartesianPolarizedBesselBeam`
- `pyceles.CartesianPolarizedFocusedLaguerreGaussianBeam`
- `pyceles.AngularSpectrumSLMSource`
- `pyceles.SLMSource`
- `pyceles.DipoleSource`
- `pyceles.DipoleCollection`
- `pyceles.FinitePlaneSource`

`PlaneWave` specifies its amplitude at `focal_point`. Dipole moments are
specified at their finite emitter positions. Both support finite E/H evaluation
in passive absorbing hosts; point-dipole self-power there requires a microscopic
emitter model. Bessel rings specify their spectral amplitude at finite `center`
and also support passive complex hosts, including angular-spectrum modulation.
Gaussian and focused profile/pupil models require a nonabsorbing host; use
`FinitePlaneSource` to prescribe a boundary in an absorbing host.

`Simulation` supports passive absorbing hosts with finite pairwise or MLFMM
coupling on NumPy and CuPy, including source blocks and coherent polarization
channels.
The host index must be finite with positive real and nonnegative imaginary
parts. CPU periodic `directsum`, Ewald, and Rayleigh coupling, along with CuPy
Ewald and Rayleigh coupling, also accept passive complex hosts when
illumination has a real transverse Bloch vector.
Use `BlochPlaneWave` to prescribe nonzero real transverse wavevectors; an
angle-defined `PlaneWave` is supported in an absorbing host at normal
incidence. Periodic CuPy `directsum` and absorbing-host diffraction
efficiencies are unavailable.

Custom `LocalExpansionSource` implementations expose `outgoing_lmax` and
`outgoing_coeffs(*, dtype=...)` with one row per emitter returned by
`source_positions()`. The source degree is independent of particle truncation.

`FinitePlaneSource` prescribes tangential electric Fourier densities on a
plane through `reference_point`, oriented by `polar_angle` and
`azimuthal_angle`. Its own real transverse radial grid `transverse_wavenumbers`
and periodic `spectrum_azimuths` are independent of far-field output bins.
`coeff_te` and `coeff_tm` specify the tangential E_phi and E_rho densities,
with measure `q*dq*dalpha`; `amplitude` multiplies both. The longitudinal
wavenumber uses the passive root `sqrt(k**2 - q**2)`, including evanescent
waves. The exactly grazing `kz=0` mode is excluded because tangential data do
not determine it. Finite upstream evaluation is analytic continuation and
may grow; the plane does not model a material sheet or its reflection.

The boundary and its finite E/H fields and regular projections support
passive absorbing hosts. Its incident far-angle spectrum and power at infinity
are not inferred, so `farfield.initial`, `farfield.total`, and flux diagnostics
are unavailable. The scattered angular spectrum and finite total fields remain
available.

Dipole coefficients and homogeneous dipole E/H use native radial functions and
the analytic Green tensor on NumPy/CuPy. Dipole sources have no radial-LUT
resolution parameter; `SimulationConfig.radial_lut_dr` independently controls
particle coupling and scattered-field tables.

## Postprocessing

Optical force and torque:

- `pyceles.compute_force_torque`
- `pyceles.prepare_force_torque`
- `pyceles.PreparedForceTorque`
- `pyceles.OpticalForceTorque`

Calculate loads after a finite or periodic solve, with particle selection,
reusable preparation, torque origins and explicit SI conversion. The default
reports material-only loads; `load_scope="particle_and_emitters"` includes
enclosed sources. Absorbing-host targets require actual native spherical
boundaries. See [optical force and torque](optical-mechanics.md) for source
partitions, convergence controls and the fixed Minkowski stress definition.

Near-field helpers:

- `pyceles.compute_near_field`
- `pyceles.compute_near_field_slice`
- `pyceles.compute_periodic_near_field`
- `pyceles.compute_periodic_near_field_slice`
- `pyceles.mix_near_field_components`
- `pyceles.mix_near_field_slices`

Outgoing angular spectra use the coordinate origin as their reference. For a
unit observation direction `d`, their TE/TM coefficients define
`F = -2*pi*i*(coeff_te*e_phi + coeff_tm*e_theta)` and the asymptotic field
`E(origin + R*d) ~ exp(i*k*R)/(k*R) * F(d)`. Changing the reference origin
by `delta` multiplies `F` by `exp(i*k*d.delta)`. These amplitudes remain defined
in absorbing hosts. Automatic `power`, `cross_sections`, and hemispheric
decompositions are `None` there; direct requests for lossless flux/cross-section
normalizations raise. Finite-surface Poynting flux remains meaningful and
includes host absorption between surfaces. It is not power at infinity.

Dipole diagnostics:

- `pyceles.compute_dipole_source_work`
- `pyceles.compute_dipole_reaction_field`
- `pyceles.compute_dipole_ldos_enhancement`

Finite and periodic NumPy/CuPy simulations infer the local material for emitters
inside spheres and layered spheres. Source work requires lossless material at
each active emitter; other layers and the exterior host may absorb. The regular reaction
field remains defined in an absorbing local material. Coherent collections
include mutual work. LDOS enhancement is restricted to a single active finite
emitter; periodic diagnostics describe collective work at the prescribed
Bloch vector.
`reaction_lmax` refines the native source-interface response independently of
the global coupling order `config.lmax`, which must also be converged.

Power accounting is exposed uniformly through `ChannelResult.power`
(including the directly solved `SimulationResult` subtype), as an immutable
`pyceles.PowerBalance` for finite beams, periodic plane waves, and
local-source workflows where the corresponding quantities exist:

- `forward` (+z) and `backward` (-z) each hold a `PowerFluxDecomposition`
  when flux is available. Both are `None` for local-only balances.
- `incident_power` sums both initial powers. `outgoing_power` sums both
  coherent totals. The incident split determines `transmission_direction`
  (`"forward"`, `"backward"`, or `None`), `reflected_power`, and `transmitted_power`.
- local fields: `local_absorbed_power` and `local_absorbed_power_per_particle`,
- derived flux diagnostics: `flux_defect = incident_power - outgoing_power`
  and `closure_error = flux_defect - local_absorbed_power`,
- normalized fields: `reflectance`, `transmittance`, `local_absorptance`,
  `flux_defect_fraction`, `closure_error_fraction`, and
  `local_absorptance_per_particle`.

`flux_defect_fraction` is deliberately not named absorptance: it is only a
physical absorption estimate when the local coefficient identity and the
far-field flux evaluation close. For an inexact solve, the local estimate also
contains the equation residual; this makes inadequate solver accuracy visible.

For finite beams, the incident spectrum determines which laboratory hemisphere
is the transmission side. If the opposite hemisphere carries at most float64
machine epsilon squared times the dominant incident power, the beam is treated
as one-sided. Otherwise the two incident fields can interfere with scattering
on both sides. The reflected and transmitted powers and fractions are then
`None`. Use `outgoing_power` for the integrated coherent total and the two
laboratory outgoing powers regardless of illumination side.
`has_flux_balance` reports availability of the incident and outgoing powers
even when the split is undefined. Incoherent averaging combines each
laboratory contribution before classifying the averaged illumination.
Coherent Jones mixing combines amplitudes before computing power.

Construct a flux balance with `PowerBalance(forward=plus, backward=minus)`.
The directions of the two records must match their slots. For example,
`run.power.backward.total_power` measures outgoing power along -z for
either incidence direction. Saved diagnostics use the same structure
under `power/forward` and `power/backward`.

Periodic order-resolved results remain on `pyceles.PeriodicFarFieldPayload`:

- `reflected_amplitudes` and `transmitted_amplitudes`,
- `reflected_flux_per_order` and `transmitted_flux_per_order`,
- `incident_flux`, order indices/wavevectors, and propagation masks,
- `power`, which is the same common balance exposed as `ChannelResult.power`.

The independent order amplitudes are `scattered_up_amplitudes` (+z),
`scattered_down_amplitudes` (-z), and `incident_polarization` in the global-origin
TE/TM frame. HDF5 and benchmark NPZ files store these separately to preserve
weak specular scattering even when it rounds away in the transmitted field.
To recover `transmitted_amplitudes`, copy the upward branch if
`incidence_sign > 0` or the downward branch otherwise. Add
`incident_polarization` to the row selected by
`np.all(order_mn == 0, axis=1)`. The other branch gives `reflected_amplitudes`.

There are no `absorptance`, `A_raw`, or historical power-key aliases.
For finite beams and periodic plane waves, each immutable
`pyceles.PowerFluxDecomposition` contains `initial_power`, `scattered_power`,
`interference_power`, and `total_power`. Direct integration of the cross
term preserves weak interference. Integrating the summed field amplitudes
separately preserves deep destructive nulls. For periodic illumination
only the specular order contributes to interference. Normalized periodic
power requires every propagating order. The default `output_bmax=None`
selects exactly those orders. An explicit cutoff may add evanescent orders.
For a truncated table without power normalization, use `periodic_order_amplitudes`.

Plane-wave cross sections use the same typed-diagnostic policy through
`ChannelResult.cross_sections`, an immutable `pyceles.CrossSectionBalance`:

- `extinction`, `scattering`, and `local_absorption`,
- `absorption_by_difference = extinction - scattering`,
- `closure_error = absorption_by_difference - local_absorption`.

The low-level constructor is `plane_wave_cross_section_balance(...)`; it
requires the local absorption estimate explicitly and exposes no `C_*` aliases.
`PolarizationResult.te` and `.tm` expose one balance per solved basis channel,
while `.unpolarized` is a typed `pyceles.UnpolarizedDiagnostics`. The coherent
Jones channel is available as the lazily materialized `.mixed` channel.

## Periodic descriptors

Experimental periodic workflows use:

- `pyceles.RectangularLattice2D`
- `pyceles.PeriodicSpec`
  - optional real `k_parallel` fixes the Bloch boundary independently of the
    source; otherwise plane waves supply it and dipole arrays use zero,
- `pyceles.PeriodicOptions`
  - `method="ewald"`: exact pairwise Ewald operator (default),
  - `method="directsum"`: small-case NumPy oracle (NumPy backend only),
  - `method="rayleigh"`: exact self/vertical-near Ewald plus far Rayleigh scans,
  - `rayleigh_z_cut`: exact-near half-band in the simulation length unit;
    the default is at least one phase wavelength, `2*pi/Re(k)`, and twice
    the largest circumscribing radius,
  - `rayleigh_reciprocal_shells`: fixed reciprocal square half-width or `None`
    for automatic truncation,
  - `shell_tolerance` and `max_shells`: shared Ewald/Rayleigh automatic
    shell-truncation policy. Reciprocal work chunks are selected internally from
    a bounded temporary-memory budget.
- `pyceles.core.periodic.rayleigh_report`
- `pyceles.core.periodic.rayleigh_threshold_scales`
- `pyceles.core.periodic.suggest_safe_period_scales`
- `pyceles.compute_periodic_outgoing_amplitudes`
- `pyceles.PeriodicOutgoingAmplitudes`: one `DiffractionOrders` geometry,
  upward/downward TE/TM amplitudes, and finite reference planes
- `pyceles.periodic_outgoing_flux`: outward power per cell and order through
  finite planes, including passive absorbing hosts without R/T normalization

Periodic dipoles use the same sources on NumPy and CuPy. The lower-level
`pyceles.postprocessing.farfield.periodic_outgoing_amplitudes` transforms
arbitrary outgoing expansion arrays independently of an incident source.

## I/O

Workflow-level HDF5 helpers:

- `pyceles.save_simulation_h5`
- `pyceles.load_simulation_h5`

Saved near-field totals are retained when particle interiors are present or
the interior mask is unknown. For a known exterior-only slice, redundant totals
may be omitted if the saved initial and scattered fields suffice to reconstruct
them. Total Poynting vectors require E and H, including interference; separate
initial and scattered intensities do not suffice.

Finite-channel HDF5 output preserves the complex host index and wavenumber,
including complex wavevector metadata in saved angular spectra.
Periodic channels retain their lattice, numerical options, real transverse
wavevector, and full incident source state in `periodic_configuration`.
Order and power payloads are saved only when the channel provides them.

## Implementation modules

Modules under `pyceles.core`, `pyceles.linear`, `pyceles.simulation`, and
`pyceles.postprocessing` are importable because pyceles is a Python package, but
not every internal module is a stable user-facing contract. In particular,
operator implementations, CuPy RawKernel helpers, cache objects, and low-level
periodic kernels should be treated as implementation details unless they are
documented here or in the root README.
