# Capabilities

This page summarizes supported capabilities and practical boundaries in more
detail than the root README.

## Core conventions

- VSWF indexing with tau blocks contiguous and `m=-l..l`, following the
  convention used by CELES.
- Cached Wigner-3j implementation.
- SVWF translation coefficients (`a5`/`b5` tables) with normalized Legendre
  recurrences.
- Analytic plane-wave incident coefficients in the package's SVWF convention.
- O(N^2) reference matvec for `(I - T W) x = T b`.
- Separate compute and accumulation precision controls through `compute_dtype`
  and `accum_dtype`.

## Sources

Current source support includes:

- angle-defined plane waves and explicit real-q `BlochPlaneWave` periodic
  sources,
- Gaussian and Laguerre-Gaussian beams,
- focused Laguerre-Gaussian beams,
- Bessel beams,
- Cartesian-polarized Bessel and focused Laguerre-Gaussian beams,
- SLM-modulated angular-spectrum sources (`AngularSpectrumSLMSource` and
  `SLMSource`),
- electric dipoles and coherent collections in the host or inside native
  spheres and layered spheres, in finite and Bloch-periodic configurations,
- finite-plane tangential Fourier sources, including evanescent components.

Finite pairwise and MLFMM workflows support passive absorbing hosts on NumPy
and CuPy.
Plane waves use a finite reference amplitude, Bessel rings use finite-centre
spectral weights, and dipoles use finite moments. Finite-plane Fourier data
provide an explicit boundary for a beam. Gaussian and focused profile/pupil
models require a nonabsorbing host. Outgoing angular amplitudes and finite E/H
fields remain available in absorbing hosts; automatic lossless power and
cross-section diagnostics are absent. CPU periodic `directsum`, Ewald, and
Rayleigh coupling, plus CuPy Ewald and Rayleigh coupling, also accept passive
complex hosts when the source defines a real transverse Bloch vector. Use
`BlochPlaneWave` for nonzero transverse plane-wave wavevectors; dipole arrays
take their boundary from `PeriodicSpec.k_parallel`. Angle-defined `PlaneWave`
supports normal incidence in an absorbing host. Periodic CuPy `directsum` and
absorbing-host R/T normalization are unavailable. Finite-plane outgoing flux
remains defined; source work requires lossless material at the emitter.

Gaussian wavebundle support includes optimized normal-incidence kernels ported
from CELES, tilted-incidence source projection through angular spectra, and a
rotated-frame near-field initial-field fast path with a general alpha-beta
fallback through `force_general_initial_field=True`.

Physical source checks are capability based:

- finite-beam diagnostics call `has_finite_incident_power()`,
- built-in `PlaneWave` and plane-wave-limit beams are treated as infinite-power
  excitations and rejected for beam-power fractions,
- ideal infinite-power sources such as `BesselBeam` are excluded from
  beam-power fractions by the same policy,
- finite-beam power fractions are normalized by integrating the initial TE/TM
  plane-wave spectrum.

Finite-beam and periodic diagnostics share the immutable
`ChannelResult.power: PowerBalance` contract (including direct
`SimulationResult` runs):

- laboratory `forward` (+z) and `backward` (-z) contributions, with
  `incident_power` and `outgoing_power` summed across both hemispheres,
- `transmission_direction`, and derived `reflected_power` and
  `transmitted_power` when that direction is defined,
- `local_absorbed_power` from the generic local exciting-field route
  `e = b + W x`, plus its per-particle decomposition,
- `flux_defect = incident_power - outgoing_power`,
- `closure_error = flux_defect - local_absorbed_power`,
- normalized `reflectance`, `transmittance`, `local_absorptance`,
  `flux_defect_fraction`, and `closure_error_fraction`.

For finite beams with resolved incident power in both laboratory hemispheres,
reflection and transmission are undefined. The full outgoing flux and
closure diagnostics remain available.

The flux defect is not labeled absorption. For an inexact solve, the local
estimate includes the equation defect; a nonzero closure error then exposes
residual inconsistency between the local and far-field identities, including
operator approximation, quadrature, or
basis-truncation effects.

## Optical force and torque

Particle forces and torques are calculated after the solve, with NumPy/CuPy
finite pairwise/MLFMM and periodic Ewald/Rayleigh reception; finite periodic
image sums use NumPy. Lossless-host loads support all particle responses,
including arbitrary dense T matrices. Absorbing-host targets require native
sphere, layered-sphere or PEC boundaries. Enclosed emitters admit combined
body/source loads; material-only separation requires lossless immediate emitter
material. All loads use Minkowski stress. See [optical mechanics](optical-mechanics.md)
for selection, units and independent receiving/reaction orders.

## Particles and geometry

`Simulation(config, particles=[...])` accepts explicit particle descriptors and
mixed supported particle families:

- `Sphere`,
- `PECSphere`,
- `LayeredSphere`,
- `Spheroid`,
- `TMatrixParticle`, an explicit dense spherical-basis block imported from a
  published `.tmat.h5` file with `pyceles.load_tmatrix_h5`; both documented
  parity and helicity polarization labels are accepted (helicity is converted
  at import).

`Simulation` normalizes these inputs into an immutable `ParticleCollection`.
`Simulation.n_particles` and `ChannelResult.n_particles` provide canonical
particle counts across descriptor and array-generated inputs.

By default, `Simulation` enforces disjoint circumscribing spheres, which is
required by the current T-matrix superposition workflow. The check can be
disabled with `check_circumscribing_sphere_overlap=False` for exploratory cases.

Array-generated geometries should use the canonical helpers:

- `spheres_from_arrays`,
- `pec_spheres_from_arrays`,
- `layered_spheres_from_arrays`,
- `spheroids_from_arrays`.

The helpers return `ParticleCollection` objects and can be combined with
`ParticleCollection.concatenate(...)`. Every particle family uses the same
instance/archetype storage contract: one position and compact archetype tag per
instance, plus one immutable descriptor per distinct archetype. Single-body
preparation retains one diagonal or dense operator per unique archetype rather
than per particle. See [particle_storage.md](particle_storage.md).

`PECSphere` uses the analytic perfect-conductor Mie limit instead of an
artificial large complex refractive index. Near-field points inside PEC spheres
are treated as particle-internal points with zero physical field.

Published dense T-matrix files can be selected at one exact wavelength and
wrapped as reusable particle archetypes. The importer converts the file's
parity or helicity labels and normalization to CELES ordering; it does not
interpolate a spectral file or guess a nearest wavelength. See
[particle_storage.md](particle_storage.md) for the import contract.

An imported block is opaque only with respect to the particle's hidden shape,
material model, and interior field. It is still an explicit square operator, so
prepared dense particle groups provide its exact conjugate transpose. LSQR and
other adjoint-based operator workflows can therefore use imported particles
whenever the selected coupling backend also exposes an exact adjoint. This
does not provide shape/material derivatives or internal-field reconstruction;
those require information that is not present in an opaque standard-format
block.

## Spheroids

Axisymmetric spheroid support includes:

- homogeneous spheroid particle-local scattering blocks in the spherical SVWF
  basis, with Laurent-regularized F+ EBCM integrands,
- aligned and rotated spheroid T-matrix support in CELES ordering,
- internal-field evaluation inside spheroids,
- regression coverage against isolated-particle SMUTHI / NFMDS references.

For current spheroid near-field caveats, see [limitations.md](limitations.md).

## Coupling backends

The default many-body operator has the same top-level structure across backends:

```text
A = I - T W
```

where `T` is particle-local scattering and `W` is inter-particle coupling.

Supported coupling paths include:

- direct pairwise NumPy reference coupling,
- direct CuPy coupling with fused RawKernel `W @ x` for `complex64` and
  `complex128`,
- NumPy high-frequency MLFMM coupling for large sphere clusters,
- CuPy high-frequency MLFMM repeated apply for the same hierarchy plan,
- experimental periodic Ewald coupling for rectangular 2D lattices.

## Linear solvers and exact adjoints

The solver API includes restarted GMRES-family methods, BiCGSTAB, LGMRES,
GCRO-DR, and single-RHS LSQR. NumPy uses SciPy's reference LSQR, while CuPy
uses the native device recurrence. LSQR requires an exact Hermitian adjoint of
the prepared `A = I - T W` action; finite pairwise and periodic Rayleigh,
Ewald, and NumPy direct-sum coupling provide that action for diagonal and
explicit dense particle-T groups. Finite MLFMM coupling also provides the
adjoint on both NumPy and CuPy. CuPy streams source frontiers at every sampled
depth and reuses prepared device translation tables for exact-near work.

## MLFMM scope

The current MLFMM backend is a high-frequency, matrix-free coupling path for
finite particle clusters with canonical SVWF coefficients. It keeps direct
near interactions on the resolved leaf partition and accelerates well-separated
far interactions through sampled directional operators. Shallow plans use direct
pairwise coupling. Both backends share the geometry and direct particle
emission/reception formulation; CuPy streams bounded directional frontiers on
device. See [the configuration guide](api.md#finite-mlfmm-configuration).

See [performance.md](performance.md) for precision and runtime notes, and
[limitations.md](limitations.md) for current MLFMM boundaries.

## Near-field and far-field postprocessing

Near-field evaluation includes:

- scattered field,
- initial field,
- total field with internal-field replacement inside supported particles,
- a geometry-agnostic helper `compute_near_field`,
- a planar helper `compute_near_field_slice`,
- component maps for `initial`, `scattered`, `internal`, and `total`.

Far-field support includes:

- plane-wave pattern assembly,
- forward/backward power flux,
- canonical helpers returning `initial`, `scattered`, and `total` PWPs,
- differential scattering cross section `dC_sca/dOmega`,
- PWP-integrated cluster scattering cross section,
- extinction cross section,
- an immutable `CrossSectionBalance` on plane-wave simulation results with:
  - `extinction`,
  - `scattering`,
  - `local_absorption`,
  - `absorption_by_difference = extinction - scattering`,
  - `closure_error = absorption_by_difference - local_absorption`.

`plane_wave_cross_section_balance(...)` requires the independent local
absorption estimate explicitly. pyceles does not expose a coefficient-only
cluster scattering-cross-section helper.

## CuPy postprocessing coverage

When `postprocessing_backend="inherit"` and the solve backend is CuPy, pyceles
uses available CuPy postprocessing paths by default. Current CuPy slices include:

- scattered far-field SVWF-to-PWP assembly,
- scattered near-field,
- dominant Gaussian/general initial-field paths,
- homogeneous-sphere internal fields,
- layered-sphere internal fields with host-evaluated shell radial functions and
  device angular/mode contractions,
- embedded-dipole internal fields and regular reaction fields, sharing native
  interface responses and selected finite or periodic reception.

Spheroid internal-field cases still use the NumPy reference implementation.

## Periodic workflows

Homogeneous rectangular 2D periodic-cell workflows currently include:

- `RectangularLattice2D`, `PeriodicSpec`, and `PeriodicOptions`,
- plane-wave Bloch source validation through incident `k_parallel`,
- host and native sphere/layered-sphere dipole arrays, with a source-independent
  real `PeriodicSpec.k_parallel` boundary and coherent work per cell,
- periodic Ewald coupling with a direct-sum oracle for small checks,
- geometry-only Rayleigh/Wood anomaly diagnostics for artificial periodicity
  checks,
- lossless-host diffraction-order payloads and `R/T/A` totals on
  `SimulationResult.periodic`,
- finite-distance complex-host order amplitudes through
  `periodic_order_amplitudes` with an explicit reciprocal cutoff,
- source-independent outgoing amplitudes through
  `compute_periodic_outgoing_amplitudes`, with finite reference planes and
  `periodic_outgoing_flux` on either side of the source slab,
- periodic near-field slices:
  - exterior Rayleigh-order evaluation above/below the particle slab,
  - in-slab periodic local-SVWF evaluation outside/inside spheres and layered
    spheres,
    including exact-near/Rayleigh-far acceleration when the solved periodic
    method is `"rayleigh"`,
  - finite direct-image fields using the same image window as the CPU operator,
- CuPy periodic Ewald coupling with optional explicit W-block caching subject
  to the guarded device-memory budget, including passive complex hosts with
  real transverse Bloch vectors,
- an opt-in NumPy/CuPy hybrid repeated-apply method through
  `PeriodicOptions(method="rayleigh")`: one shared exact periodic self block, a
  configurable exact-Ewald vertical near band, and reciprocal Rayleigh
  upward/downward scans for vertically separated pairs, including passive
  complex hosts with real transverse Bloch vectors.

Periodic workflows remain experimental; current limits are documented in
[limitations.md](limitations.md), and performance/convergence knobs are discussed
in [performance.md](performance.md).
