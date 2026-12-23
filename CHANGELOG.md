# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Experimental low-level Ewald structural caching on NumPy and CuPy via
  `cache_structural_sums=True`. It is exclusive with dense block caching
  and is not yet a simulation configuration option.

### Changed
- Periodic HDF5 and NPZ diagnostics now store upward and downward scattered
  amplitudes, incident polarization and incidence sign. The reflected and
  transmitted amplitude arrays are derived at runtime and omitted from files.
- Full forward CuPy MLFMM actions can reuse one complete level of outgoing
  fields per application. When leaf fields do not fit, an intermediate
  level can use space reserved for later traversal. Adjoint actions and
  selected-target reception continue to stream fields.
- CuPy MLFMM budgets account for driver-reported free memory and reusable
  pool storage. Operator peak diagnostics include sampled traversal peaks
  when stream statistics are enabled. The new `frontier_budget_peak_bytes`
  statistic replaces `frontier_in_flight_peak_bytes` and includes intermediate
  outgoing fields while they share the frontier budget.
- CuPy MLFMM leaf emission and reception share the circular polarization
  basis across M and N modes. Both channels use complex128 arithmetic.
- CuPy dipole fields accumulate electric and magnetic components directly
  across sources, avoiding point-by-source field arrays. Sparse probes use
  bounded partial sums in the requested accumulation precision.
- CuPy MLFMM exact-near translations now share radial sums across both
  polarizations in forward and adjoint actions. Summation order changes
  can cause small floating-point differences.
- Layered sphere interiors share the fused CuPy angular contraction with
  homogeneous spheres. Material-weighted radial factors are combined in
  double precision before storage, and batching accounts for the fused layout.
- CuPy block GMRES projects narrow contiguous blocks with a fused reduction,
  retaining accumulation precision without packing the active basis.
- Finite and periodic near-field classification batch containment tests
  and share the sphere boundary check with internal-field evaluation.
- Homogeneous sphere interiors reuse adjacent SciPy radial samples and share
  the scattered-field signed-order CUDA contraction, including regular
  limits at sphere centers.
- General spectral and periodic exterior fields share batched Cartesian E/H
  synthesis. Periodic orders use the configured postprocessing backend.
- Rectangular CuPy MLFMM reception shares the pairwise azimuthal recurrence
  and rotates each translation element once after summing radial terms.
- Periodic outgoing diffraction amplitudes reuse phase-weighted mode sums
  across polarizations and angular tables across longitudinal branches.
- General plane-wave and finite-plane projections batch particle phases,
  mode contributions and finite-plane rotations to reduce peak memory.
- Normal-incidence Gaussian SVWF projection shares Bessel integrals across
  signed orders and polarizations and bounds particle workspace by batching.
- CuPy scattered near-field evaluation contracts signed SVWF orders before
  Cartesian projection. Native radial LUT packing avoids temporary complex
  tables, and spherical Hankel values and derivatives reuse adjacent samples.
- Gaussian incident fields share polarization-independent cylindrical moments
  and combine Jones weights directly. General spectral field batches now
  respect the requested point count and a soft workspace target.
- CuPy far-field evaluation factors source-phase accumulation from polarization
  projection and processes angular directions in bounded tiles. Angular
  conversion-table caching is limited to eight grids.
- CuPy pairwise translations reuse azimuthal-phase and Legendre-power
  recurrences. Selected mixed-precision reception retains wide geometric
  coordinates for displacement and radial lookup.
- Homogeneous spheroid EBCM uses Laurent-regularized radial factors and
  extended-precision seed preparation. Scattering-only preparation does not
  invert the scattered-to-internal response.
- Finite MLFMM uses one sampled hierarchy and streams bounded CuPy
  frontiers at every sampled depth. Reciprocal offsets share interaction
  indices and reuse translator evaluations during setup. CuPy also shares
  exactly antipodal translator storage, conjugates weights in the adjoint
  gather, reuses direct leaf-boundary phases, and contracts real interpolation
  factors with FP64 GEMMs. Opposite transfer octants share one phase table.
  Selected reception prepares its own exact-near queries, prunes unrequested
  incoming frontiers, and fuses rectangular near translations with contraction
  on CuPy. CuPy memory diagnostics report `sampled_streaming` and one far
  workspace.
- Finite translations and periodic receiving projections use the actual
  source and receiver orders. The low-level `RadialLUT` constructor and
  `with_storage` take `max_degree` explicitly. For equal source and receiver
  orders, use `max_degree=2 * lmax`.
- Periodic Ewald uses compact angular projections for structural actions
  and block assembly. Dense Ewald caches use one modal matrix and BLAS
  actions on both NumPy and CuPy. NumPy Rayleigh near coupling retains a
  sparse projection. NumPy Ewald and direct-sum actions accept RHS matrices,
  and prepared periodic operators snapshot their geometry. Rayleigh counts
  exact-near pairs before expanding device-bound pair metadata and skips the
  particle reciprocal scan when the entire height span is within the exact band.

- Automatic periodic Ewald preparation jointly resolves a conditioned split
  and fixed real/reciprocal shell windows at the actual scalar degree, including
  rectangular reception. Full-order physical probes, independent shell-tail
  checks and adjacent-split agreement replace low-order split screening and
  separate shell resolution, with completed tables reused across padding bands
  and duplicate self-only probes omitted.
  Unresolved automatic plans raise rather than accepting a cap; fully explicit
  discretizations remain expert overrides.
- CuPy Ewald structural sums retain pair-independent coplanar reciprocal
  coefficients across source batches.

### Fixed
- Periodic power normalization rejects cutoffs that omit any propagating
  order. Truncated amplitude-only tables remain supported.
- Finite beams incident from above now report reflection and transmission
  relative to the incident side. For two-sided illumination, `PowerBalance`
  reports the coherent `outgoing_power` and flux defect and leaves the
  ambiguous reflected and transmitted powers and fractions unset.
- Breaking change for finite and periodic flux results. Use
  `run.power.forward` and `run.power.backward` in place of
  `run.decomposition_forward` and `run.decomposition_backward`.
  `PowerBalance` takes these two records as keyword arguments and derives
  the incident side and reflected and transmitted powers. Saved diagnostics
  nest both records under `power`. Each record requires a coherent
  `total_power` computed directly from the summed field amplitudes.
- Tilted Bessel spectra retain narrow cone intersections even when the
  cone cosine rounds to one. Gaussian and Laguerre-Gaussian spectra also
  retain the transverse direction near their tilted axes.
- Hemispherical power decomposition integrates the TE/TM interference
  term directly to preserve weak contributions.
- Nonuniform azimuth grids now include the periodic closing interval in
  source projection, incident fields and far-field integration.
- SciPy iterative solver results flag tolerance misses when final residual
  verification is enabled. Multi-RHS terminal diagnostics use the same scaled
  residual norms as single-RHS verification.
- Hemispherical plane-wave power flux now partitions the angular trapezoid at
  the equator instead of dropping the interval that crosses it.
- Mixed-precision CuPy modified Gram-Schmidt preserves residual components
  when the real or imaginary part of a projection product cancels.
- Periodic exterior fields use the slab boundaries as reference planes to
  avoid overflow from evanescent waves when the slab is far from the origin.
- Native CuPy block GMRES retains accumulation precision through projection
  subtraction and solution updates without packing a second block basis.
- Gaussian SVWF projection now uses the full polar grid's trapezoidal weights
  on nonuniform grids and at the propagation hemisphere boundary.
- Native CuPy LGMRES initializes right-preconditioned Arnoldi from the
  physical residual. Native CuPy restarted Arnoldi and GCRO retain wide
  projection coefficients during orthogonalization and solution updates.
- Native finite translations share a normalized Legendre recurrence.
  Finite translations and real-space periodic sums preserve small transverse
  angles even when the polar cosine rounds to one in magnitude.
- Finite translations validate angular table shape and radial degree and
  wavenumber. Scattered-field lookups prepare and validate supplied radial
  grids in the requested compute precision.
- CuPy MLFMM selected exact-near reception accumulates each query independently
  across memory-bounded pair batches, without cross-query cancellation.
- Rayleigh exact-near boundaries use the same floating-point subtraction
  predicate as the reciprocal scan. Failed compact Ewald cache fills release
  their temporary preparation state on both backends.
- Periodic Ewald same-plane routing uses the two participating coordinates,
  consistently across CPU, GPU and point reception batches.
- Periodic Ewald reciprocal shell floors and coefficients preserve unit
  covariance at large and small length scales.

### Removed
- Removed `NearFieldRadialLUT.interp_cupy()`. Host interpolation remains
  available through `interp()`. CuPy near-field kernels interpolate directly.

## [0.7.0] - 2026-12-10

### Added
- Time-averaged optical force and torque on selected particles, with reusable
  preparation, torque origins and explicit SI conversion. Finite pairwise/MLFMM
  and periodic Ewald/Rayleigh support NumPy and CuPy; finite periodic image sums
  use NumPy. Loads use Minkowski stress, with actual native spherical boundaries
  in absorbing hosts and explicit material/combined scopes for enclosed emitters.
- MLFMM exposes angular grid refinement independently of the Hankel
  translation cutoff.

- NumPy/CuPy periodic Ewald and Rayleigh dipoles and coherent collections support
  host and native sphere/layered-sphere emitters, total E/H, regular reaction fields and work
  per cell. `PeriodicSpec.k_parallel` specifies their real Bloch boundary;
  fixed-Bloch arrays are not interpreted as isolated-emitter LDOS or plane-wave
  R/T. Periodic HDF5 configuration stores this boundary as `k_parallel`.
- Source-independent periodic outgoing orders use finite upper/lower reference
  planes. Finite-plane flux includes evanescent transport in absorbing hosts;
  outgoing amplitudes and their references can be saved to HDF5.
- Finite NumPy/CuPy pairwise and MLFMM simulations accept electric dipoles inside
  spheres and layered spheres, with inferred local material and total E/H
  reconstruction. Other particles retain their ordinary scattering response.
- Regular dipole reaction fields and coherent source work use the emitter's
  local material. Local reaction order can be refined independently of the
  coupling order; absolute point self-power requires a lossless local material.
- CuPy embedded-field reconstruction uses selected-particle reception and
  bounded SVWF workspaces, retaining double-precision native radial samples
  before the compute cast and the requested accumulation precision.
- HDF5 simulation output retains dataclass source constructor parameters,
  including dipole collections and nested SLM sources with sampled modulation.
  Custom sources and callable masks retain numerical artifacts with an explicit
  incomplete-source-state flag.

- CPU periodic direct-image sums and CPU/CuPy Ewald and Rayleigh simulations
  support passive absorbing hosts with real transverse Bloch vectors, finite
  E/H reconstruction, and source metadata in HDF5. R/T normalization remains
  unavailable in absorbing hosts.
- `BlochPlaneWave` prescribes a real transverse wavevector, a vertical
  propagation direction, and a finite-reference amplitude in passive hosts.
  Plane-wave SVWF projection and incident E/H share the same analytic geometry.
- Finite MLFMM supports passive absorbing hosts on NumPy and CuPy, including
  physical regular reception, exact adjoints of the sampled hierarchy,
  block GPU actions, and finite-field postprocessing.
- Ideal Bessel rings support passive complex hosts and complex spectral
  amplitudes referenced to a finite centre, including SLM modulation.
- Finite pairwise simulations support passive absorbing hosts on NumPy and
  CuPy, with single-source, source-block and coherent polarization workflows,
  finite E/H and native internal fields. Results and HDF5 metadata preserve
  complex wavenumbers. Automatic lossless power/cross-section diagnostics are
  absent; point-emitter self-power/LDOS normalization requires nonabsorbing
  local material.
- `FinitePlaneSource` prescribes tangential Fourier data on an oriented finite
  plane, including evanescent waves, passive complex hosts, CPU/GPU finite E/H,
  and regular SVWF projection. Its sampling is independent of output angles;
  incident far-angle spectra and power at infinity are not inferred.
- Outgoing angular amplitudes preserve passive complex wavenumbers on NumPy
  and CuPy, with an explicit asymptotic field and reference-origin convention.
- Electric dipole sources and collections support passive complex hosts and
  complex amplitudes for finite E/H fields and regular incident projections.
  Point-emitter self-power in absorbing local material requires a microscopic
  model and is explicitly rejected.
- Native sphere, layered-sphere, and spheroid interior E/H evaluation supports
  passive complex host wavenumbers, including CPU/GPU radial particle paths.
- Exterior scattered E/H evaluation retains passive complex wavenumbers on
  NumPy and CuPy, including the electric-only GPU evaluator.
- Plane-wave projection and incident E/H evaluation support passive complex
  hosts and complex amplitudes specified at a finite reference point. Shared
  homogeneous-spectrum validation preserves complex wavevectors and is
  independent of the choice of length units.
- Finite pairwise prepared operators retain passive complex host wavenumbers
  on NumPy and CuPy, including exact Hermitian-adjoint actions.
- Translation and near-field radial tables support passive complex wavenumbers,
  retain double-precision sample generation and expose physical outgoing intervals.

### Changed
- Outgoing translation tables generate regular Bessel samples only when a
  regular translation requests them. CuPy radial preparation shares one
  packing path without intermediate complex-table copies.
- Electric dipoles use native Green fields and coefficient projections without
  radial interpolation. Their redundant `radial_lut_dr` option is removed;
  general local expansions use the near-field evaluation's `lut_dr` setting.
- CPU and GPU rectangular translations share canonical angular coefficients
  and bounded receiving workspaces, including independently selected output
  orders for multilevel and exact-near reception.
- MLFMM small-box minimum orders use a linear heuristic in the positive
  accuracy setting. The additive order shift remains independent.
- MLFMM emits and receives particle coefficients directly on leaf angular
  grids on NumPy and CuPy, including depth two, adjoints and higher-degree
  regular reception. Shared radiation patterns use normalized angular
  recurrences; unused leaf modal translations and transforms are removed.
- CuPy MLFMM streamed traversal avoids excessive frontier fragmentation in
  deep hierarchies.
- MLFMM angular transfers use compact real Fourier/polar factors with shared
  transpose storage. Removed `MLFMMOptions.interpolation_half_width`; spectral
  resampling no longer uses a local stencil.
- All active MLFMM levels use the face diagonal in the translation-order
  estimate. Physical box geometry and exact-near ownership remain independent
  of this heuristic. Accuracy, additive padding and angular refinement remain
  available.
- Breaking: direct construction of low-level MLFMM plans/operators and the
  sampled payloads/helpers has changed. Use the preparation functions and
  operator `apply`/`apply_adjoint` methods. Sampled apply accepts only a
  linear-system vector or `(unknowns, nrhs)` matrix. Geometry, angular and
  runtime metadata derive from canonical prepared data. The host upload cache
  no longer carries output dtype, and sampled-far arithmetic remains
  complex128 rather than exposing a fixed `far_dtype` setting.
- MLFMM hierarchy diagnostics report the leaf endpoint and rolling
  directional-storage estimate instead of redundant endpoint and full-tree
  workspace fields.
- Periodic outgoing amplitudes, exterior E/H and finite-plane flux batch angular
  conversions in bounded workspaces while streaming particle and query-point
  contractions.
- Breaking: removed `threshold` from `RectangularLattice2D.diffraction_orders`;
  longitudinal roots and propagation classification follow physical dispersion.
- Periodic rectangular reception stores only nonzero angular couplings and
  forms higher-order source projections in bounded device batches.
- Breaking: `compute_dipole_source_work` and `DipoleSourceWork` replace
  `compute_dipole_power_ldos` and `DipolePowerLDOSResult`. Coherent collections
  include direct mutual work; `compute_dipole_ldos_enhancement` accepts one
  active emitter. The diagnostic interior-sampling bypass is removed.
- CPU direct-image field reconstruction uses the configured finite image
  window in both exterior and in-slab regions, including lossless hosts.
- Breaking: removed `MLFMMOptions.hf_start_level` and `hf_wavelength_divisor`,
  their builder arguments, and their scaling-script flags. All far-ownership
  levels participate; hierarchy depth and occupancy control coarsening.
- Breaking: local outgoing sources expose `outgoing_lmax` and return their own
  coefficient blocks through `outgoing_coeffs(*, dtype=...)`. Field evaluation
  uses the source degree independently of the particle truncation order.
- Breaking: removed `center_pixel_policy` from finite/periodic slice helpers
  and near-field showcase plotting. Particle-centre fields use analytic limits.
- CuPy pairwise radial queries now validate native representability at setup,
  radial packing requires guarded native-precision storage, and rectangular
  translation tables must be extended explicitly before repeated use.
- NumPy's direct MLFMM fallback accepts vector and multiple-RHS inputs using
  the same linear-system shape contract as sampled MLFMM.
- Breaking (low-level): `CuPyPairwiseCouplingOperator` no longer accepts an
  unused host `ab5` argument; its native angular tables are prepared internally.

### Fixed
- Reusable pairwise reception owns read-only snapshots of its source and target
  geometry, and empty-source reception returns zeros without preparing
  translation data.
- Prepared finite pairwise and sampled MLFMM coupling own fixed coordinate
  snapshots; malformed or non-finite Cartesian geometry is rejected at setup.
- MLFMM radial lookup storage is cast from double-precision samples with a
  precision-specific guard, and exact-near radii outside the native lookup
  range are rejected during preparation on both NumPy and CuPy.
- Rectangular radial-table extensions preserve the supplied interpolation
  policy. Finite CuPy preparation consistently rejects nearest-neighbour
  tables instead of evaluating them with linear lookup.
- Finite pairwise and sampled MLFMM coupling preserve vector and RHS-matrix
  shapes, including empty RHS matrices. CuPy MLFMM accepts noncontiguous input.
- GPU pairwise and MLFMM coupling pack radial LUT rows at the kernel order,
  including when a higher-order table is reused.
- Periodic Ewald preparation qualifies the requested order and regular self
  images, preserves coordinate-unit scaling in probes and coplanar routing,
  and balances reciprocal factorial coefficients and dimensional powers.
- Wigner coefficients balance factorial scales before exponentiation, and
  SVWF rotations use Jacobi polynomials to avoid alternating-sum cancellation
  and intermediate overflow at higher angular orders.
- Gaussian source constructors consistently validate wavelength, width, angles,
  and amplitude. `GaussianBeam` defaults to a finite width of 2000 and rejects
  infinite widths; plane-wave illumination uses `PlaneWave`.
- Gaussian and Laguerre-Gaussian TE/TM polarizations follow the incident-plane
  axes continuously as their direction changes. Gaussian projection, spectra
  and incident E/H agree in both propagation senses. Structured-beam mode phases
  use the explicit frame shared with finite-plane sources, including at either
  pole, eliminating phase jumps from Cartesian reference-axis selection.
- Axial Bessel cones follow the requested backward direction.
- The Rayleigh/Wood diagnostic now classifies exact grazing orders as `at`
  despite the square-root roundoff floor in their computed clearance.

- Preserve weakly evanescent diffraction orders near grazing and their outgoing
  attenuation across length units. Enumeration and warning tolerances no longer
  modify longitudinal wavevectors.
- Selected finite reception validates outgoing radial-table support; periodic
  reception consistently rejects active source origins without explicit self subtraction.
- Inactive outgoing sources do not set periodic reception bounds or overflow
  evanescent phases; exact fractional-cell images retain transparent-centre exemptions.
- Near-coplanar Ewald routing preserves the actual real-space displacement
  and exact self identity on NumPy and CuPy, retaining nearby-source Green fields.
- Core cache clearing releases shared periodic translation projections.
- Active outgoing sources at an exact grazing diffraction order require an
  explicit limiting prescription rather than silently losing that order.
- Finite periodic image windows preserve Bloch covariance when particle,
  source or query representatives change cells.
- Reusing a CuPy Ewald workspace after a higher-order request preserves the
  physical row pitch of cached incomplete-gamma tables in shifted kernels.
- Periodic transmitted zero-order amplitudes preserve the incident reference
  phase and rotate normal-incidence Jones weights into the order's Cartesian
  frame. Periodic HDF5 source metadata retains the reference, amplitude,
  polarization, and propagation state for both plane-wave source types.
- Dense CuPy MLFMM uploads accept the grouped NumPy leaf maps as well as
  per-leaf maps, reusing their existing storage during preparation.
- Reject nonfinite simulation wavelength, host index, radial-table spacing,
  and circumscribing-sphere overlap tolerance.
- Keep MLFMM partitions independent of length units and allow exact-direct
  stages without constraints on unused box expansions. Reject catastrophic
  sampled-translator dynamic range before preparing leaf maps, using native
  outgoing Hankel evaluation.
- Preserve saved physical interior E/H totals and totals that cannot be
  reconstructed from the supplied fields, including Poynting interference.
- Preserve small-amplitude solves across SciPy and native CuPy Krylov methods,
  including warm starts, absolute tolerances, block right-hand sides, and
  dimensional LSQR diagnostics. Residual directions no longer use an absolute
  amplitude cutoff; BiCGSTAB dot-product floors follow the source scale.
- Bessel cones exactly on a usable polar node no longer fail because an unused
  neighbouring pole has zero quadrature weight. Normal and tilted rings share
  the same moment-preserving deposition.
- Reject lossless hemispheric power normalization for absorbing spectra or
  complex host wavenumbers.
- Exclude zero local emitters before translation singularity checks and LUT
  sizing, and validate physical source-to-particle LUT queries.
- Planar slices preserve evaluated field values and accumulation dtype,
  including singular or unavailable samples represented by NaNs.
- Evaluate regular SVWF radial factors at their analytic origin limits,
  preserving particle-centre fields and nonzero-radius higher-order scaling.
- Use native outgoing Hankel functions in layered internal fields to avoid
  cancellation for strongly attenuated arguments.
- Validate scattered-field LUT coverage and exclude singular masked points
  before radial evaluation. Zero outgoing expansions no longer create
  singular fields or enlarge radial tables.
- Form mixed-polarization plane-wave coefficients before the output cast and
  apply the spectral magnetic material factor after angular accumulation.
- Validate physical pairwise LUT queries before iteration, excluding singular
  padding, and skip unused translation tables when no particle pair exists.
- Preserve the final stored sample at the upper translation-table endpoint.
- Avoid cancellation in outgoing spherical functions for absorbing arguments,
  including strongly absorbing layers in a nonabsorbing host.

## [0.6.0] - 2026-10-10

### Added
- Added provider-neutral import of published spectral `.tmat.h5` dense
  T-matrices through `load_tmatrix_h5` and the `TMatrixParticle` descriptor,
  including CELES ordering conversion and geometry persistence.
- Added a loader-only inspection example and stricter validation of imported
  spectral axes, mode arrays, metadata, and particle coordinates.
- Added an opt-in native CuPy harmonic GCRO-DR solver
  (`solver_method="gcro"`). Its bounded recycle rank is controlled by
  `solver_gcro_recycle_dim`.
- Added an opt-in single-RHS LSQR solver (`solver_method="lsqr"`): NumPy uses
  SciPy's reference implementation and CuPy uses the native recurrence.
- Added exact adjoint actions for finite pairwise and periodic Ewald coupling
  (NumPy/CuPy), and for NumPy periodic direct-sum coupling, extending the
  existing Rayleigh path to dense particle-T groups.
- Added exact Hermitian-adjoint actions for finite NumPy and CuPy MLFMM
  coupling, including single-level and multilevel sampled-far traversals.

### Changed
- Finite MLFMM sampled-far transport now uses a unitary two-channel
  polarization representation on both NumPy and CuPy without changing the
  particle-coefficient layout. CuPy additionally prepares grouped circular
  boundary factors once, reducing repeated factor gathering and temporary
  conjugation in large sampled hierarchies.
- Breaking: removed callback-backed `AxisymmetricTGroup` and its two factory
  helpers. Spheroids and imported matrices now share `DenseTGroup`; custom
  preparation uses `make_dense_group_factory` without per-action callbacks.
- Dense source-block assembly now writes into destination-matrix views instead
  of allocating full weighted and packed batches. The finite CuPy fallback
  keeps intermediate operator actions on device while retaining host matrix
  staging to limit device residency during assembly.
- CuPy GMRES, FGMRES, LGMRES, and GCRO now fuse each ordered Givens update
  in one device kernel, retaining the existing accumulation and stopping
  semantics while removing the scalar-array dispatch loop.
- Native CuPy GMRES, FGMRES, LGMRES, and GCRO now fuse scalar MGS basis
  updates while preserving the first-write ownership boundary for aliased
  operator results.
- CuPy scattered-field evaluation no longer allocates full host placeholders
  for unmasked or all-active grids; scatter destinations are allocated only
  when a partial mask requires them.
- Simulation cache replacement now releases obsolete operator and dense/LU
  assets before preparing the new system.
- Reduced overlapping Krylov allocations at restart and bounded the widened
  basis workspace in mixed-precision CuPy classical Gram-Schmidt reconstruction.
- CuPy pairwise and MLFMM translation kernels now omit exactly forbidden
  parity orders, reducing coefficient storage and contraction work without
  restricting particle T-matrices.
- Reduced temporary device memory in CuPy block-GMRES basis projections and
  residual norms. Fused mixed-precision dot products now multiply in the
  requested accumulation precision, avoiding premature rounding and overflow.
- Reorganized the public reproducibility surface: scaling, profiling, and
  independent MSTM validation drivers now live under `benchmarks/` rather
  than alongside the introductory files in `examples/`.
- CuPy simulations now establish one guarded device-memory ceiling before
  backend-specific preparation. Hybrid-Rayleigh exact-near caches must remain
  device-resident and fail fast when they do not fit instead of silently
  switching every Krylov matvec to host-staged cache traffic.
- Stabilized off-plane periodic Ewald reciprocal terms for tall cells by
  evaluating reflected Faddeeva products without lower-half-plane overflow.
- Fixed native restarted CuPy GMRES-family solvers so disabling the optional
  terminal residual diagnostic no longer skips the physical residual rebuild
  required at restart boundaries; the flag now also avoids the terminal
  operator application when no further restarted cycle can follow.
- Fixed periodic CuPy direct assembly to use dense-solve block bounds instead
  of the larger cache-off iterative batch policy, avoiding unnecessary
  out-of-memory failures during dense matrix construction.
- Dense T-matrix preparation now preserves supported input precision and shares
  immutable archetype blocks, reducing memory for repeated imports.
- Breaking: `TMatrixData.as_particle(...)` now requires the intended wavelength
  and host index before source metadata is discarded; unsupported displaced,
  multi-center, split-basis, or magnetic/chiral inputs are rejected explicitly.
  Standard-file unit labels remain informational: pyceles does not attach units
  to simulation geometry or silently rescale user inputs.
- Backend-native CuPy Krylov result classes and `*_native` entry points are
  internal implementation details; the stable package surface is the
  high-level solver functions and `LinearSolveResult`.
- Breaking: the GCRO recycle control is named `solver_gcro_recycle_dim` at
  `SimulationConfig` level and `gcro_recycle_dim` in the generic solver
  dispatcher; stale generic/public aliases were removed rather than retained.
- Solver/backend/preconditioner compatibility is validated at configuration or
  dispatcher entry instead of accepting combinations that fail later or are
  silently ignored.
- Breaking: native CuPy block GMRES now requires operators and preconditioners
  to accept `(n, nrhs)` blocks directly; the legacy column-wise adapter was
  removed. Native vector solver entry points likewise reject matrix inputs
  instead of silently flattening them.
- Explicit native solver warm starts are always evaluated as warm starts;
  `x0=None` is the only implicit zero-start form.
- Reduced precision-aware allocation and memory traffic in native CuPy Krylov
  and particle-local operator paths, including device-resident projected
  solves, bounded block-Arnoldi accumulation, and device-resident finite-MLFMM
  exact-near adjoint evaluation without a second dense reverse cache.
- CuPy on-the-fly multilevel MLFMM adjoints now stream the sampled-far
  reverse hierarchy through bounded source frontiers instead of retaining all
  hierarchy levels during LSQR; dense/debug leaf plans keep the resident
  reference traversal.
- Reworked finite CuPy pairwise coupling around a source-parallel fused kernel
  with exact forward/adjoint and block-RHS actions.
- Exact adjoint paths reuse forward dense T/coupling storage and bound
  Rayleigh reverse-scan metadata, reducing persistent memory for dense and
  periodic adjoint workloads.
- CuPy particle-local `T` dispatch now prepares immutable group and index
  metadata once, reusing the device layout across repeated forward and
  adjoint applications.
- CuPy BiCGSTAB reuses its owned residual workspace through each iteration,
  avoiding a full-vector copy on the ordinary recurrence path.
- Finite CuPy geometry retains float64 coordinates until fused displacement
  subtraction, while coordinate-coincidence checks use bounded absolute
  infinity-norm queries instead of relative all-pairs comparisons.
- Reference LSQR continuation now uses the same physical stopping semantics as
  native LSQR and reports forward/adjoint action counts consistently.
- Breaking: solver selection is now explicit. `auto` is no longer accepted,
  `SimulationConfig` defaults to GMRES, and the dense-direct size guard has
  been removed; explicit direct requests are allowed to reach the backend's
  normal allocation or factorization limits.

### Fixed
- SciPy iterative solver entry points now reject non-finite tolerances
  consistently with the dispatcher; LSQR validates iteration limits before
  warm-start exits.
- CuPy direct factorization retires the unfactorized-matrix cache before
  destructive LU, preventing a failed factorization from leaving corrupted
  matrix data available to a retry.
- SciPy LSQR no longer reports least-squares stationarity as a solved scattering
  system when terminal residual diagnostics are disabled. Native LSQR validates
  warm-start dimensions before supplied-residual early exits.
- Iterative solver dispatch and simulation configuration reject invalid solver
  tolerances. Native CuPy and reference LSQR setup reject non-finite RHS norms
  or overflowing stopping thresholds without changing the norm reductions.
- Pure Jones source channels now retain their supplied complex amplitude and
  phase, Cartesian polarization normalization is safe across finite input
  scales, and Bessel orders use the shared exact integer validator.
- CuPy MLFMM actions now return independently owned results, preserving live
  complex128 vectors across subsequent forward/adjoint actions and LSQR steps.
- Public immutable experiment descriptors, particle collections, and result
  arrays now own their backing storage so callers cannot reopen read-only views
  and invalidate prepared state. Process-global numerical tables are sealed by
  the same ownership rule, preventing accidental cache corruption.
- Integer-valued source orders now reject nonintegral inputs without
  tolerance-based rounding.

## [0.5.0] - 2026-09-05

### Added
- Added an opt-in hybrid periodic coupling method (`method="rayleigh"`) for
  NumPy and CuPy. It evaluates a particle-safe vertical near band with exact
  Ewald sums, reuses one exact periodic self block, and applies vertically far
  reciprocal Rayleigh coupling with z-sorted linear-time scans. The same
  exact-near/Rayleigh-far split now accelerates local-SVWF near-field points
  inside the particle slab without changing solved coefficients.
- Added an opt-in `ResultRetention` policy for omitting optional incident,
  right-hand-side, and residual-history arrays from completed large-run results.
  Every solved RHS remains essential state and is retained exactly once.
- Added a uniform immutable `ParticleCollection` instance/archetype model for
  every particle family. Geometry, HDF5 persistence, and NumPy/CuPy single-body
  preparation now retain one descriptor and one prepared operator per unique
  archetype, with compact instance-to-archetype/operator maps.
- Added `AngularSpectrumSLMSource` for applying one scalar SLM modulation to
  the TE and TM spectra of arbitrary angular-spectrum sources, while retaining
  `SLMSource` for Jones-polarized sources.
- Added `PECSphere` particle descriptors and PEC-sphere helpers based on the
  analytic perfect-conductor Mie limit.
- Added geometry-only Rayleigh/Wood anomaly diagnostics for rectangular
  periodic cells, including threshold enumeration and safe period-scale
  suggestions.
- Added separable MLFMM directional-transform helpers as the NumPy reference
  path for lower-memory sampled-basis evaluation.
- Added opt-in CuPy MLFMM stream diagnostics through `MLFMMOptions` and the
  pairwise-vs-MLFMM scaling benchmark.

### Changed
- NumPy particle-local T operators now preserve natural particle-shaped inputs
  and apply true multi-RHS blocks without column-by-column adapters, matching
  the existing CuPy block contract for diagonal and dense particle groups.
- Internal-field evaluation for homogeneous and layered spheres now uses
  pair-batched ownership on NumPy and CuPy, retains CuPy angular contractions
  on the device, and reuses shared archetype radial data. CuPy batches remain
  capped at 65,536 pairs but adapt to multipole order, dtype, and guarded
  allocator headroom without changing the process-wide pool limit. NumPy
  complex64 mode algebra stays in the requested compute precision rather than
  being promoted by float64 angular scalars; spheroid internal fields remain
  NumPy-only.
- Finite near-field progress now reports one backend-independent physical-stage
  bar (`initial`, `scattered`, and, when sampled points enter particles,
  `internal`). The fused CuPy scattered-field kernel no longer emits a
  one-step placeholder bar. Multi-source projection reports real channel
  progress for genuinely quadrature-based source batches, and far-field
  conversion bars now use a descriptive label.
- Breaking: finite-beam directional power decomposition now uses immutable
  `PowerFluxDecomposition` values with explicit field names instead of mutable
  `P_*` dictionaries. Completed channel payloads validate coefficient, RHS, and
  incident-coefficient shapes at construction, and warm-start mappings require
  the same explicit string labels as source mappings.
- Breaking: HDF5 geometry loading now accepts only the canonical
  `pyceles.particles.v2` shared-archetype schema; obsolete descriptor-per-instance
  files must be regenerated.
- Near-field interior classification now uses a spatial broad phase and compact
  sparse particle-to-point ownership. Finite and periodic field evaluation no
  longer retain one empty NumPy index array per particle, and mixed particle
  collections consume the canonical array-native particle representation.
- Breaking: finite far fields now use one typed `PlaneWaveSpectrum` containing
  both TE/TM coefficients and their shared wavevector grid. `FarFieldPatterns`
  retains only the independent incident and scattered spectra and derives the
  total field on demand. Far-field HDF5 output mirrors that ownership by
  storing one grid and omitting the derivable total spectrum.
- Multi-source labels now must be explicit non-empty strings; arbitrary mapping
  keys are no longer silently coerced. Simulation, block-source, polarization,
  and linear-solver result representations are compact structural summaries
  rather than recursive dumps of coefficient, field, and residual arrays.
- Breaking: source cardinality and solver ownership are now explicit.
  `SimulationConfig` is source-independent; execution uses `run(source)`,
  `run_sources({label: source, ...})`, or `run_polarizations(source)`. Ordinary
  `SimulationResult` objects represent one directly solved channel and own one
  matching single-RHS solver report. `MultiSourceResult` and
  `PolarizationResult` own their authoritative block solver report and expose
  solver-free `ChannelResult` payloads. Warm starts are now explicit execution
  inputs on those operations, including label-aligned mappings for block solves,
  rather than cardinality-dependent arrays embedded in `SimulationConfig`.
  Polarization uses the same two-RHS block path as arbitrary source batches,
  supports periodic plane waves, exposes TE/TM channels and typed unpolarized
  diagnostics, and derives the coherent Jones channel without permanently
  retaining a third coefficient vector. Periodic Jones mixing reuses the two
  basis order payloads instead of evaluating a redundant third order transform.
  The `solve_polarization_basis` flag, parallel `*_basis` result fields, and string
  channel selectors in near-field/plotting helpers were removed. Finite and
  periodic near-field entry points now reject channels from the wrong physical
  formulation instead of silently evaluating an accidental fallback. HDF5
  workflow serialization accepts one explicit channel at a time and never
  assigns a fabricated solver report to a derived or block-owned channel.
- Breaking: simulation-level plane-wave cross sections now use the immutable
  `CrossSectionBalance` contract (`extinction`, `scattering`,
  `local_absorption`, `absorption_by_difference`, and `closure_error`). The
  ambiguous result-level `C_*`/`Delta_closure` dictionary aliases and raw
  difference fallback were removed. Polarization-basis averages now use the
  typed `UnpolarizedDiagnostics` container. Conventional single-particle Mie
  helper mappings are unchanged.
- Breaking: finite-beam, periodic, and dipole power accounting now uses the
  common immutable `PowerBalance` exposed on `ChannelResult.power`. Periodic
  payloads retain only order-resolved amplitudes/fluxes plus the same `power`
  object. Ambiguous `absorptance`, `A_raw`, `P_abs_raw_diff`, and dictionary-key
  aliases were removed; raw missing flux is explicitly `flux_defect`, local
  coefficient loss is `local_absorbed_power`, and their difference is
  `closure_error`. HDF5, console summaries, and examples use the same names.
  The low-level `local_power_balance_from_exciting` helper now returns the same
  type; the dictionary-returning `local_absorbed_power_components_from_exciting`
  entry point was removed.
- Default solver selection now uses BiCGSTAB for finite clusters and restarted
  GMRES for periodic systems, reflecting their measured convergence behavior.

### Fixed
- Fixed representation-dependent periodic Ewald sums for pairs crossing a
  lateral cell seam. NumPy and CuPy Ewald evaluators now reduce every lateral
  displacement to its nearest image and restore the exact Bloch phase, keeping
  runtime evaluation consistent with the existing Ewald eta/shell preflight.
  This prevents a fixed real-space truncation from omitting the physically
  nearest image and leaving a large uncancelled Ewald contribution.
- Same-plane Ewald routing now scales its roundoff tolerance only from axial
  coordinates, so translating a configuration laterally cannot change whether
  a tiny nonzero height separation uses the shifted or same-plane formula.

- High-order periodic Ewald reciprocal structural sums now evaluate their
  factorial normalizations in log space, avoiding integer-to-float overflow
  in high-order structural evaluations.
- High-order periodic Ewald real-space structural sums now advance a scaled
  radial recurrence, avoiding overflow and underflow from powers that cancel
  in the final structural coefficient.
- CuPy MLFMM host staging now builds separable directional transforms from the
  outset instead of materializing dense sampled-direction matrices only to
  discard them during device upload. NumPy and CuPy MLFMM hierarchies now use
  the same structured representation, avoiding quartic transform-memory
  growth.
- Independent iterative multi-RHS solves now reuse the finalized per-RHS
  diagnostics and backend-native solution columns instead of applying the
  operator again solely to rebuild the combined result.
- Power-balance console summaries now use the exact normalized field names
  (`flux_defect_fraction` and `closure_error_fraction`), and serialized power
  mappings avoid duplicating the full per-particle vector in normalized form.
- Stabilized near-coplanar shifted reciprocal Ewald sums with an exact
  generalized-incomplete-gamma series. NumPy reuses cached upper-gamma shell
  coefficients, while the fused CuPy kernel evaluates the same short Horner
  expansion in-place without extra Ewald passes or host fallback.
- Fixed high-order periodic Ewald structural batches so large factorial values
  are converted with scalar square roots rather than NumPy object-ufunc
  dispatch.
- Replaced the quadratic Python periodic circumsphere-overlap validator with
  the shared cKDTree broad phase used by finite geometries. Rectangular cells
  now apply minimum-image distances only in x and y, retain finite z, and
  validate large periodic packings without enumerating every particle pair or
  neighboring image.
- CuPy hybrid-Rayleigh repeated applies now contract exact-near structural
  coefficients through the sparse SVWF translation pattern in one fused
  kernel. This avoids materializing a dense mode-by-mode block for every near
  pair and makes the saved structural cache, rather than transient contraction
  tensors, the dominant exact-near memory cost.
- Streamed periodic source-block batches directly into dense operators,
  removing private cache swapping and the full temporary W-block cache from
  direct solves.
- Prevented mutation or rebinding of `Simulation` geometry and configuration
  from silently invalidating prepared operator and dense-factorization caches.
- Fixed CuPy block-GMRES progress reporting so the existing final true
  residual check is shown in the progress bar without adding another operator
  evaluation.
- Fixed the CuPy block-GMRES final residual path so host-owned multi-RHS
  solutions are converted back to device arrays before applying a CuPy
  operator.
- Fixed native CuPy BiCGSTAB device-vector lifetime so stale per-iteration
  temporaries are released before the next matrix-free operator application,
  avoiding avoidable OOMs for memory-tight streamed MLFMM solves.
- Fixed native CuPy restarted Krylov solvers retaining completed cycle bases
  across restart boundaries, which could create avoidable transient out-of-
  memory failures for large periodic and matrix-free solves.
- Fixed native CuPy restarted Krylov update products promoting an entire
  operator-precision basis to complex128 when only the small projected
  coefficient vector required accumulation-precision arithmetic.
- Fixed CuPy MLFMM streamed outgoing construction so recursive child outgoing
  chunks share the same in-flight memory budget as their live ancestor outgoing
  arrays.
- Fixed the automatic multilevel MLFMM sampled-level policy so it no longer
  skips coarse same-level far interactions when the resolved hierarchy grows
  beyond depth 3.
- Fixed CuPy MLFMM streamed traversal so recursive child-frontier buffers share
  one in-flight memory budget instead of each level treating the frontier budget
  as fresh headroom.
- Fixed CuPy MLFMM streamed budget selection so reusable CuPy memory-pool
  blocks count as available memory, avoiding severe over-fragmentation of
  deep sampled-far traversals after large prepare/apply phases.
- Fixed CuPy MLFMM streamed planning so a large directional allocation is not
  assumed to fit merely because the memory pool has enough aggregate cached
  bytes. Under pressure, stale cached blocks are trimmed and source chunks are
  bounded by fresh allocation headroom, avoiding later-iteration Linux OOMs.

### Removed
- Removed the experimental periodized MLFMM path. Finite MLFMM remains
  available for nonperiodic clusters; periodic workloads use the pairwise
  Ewald or hybrid Rayleigh coupling paths.

### Changed
- Periodic NumPy structural contractions now honor `compute_dtype` while
  retaining complex128 scalar Ewald accumulation for cancellation safety. The
  mixed `complex64/complex128` policy therefore uses compact complex64
  translation data without weakening the cancellation-sensitive Ewald sum.
- Reduced CuPy MLFMM directional-transform upload and resident memory by using
  separable alpha/beta factors instead of dense sampled-direction matrices, so
  larger multilevel runs avoid avoidable out-of-memory failures.
- Reduced hybrid-Rayleigh exact-near cache memory by storing converged
  structural sums in the selected compute dtype. CuPy now estimates the full
  compact cache before allocation, applies the same guarded device-memory
  ceiling as MLFMM, keeps same-plane classification batch-local, uses compact
  particle indices, and streams oversized caches from host memory through one
  reusable bounded device buffer.
- Raised the supported NumPy, SciPy, Matplotlib, tqdm, CuPy, and contributor
  tool baselines, with exact development pins synchronized between
  `pyproject.toml` and the isolated pre-commit mypy environment.
- Parallelized CuPy MLFMM exact-near angular-table setup across each leaf-pair
  block, mirroring the direct pairwise CuPy kernel cleanup.
- Parallelized CuPy pairwise angular-table setup across each destination block,
  reducing serial phase and associated-Legendre work before mode contraction.
- Accelerated CuPy periodic Ewald evaluation by caching the invariant nodes and
  exponential weights of the Faddeeva quadrature on device.
- Reduced CuPy shifted-reciprocal Ewald contention by warp-reducing structural
  contributions before shared-memory atomic accumulation, accelerating
  cache-off matvecs, cache construction, and periodic interior near fields.
- Accelerated CuPy periodic Ewald evaluation by caching reciprocal-term
  azimuths, powers, square-root branches, and combinatorial factors on device,
  removing repeated pair-local setup from cache-off matvecs, cache population,
  and periodic interior near-field evaluation.
- Accelerated MLFMM directional-basis preparation by reusing Legendre tables
  across azimuthal samples on each polar ring.
- Fused CuPy MLFMM on-the-fly leaf aggregation so sampled-far applies avoid
  materializing aggregate-side dense leaf translation blocks.
- Reduced CUDA arithmetic overhead in CuPy pairwise, MLFMM leaf, and periodic
  Ewald kernels by replacing repeated powers and separate phase trigonometry
  with shared or recurrent factors.
- Fused CuPy MLFMM selected leaf receive contractions so streamed applies avoid
  receive-side dense leaf translation scratch.

## [0.4.0] - 2026-05-17

### Added
- Added a CuPy dense direct-solve path using cuSOLVER-backed LU factorization,
  with repeated-RHS reuse through cached GPU LU payloads on the `Simulation`
  instance, mirroring the existing NumPy direct-solve cache pattern.
- Added a native CuPy restarted GMRES implementation that keeps Arnoldi/Givens
  work on device and exposes inner-iteration progress callbacks, with optional
  final true-residual verification through the shared solver controls.
- Added native CuPy FGMRES, LGMRES, and BiCGSTAB iterative solver paths,
  including `solve_linear_system(..., backend="cupy",
  method="fgmres"|"lgmres"|"bicgstab")`, with monitor-channel reporting aligned
  to the native GMRES result contract.
- Added native CuPy block-GMRES support for iterative multi-RHS solves
  (`B.shape == (n, nrhs)`) with:
  - block-aware operator/preconditioner adapters,
  - optional RHS batching and Gram-matrix deflation controls,
  - explicit block/per-RHS residual diagnostics in `LinearSolveResult`.
- Added a native NumPy high-frequency MLFMM coupling backend for sphere-cluster
  workflows:
  - `SimulationConfig(coupling_backend="mlfmm")`
  - exact leaf-near interactions with direct pairwise fallback for shallow
    hierarchies
  - single-level and multilevel directional far coupling with relative-offset
    batching and shared interpolation/transform caches
  - structured resolved-plan metadata on the prepared coupling operator
- Added a CuPy MLFMM repeated-apply backend for the existing CPU-built
  high-frequency MLFMM plan (`operator_backend="cupy", coupling_backend="mlfmm"`):
  - CPU plan/build remains the source of truth
  - exact-near and sampled far repeated applies run on device
  - direct-stage fallback remains the CuPy pairwise coupling path
  - sampled-far MLFMM interactions stay on `complex128` for both NumPy and CuPy
- Added absolute local absorbed-power diagnostics for dipole-source runs:
  `run.power["P_abs_local"]` and `run.power["P_abs_local_particles"]`.
- Added homogeneous rectangular-lattice periodic workflows:
  - `RectangularLattice2D`, `PeriodicSpec`, and `PeriodicOptions`
  - plane-wave `k_parallel` validation and periodic overlap checks
  - NumPy/CuPy periodic Ewald coupling, plus a direct-sum oracle for small
    checks
  - diffraction-order payloads on `SimulationResult.periodic`, including
    reflected/transmitted order amplitudes and `R/T/A` totals
  - periodic near-field slices with exterior Rayleigh-order evaluation and
    in-slab local-SVWF evaluation for homogeneous spheres

### Removed
- The built-in regular-grid block preconditioner from the high-level
  simulation API. The generic low-level linear-solver `preconditioner=...`
  callable hook remains available for custom experiments.

### Changed
- Source extensibility now includes a `LocalExpansionSource` capability for
  local outgoing-SVWF emitters, and the far-field / initial-field local-emitter
  paths now use that protocol instead of hard-coded dipole-source class checks.
- Dense/direct NumPy solves now use fast pairwise dense assembly when available
  and otherwise fall back to generic dense assembly through repeated
  matrix-free applies.
- Periodic dense direct validation now assembles `A = I - T W` directly from
  cached periodic Ewald blocks for diagonal particle-local `T` operators,
  avoiding column-by-column matrix-free assembly on sphere-like systems.
- Periodic solve logging now reports analytic/local source projection when no
  angular source quadrature is used, and periodic postprocessing reports the
  resolved diffraction-order count and `R/T/A` totals.
- CuPy periodic cache-off matvecs now batch source particles by the temporary
  structural-table memory budget instead of a fixed source-count cap.
- `solve_linear_system(..., backend="cupy", method="gmres")` now routes through
  pyceles' native CuPy GMRES path (instead of delegating to CuPy built-in
  GMRES), improving convergence observability within restart cycles.
- CuPy GMRES now routes 2D RHS inputs to the native block-GMRES iterative path
  (single-RHS behavior remains on the existing native GMRES path).
- Prepared CuPy direct-operator/preconditioner paths now accept true 2D RHS
  inputs directly (`(n, nrhs)`) and expose adapter-use diagnostics in block
  solve metadata when legacy 1D callables are wrapped column-wise.
- Native CuPy block-GMRES now batches block-Arnoldi orthogonalization and
  correction assembly through packed GEMM-style updates, substantially reducing
  dense-kernel overhead on measured dense multi-RHS workloads.
- CuPy MLFMM exact-near coupling now uses a memory-aware device-evaluated path
  (directed near-pair indices + compact translation tables) instead of
  pre-uploaded dense near block tensors, substantially reducing large-case GPU
  prepared-data footprint.
- CuPy MLFMM exact-near apply now uses direct complex input/output in the
  device kernel, removing per-iteration real/imag marshaling and reassembly on
  the host-side orchestration path.
- CuPy direct pairwise coupling now uses direct complex input/output in its
  fused RawKernel apply path, removing per-call real/imag split-repack and
  RHS-major transpose marshaling in the Python launch path.
- CuPy MLFMM grouped far-offset accumulation now uses weighted device kernels
  in single-level and multilevel sampled far passes, reducing intermediate
  tensor traffic in repeated applies.
- CuPy MLFMM grouped far/transfer batches now enforce source/destination
  uniqueness at upload time and fail fast on violations, while keeping
  non-atomic accumulation in the repeated-apply path.
- CuPy MLFMM directional forward/inverse transforms now use packed batched-GEMM
  forms with reflection pre-folded into uploaded operators, replacing the
  previous multi-einsum runtime path.
- CuPy MLFMM multilevel transfer stages now use fused map+phase+accumulate
  kernels for packed-stencil and sparse transfer maps, avoiding intermediate
  shifted/mapped directional tensors in repeated applies.
- CuPy MLFMM sampled-far apply now reuses per-RHS workspaces (outgoing/incoming
  hierarchy buffers plus leaf/incoming-box intermediates) across iterations to
  reduce allocation churn in iterative solves.
- MLFMM precision policy now accepts `compute_dtype="complex64"` on both NumPy
  and CuPy backends; this request is applied to exact-near interactions while
  sampled-far interactions remain `complex128`.
- CuPy MLFMM prepared-cache serialization now stores compact host payloads and
  rebuilds device prepared data on load, reducing cache footprint and avoiding
  device-graph pickling.
- CuPy MLFMM exact-near cache/runtime payload now uses directed leaf-pair
  schedules plus leaf particle tables instead of expanded directed particle-pair
  lists, improving memory scalability on large clusters.
- Prepared NumPy MLFMM operators now expose canonical plan, hierarchy, and
  memory diagnostics for backend-comparable stage and storage reporting.
- NumPy MLFMM repeated apply now uses grouped dense leaf operators as the
  default CPU path, while keeping a low-persistent-memory on-the-fly leaf mode
  available for reference/debug runs.

### Fixed
- Native CuPy GMRES / FGMRES / LGMRES now honor the shared
  `compute_final_residual` policy consistently with robust defaults:
  `compute_final_residual=True` performs true-residual checks at restart
  boundaries, while `False` disables true-residual verification for
  profiling-focused runs.
- Native CuPy block-GMRES now enforces per-RHS true-residual tolerance checks
  with strict per-column acceptance and now performs an in-cycle true-residual
  gate when the block proxy first reaches target, avoiding restart-boundary
  overshoot on large restart values.
- CuPy MLFMM exact-near now honors `compute_dtype="complex64"` in the device
  kernel and lookup-table uploads (instead of only casting the final near
  output), restoring the intended mixed-precision speedup while keeping
  sampled-far interactions on `complex128`.
- CuPy on-the-fly MLFMM leaf receive now selects a whole-warp reduction width
  that fits the device shared-memory limit, allowing higher-order translations
  to run without a static shared-memory launch failure when a smaller block
  fits.
- Plane-wave cross sections now report physical local dissipation by default:
  `cross_sections["C_abs"]` is now `C_abs_local`, while
  `C_abs_raw_diff = C_ext_raw - C_sca_raw` and `Delta_closure` remain exposed
  as explicit numerical diagnostics.
- Low-level `plane_wave_cross_sections(...)` semantics are now strict:
  callers must provide `local_absorption` explicitly, while legacy
  raw-difference behavior requires explicit `allow_raw_diff_fallback=True`.
- Finite-power diagnostics now expose explicit local/closure terms alongside
  existing `T/R` outputs:
  `P_abs_raw_diff`, `A_raw_diff`, `P_abs_local`, `A_local`, and
  `Delta_power_closure`, plus per-particle local vectors
  (`P_abs_local_particles`, `A_local_particles`).
- Finite-power local absorbed-power normalization now uses the same
  medium-dependent incident-intensity convention as the cross-section path,
  restoring expected `P_abs_raw_diff -> P_abs_local` quadrature convergence
  (including `n_medium != 1` cases).
- CuPy MLFMM repeated apply now memoizes grouped leaf receive adjoints per
  runtime object, removing repeated grouped `swapaxes(...).conj()` work in the
  hot loop.
- Multilevel MLFMM directional interpolation now follows the validated angular
  ordering and transfer conventions, avoiding severe GMRES stagnation on
  benchmark-scale multilevel runs.
- Rectangular interior translation LUT reuse is now cached correctly, removing
  repeated rebuilds during MLFMM preparation.
- Host-side directional MLFMM transforms now use the canonical normalized
  Legendre recurrence, avoiding non-finite values in shallow/high-order plans.
- Periodic MLFMM now chooses its lattice-closure level from the near-image
  separation margins of the actual occupied box offsets, reducing exposure to
  unnecessarily high structural orders and ill-conditioned boundary-image
  removal. Shifted structural tables and sampled diagonals are prepared in
  batches, and non-finite closures fail before Krylov iteration.
- Hybrid Rayleigh coupling and periodic in-slab near fields now scope automatic
  Ewald preparation to the resolved exact-near vertical band, avoiding unstable
  tall-cell probes and non-finite exact-near caches.
- Simulation workflows now reject non-finite solver coefficients before
  postprocessing instead of surfacing a later NaN power-balance error.

## [0.3.0] - 2026-03-12

### Added
- Added a CuPy backend for diagonal sphere/layered-sphere clusters:
  - `SimulationConfig(operator_backend="cupy")`
  - CuPy GMRES solver wrapper
  - diagonal-only GPU single-body `T` path
  - fused direct pairwise `W·x` RawKernel backend for `complex64` and `complex128`
    with GPU-resident translation precompute tables.
- Added inherited postprocessing backend selection via
  `SimulationConfig(postprocessing_backend="inherit" | "numpy" | "cupy")`.
- Added a first CuPy postprocessing slice for scattered far-field SVWF-to-PWP
  assembly while keeping the public far-field payloads NumPy-shaped.
- Added CuPy near-field postprocessing for the scattered field, the dominant
  Gaussian/general initial-field paths, and homogeneous-sphere internal fields,
  while keeping mixed non-spherical internal-field cases on the reference
  implementation.
- Added a reusable source-compliance test helper and contract tests to ensure
  built-in/new source classes expose required `Source` protocol methods and
  capability metadata.
- Added `BesselBeam` as an exact non-paraxial cone-ring angular-spectrum source
  with OAM order (`order_m`), axis tilt control
  (`polar_angle`/`azimuthal_angle`), and TE/TM Jones compatibility.
- Added `SLMSource` (angular-spectrum wrapper source) for complex
  phase/amplitude modulation of propagating TE/TM beams on `(alpha, beta)`
  grids.
- Added Maxwellian Laguerre-Gaussian source families:
  - `LaguerreGaussianBeam` (collimated exact angular-spectrum LG),
  - `FocusedLaguerreGaussianBeam` (Debye/aplanatic finite-NA focused LG).
- Added canonical SVWF/PVWF conversion helpers:
  `pwp_to_svwf_regular`, `angular_spectrum_to_svwf_regular`,
  `svwf_regular_to_pwp`, and `svwf_outgoing_to_pwp`.
- Local electric-source models:
  - `DipoleSource` for one point electric dipole
  - `DipoleCollection` for multiple dipoles
- Dipole excitation now projects to particle RHS coefficients through outgoing
  `l=1` SVWF coefficients translated to each sphere center (SMUTHI-aligned
  normalization, reusing pyceles translation kernels).
- Near-field initial-field evaluation now supports dipole sources directly and
  masks exact dipole-center samples as `NaN` to avoid singular-point artifacts.
- Dipole source convenience helpers:
  - Cartesian orientation triplet generation via
    `DipoleSource.cartesian_basis_sources(...)`
  - homogeneous-background dissipated-power helpers for single dipoles and
    dipole collections.
- Added dipole power/LDOS helpers:
  - `compute_dipole_power_ldos(...)`
  - `compute_dipole_ldos_enhancement(...)`
  evaluating particle-scattered fields at dipole positions without direct
  self-field sampling at `r=0`.
- Added layered-sphere support in the spherical-particle backend:
  - multilayer Mie/T-entry helpers (`layered_mie_ab`,
    `layered_sphere_T_diagonal`, `layered_internal_ab_ratios`),
  - mixed particle descriptor geometry via `Simulation(config, particles=[...])`,
  - mixed `Sphere` + `LayeredSphere` operator preparation path.
- Added `n_particles` convenience properties on `Simulation` and
  `SimulationResult` for explicit particle counts independent of geometry input
  style.
- Added spherical-basis homogeneous spheroid support:
  - dense particle-local `Spheroid` `T` blocks in CELES ordering,
  - SVWF rotation of aligned spheroid `T` blocks into the lab frame,
  - spheroid internal-field evaluation in particle-dispatch near-field workflows.
- Added isolated-spheroid regression coverage against local SMUTHI-generated
  cross-section oracles.
- Added sphere regression coverage against `miepython` for differential
  scattering and selected exterior total-field samples.
- Added explicit cache-clearing helpers for interactive workflows:
  - `pyceles.core.clear_caches()`
  - `pyceles.postprocessing.nearfield.clear_caches()`
  so long-lived sessions can release process-global precompute tables on demand.

### Changed
- `solve_linear_system(..., backend="cupy")` uses GMRES for the GPU iterative
  solve path; direct solves remain NumPy-only.
- `operator_backend="cupy"` uses the fused direct raw-kernel coupling path for
  GPU pairwise matvecs.
- `examples/profile_pyceles_phases.py` now accepts
  `--operator-backend {numpy,cupy}` and
  `--postprocessing-backend {inherit,numpy,cupy}`, and synchronizes GPU work
  when timing the solver phase so CuPy wall times are meaningful.
- Source capability contract now includes
  `Source.has_finite_incident_power()`, used as the canonical policy gate for
  finite-beam-only diagnostics across simulation and far-field workflows.
- Infinite-power diagnostics restrictions are now centralized through
  shared source-policy helpers instead of duplicated per-module checks.
- `SimulationConfig.azimuthal_angles` default now uses periodic sampling on
  `[0, 2*pi)` (`endpoint=False`) to keep periodic azimuth fast paths active by
  default.
- `SimulationConfig` shared default angular grids now use
  `uniform_polar_grid(1801)` and `uniform_periodic_azimuth_grid(360)`, which
  are lighter than the previous defaults while still signaling the distinct
  polar/azimuth quadrature roles through their counts.
- Angular-grid setup now uses canonical helpers:
  `core.uniform_polar_grid(n)` and
  `core.uniform_periodic_azimuth_grid(n)`.
- Public naming now uses `k0` for vacuum wavenumber (`2*pi/lambda`) in
  simulation/far-field APIs (instead of `omega`) to reduce ambiguity with true
  angular frequency in future dipole/LDOS workflows.
- Dipole far-field outputs now include direct (`initial`) and coherent total
  (`initial + scattered`) PWPs in addition to particle-scattered PWPs.
- `SimulationResult.polarization_jones` is now reserved for propagating TE/TM
  sources and set to `None` for local dipole sources to avoid misleading
  placeholder metadata.
- Total scattering cross-section integration now enforces periodic azimuth
  closure on endpoint-excluded `alpha in [0, 2*pi)` grids, matching the
  physically correct composite trapezoid rule on the circle and sphere/Mie
  benchmarks.
- Near-field internal-field replacement now treats exactly index-matched
  particles as transparent so the total field remains equal to the incident
  field everywhere in that case.
- Breaking: introduced explicit phase split for multi-source workflows:
  - `Simulation.solve_sources(...)` is now the canonical solve-only API,
  - `Simulation.postprocess_sources(...)` performs optional channel postprocessing
    (far field, power, cross sections),
  - `Simulation.run_multi_sources(...)` was removed.
- Breaking: `Simulation.solve_sources(...)` now accepts only
  mapping-style channel input (`{label: source}`); sequence + `labels=...`
  call patterns were removed to keep one explicit multi-source API surface.
- `solve_polarization_basis=True` now acts as a convenience `run()` wrapper
  built on top of `solve_sources(...)` + `postprocess_sources(...)` (TE/TM channels + Jones mixed
  recombination + unpolarized diagnostics).
- Source handling across solve/far-field/plotting workflows now follows source
  capabilities (`Source`/`AngularSpectrumSource` + Jones metadata) instead of
  hard-coded concrete-class checks, so wrapper propagating sources (for example
  `SLMSource`) participate in the same TE/TM basis workflows.
- Near-field internal-field evaluation is now particle-dispatch aware through
  the canonical `compute_internal_field(...)` entry point, with explicit support
  for mixed `Sphere` and `LayeredSphere` lists while keeping the homogeneous
  sphere kernel as the canonical implementation path.
- Breaking: removed `Simulation.from_particles(...)`; particle-descriptor
  construction now goes through `Simulation(config, particles=[...])` only.
- Breaking: removed legacy `Simulation(...)` array-geometry kwargs
  (`positions`, `radii`, `n_particle`); use explicit particle descriptors
  (`particles=[...]`) in all workflows.
- Breaking: removed `SimulationResult.n_particle`; exact particle definitions
  are exposed via `SimulationResult.particles`.
- Breaking: `core.matvec.prepare_matvec(...)` and
  `core.matvec.precompute_T_diagonal(...)` now use particle descriptors as the
  canonical API (`particles=[...]`), and thin `*_from_particles` aliases were
  removed.
- Breaking: prepared-operator ownership now lives under
  `pyceles.core.operators`; the old monolithic `core/matvec.py` module was
  split into package modules (`base`, `groups`, `single_body`,
  `coupling_pairwise`, `coupling_dense`, `prepare`) with no compatibility
  facade kept.
- Added canonical particle-construction helpers
  (`spheres_from_arrays`, `layered_spheres_from_arrays`,
  `spheroids_from_arrays`).
- Breaking: renamed previous `Ellipsoid` placeholder references to
  `Spheroid` across code/docs/tests (no compatibility aliases kept).
- Breaking: HDF5 geometry snapshots no longer persist compatibility
  `geometry/n_particle`; geometry payloads are now strictly particle-native
  (`geometry/particles`) with no persisted generic `positions`/`radii` tables.
- Breaking: near-field internal-field APIs are now particle-native:
  `compute_internal_field(...)`, `compute_near_field_components(...)`, and
  `compute_total_field(...)` now take geometry from `particles=[...]` only.
  Legacy array-style geometry inputs are removed from these paths.
- Breaking: `compute_near_field_slice(...)` now uses only
  `axis_0_min/axis_0_max/axis_1_min/axis_1_max` bounds; legacy
  `x_min/x_max/z_min/z_max` aliases were removed.
- Breaking: the near-field public package surface is now
  `pyceles.postprocessing.nearfield`; the temporary
  `pyceles.postprocessing.workflows` import path was removed during the
  near-field package split.
- Breaking: the far-field public package surface is now
  `pyceles.postprocessing.farfield`; the old monolithic
  `postprocessing/farfield.py` implementation was split into package modules
  (`patterns`, `power`, `cross_sections`, `common`) with `__init__.py` as the
  public entry point.
- Breaking: near-field plotting overlays are now particle-native:
  `plot_spheres(...)`, `plot_nearfield_panels(...)`,
  `plot_nearfield_panels_channels(...)`, and
  `plot_nearfield_poynting_overlay(...)` consume `particles=[...]` geometry
  instead of parallel `positions`/`radii` inputs.
- Internal simulation workflow ownership now lives under the
  `pyceles.simulation` package (`config`, `results`, `solve`, `postprocess`,
  `workflow`) instead of one monolithic `simulation.py` owner, while keeping
  the public `from pyceles.simulation import ...` package surface stable.
- `SimulationResult` now stores only canonical `particles`; convenience
  `positions`/`circumscribing_radii` views are derived properties rather than
  duplicated stored payloads.
- Breaking: `io.load_geometry_h5(...)` now returns only canonical
  `particles` + metadata attrs; the derived `positions` convenience payload was
  removed to keep one geometry representation in loaded snapshots.
- Breaking: `Simulation` / `SimulationResult` now expose
  `circumscribing_radii` as the canonical per-particle radius view; ambiguous
  `radii` shorthand was removed.
- Breaking: `DipoleSource.cartesian_basis_sources(...)` now returns fixed
  labels (`px`, `py`, `pz`); custom label overrides were removed so basis
  naming is consistent with other fixed-channel interfaces.
- README/examples now present source-only runs as `particles=[]` and no longer
  document array-geometry constructor patterns.
- Direct-solver repeated solves on the same `Simulation` instance now reuse a
  cached LU factorization of the dense operator in addition to reusing the
  dense matrix assembly.
- Added `solver_compute_final_residual` control (config + per-call override in
  `solve_sources(...)`) so repeated direct multi-source workflows can skip
  final residual diagnostics when speed is preferred.
- Direct solver runs now print an explicit solve-phase status line (setup mode,
  RHS count, residual-check mode) so verbose output no longer jumps from dense
  assembly directly to postprocessing logs.
- `examples/minimal_pyceles_demo.py` now includes a dipole-collection run on
  the same 4-particle geometry and uses autoscaled near-field panel limits for
  that dipole case.
- `examples/minimal_pyceles_demo.py` now also computes a coarse dipole LDOS
  enhancement map (`px`, `py`, `pz`, averaged) on the same y-slice.

### Fixed
- Dtype parsing for `compute_dtype`/`accum_dtype` now accepts generic NumPy
  dtype-like inputs (for example `np.complex64`, `np.dtype("complex64")`) in
  simulation and near-field workflows.
- Simulation config validation now warns when azimuthal grids include both
  `0` and `2*pi`, since this duplicated periodic endpoint usually wastes work
  and may disable periodic fast-path detection.
- IO/postprocessing channel helper guidance now consistently covers both
  `solve_polarization_basis=True` runs and per-channel
  `postprocess_sources(solve_sources(...))` results (near-field channel selection and
  far-field intensity convenience helper).
- `solve_polarization_basis=True` remains undefined for local dipole sources,
  and is now validated by TE/TM-source capabilities instead of concrete type
  names.
- Conservative LUT-radius helper logic is now centralized in
  `core.geometry_bounds`, removing duplicate cross-set bound implementations.
- Dipole-source documentation/error messages now explicitly note that the
  current real-`n_medium` requirement is a legacy beam-era solver policy, not
  a fundamental local-source physics limitation.
- README and source docstrings now document practical dipole-moment magnitude
  scaling (`|p| ~ k0^-3`) for readable near-field amplitudes in example units.
- Dipole-source validation now warns when dipole centers are placed inside
  particle circumscribing spheres (currently untested in the homogeneous-host
  dipole formulation and potentially unreliable).

## [0.2.0] - 2026-02-28

### Changed
- Breaking: renamed finite-beam power diagnostics helpers in `postprocessing.farfield`:
  - `initial_power_wavebundle_normal_incidence` -> `incident_power_from_pwp`
  - `transmitted_reflected_power` -> `finite_beam_power_fractions`
- Breaking: plane-wave cross-section semantics now follow SMUTHI-style cluster
  scattering:
  - `C_sca` in `plane_wave_cross_sections` is now far-field integrated,
  - `scattered_pwp_te` and `scattered_pwp_tm` are now required inputs,
  - redundant `C_sca_farfield` output key was removed,
  - `total_scattering_cross_section_from_coefficients` was removed from the
    public far-field API.
- `absorption_cross_section` no longer has a coefficient-only fallback path and
  now requires scattered TE/TM PWPs for SMUTHI-style cluster absorption
  (`C_abs = C_ext - C_sca`).
- Finite-beam transmitted/reflected fractions are now normalized from the
  provided initial TE/TM PWP (solid-angle integration) instead of a
  normal-incidence Gaussian closed form, making tilted-beam diagnostics
  physically consistent with the computed source spectrum.
- Package import is now silent by default; the ASCII logo is shown once per process at the start of verbose simulation runs.
- HDF5 far-field payloads are now stored in compact form (`alpha`, `beta`, `coeff`) without persisting redundant `kx/ky/kz` arrays.
- Simulation workflow diagnostics now persist source-vs-farfield angular-grid metadata in a compact form (shared grid stored once when equal).
- `examples/minimal_pyceles_demo.py` now defaults to mixed precision (`compute_dtype=complex64`, `accum_dtype=complex128`) to better reflect recommended usage.
- Plotting labels/titles were improved with math-style formatting for near-field components and far-field hemisphere captions.
- `solve_polarization_basis=True` workflow is explicitly documented as TE/TM-only solve plus Jones-channel recombination (no redundant third mixed solve).
- Core/postprocessing architecture was reorganized into responsibility-based modules:
  - source models and source-side helpers in `core.sources`,
  - SVWF projection kernels in `core.projection`,
  - near-field implementation under the `postprocessing.nearfield` package
    (`classification`, `components`, `slice`, `workflows`, and kernel modules),
  while keeping `core.fields` as the remaining public compatibility facade.
- LUT max-radius inference is now conservative and cheap:
  - translation `RadialLUT` sizing switched from pairwise `O(N^2)` distance scan to `O(N)` geometry bound,
  - near-field radial LUT sizing switched from exact `O(N*M)` sphere-point scan to an `O(N+M)` conservative bound.

### Fixed
- Translation `RadialLUT` now guards against the spherical-Hankel singularity at `kr=0`, preventing NaN/inf contamination for small `r`.
- Near-field scattered-field evaluation now skips interior-particle points and sanitizes inside scattered components, avoiding divergence artifacts at sphere centers and preventing overflow-related warnings.
- Near-field general initial-field integration now uses periodic azimuth weights on
  `endpoint=False` angular grids, consistent with RHS source projection.

## [0.1.0] - 2026-02-25

### Added
- Initial public Python package scaffold (`src/` layout, packaging metadata, license, examples, notebook).
- CELES/SMUTHI-compatible core SVWF indexing and translation/T-matrix building blocks.
- Matrix-free many-sphere solve path for `(I - T W) x = T b` with SciPy iterative/direct solver support.
- Source models for `PlaneWave` and `GaussianBeam`, including Jones-style TE/TM polarization inputs.
- Near-field decomposition APIs returning `initial`, `scattered`, `internal`, and `total` components.
- Far-field APIs for scattered/initial/total plane-wave patterns, power diagnostics, and plane-wave cross sections.
- Built-in regular-grid block preconditioner option (`grid_block`) and warm-start/preconditioner solver hooks.
- Precision policy with explicit `compute_dtype` and `accum_dtype` plumbing.
- User-facing geometry validity check for circumscribing-sphere overlap.
- Source-only (no scatterers) simulation support via explicit empty geometry arrays.
- Benchmark/profiling workflows and CELES-main replication notebook.
- Development tooling baseline with `ruff`, `mypy`, `pre-commit`, and notebook output stripping (`nbstripout`).

### Changed
- Angular-grid API now preserves a conceptual split between source-projection quadrature and far-field output bins, while keeping one shared CELES-style default grid.
