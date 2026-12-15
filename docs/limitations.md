# Current limitations

This page records current limitations.

## Physical and geometrical scope

- Finite pairwise and MLFMM `Simulation` support passive complex `n_medium` with
  positive real part. CPU periodic `directsum`, Ewald, and Rayleigh, along with
  CuPy periodic Ewald and Rayleigh, also accept passive complex hosts for real
  transverse Bloch vectors. Periodic CuPy `directsum` is not implemented.
- Absorbing-host fields and outgoing angular amplitudes are available, while
  automatic lossless power/cross-section diagnostics are absent. Gaussian and
  focused profile/pupil sources require a nonabsorbing host; finite-plane
  Fourier data provide an explicit boundary for absorbing hosts.
- All particles in one simulation currently share the same `lmax`.
- T-matrix superposition assumes disjoint particle circumscribing spheres. This is enforced by default through `Simulation` geometry checks.
- At the moment, this restriction is especially limiting for close spheroids because their circumscribing spheres can in principle overlap even when physical spheroids do not.

## Particle archetypes and scaling

- Geometry and prepared single-body storage scale with the number of unique
  archetypes, not only with particle count. Repeated layered spheres,
  spheroids, and custom dense T matrices therefore share storage and prepared
  operators just as repeated homogeneous spheres do.
- An orientation is currently part of the solver-facing spheroid archetype
  because the fallback stores a lab-frame dense block. A geometry with
  effectively unique orientations can therefore have as many prepared blocks
  as particles. A body-frame/block-sparse rotation representation is the
  intended extension for that workload.
- Fully unique arbitrary dense T matrices are inherently `O(N * Nm^2)` unless a
  future backend provides additional block-sparse, low-rank, or on-the-fly
  structure.
- `TMatrixParticle` imports one square electric/magnetic parity block selected
  from a published `.tmat.h5` spectrum. Positive/negative helicity files are
  converted to pyceles' electric/magnetic parity basis; rectangular
  incident/scattered mode sets and spectral interpolation are not currently
  supported. The importer exposes the file's wavelength and embedding
  metadata, and `TMatrixData.as_particle` requires the intended wavelength and
  host index before discarding that context (the user remains responsible for
  selecting a physically consistent matrix). The stored square block still has
  an exact algebraic conjugate transpose, so opaque particles do not by
  themselves disable LSQR
  or other adjoint-based operator methods. They do disable reconstruction of
  hidden internal fields and shape/material derivatives; near-field samples
  inside the supplied circumscribing sphere are explicit `NaN` values.

## Spheroids

- Homogeneous axisymmetric spheroids are supported with aligned/rotated spherical-basis T-matrix blocks.
- F+ radial regularization eliminates the cancelling negative-power integrands
  for spheroids, but does not certify multipole truncation or quadrature
  convergence. Large size parameters, extreme contrasts, or strongly absorbing
  hosts may still require additional qualification of the radial functions and
  parity-sector solves. Scattering-only preparation does not require the
  scattered-to-internal map, which can be singular at zero scattering.
  At exact index matching the scattering response is zero; spheroid interior
  reconstruction from scattered coefficients alone is undefined.
- Internal-field evaluation inside spheroids is covered.
- Exterior near-field evaluation is still unreliable for points that lie inside a spheroid's circumscribing sphere but outside the physical spheroid, because the current default path uses the outgoing spherical SVWF expansion there.

## Dipoles

- Finite dipoles and coherent collections are supported in the host and inside
  spheres/layered spheres on NumPy and CuPy, with pairwise or MLFMM coupling.
  PEC, spheroid and opaque imported T-matrix particles cannot contain emitters.
  NumPy/CuPy periodic Ewald and Rayleigh, plus CPU directsum, accept the same
  placements, total E/H, regular reaction fields and source work per cell.
- Source work and single-emitter LDOS require nonabsorbing material at each
  active emitter. Other layers and the exterior host may absorb. Regular
  reaction fields and finite E/H away from an emitter remain available in
  absorbing local material; absolute point self-power needs a microscopic model.
  Periodic source work is collective work per cell, not isolated-emitter LDOS.
  Plane-wave R/T and automatic periodic order payloads are absent for dipoles.
  Use `compute_periodic_outgoing_amplitudes` for their outgoing orders and
  `periodic_outgoing_flux` for finite-plane power per cell.
- Passive T-only particle-absorption identities do not apply to an emitting
  particle. Automatic power diagnostics are omitted for embedded-source runs.
- Source positions on genuine material interfaces require a side prescription.
  Exact source-point total fields are masked as `NaN`. Local reaction order and
  global coupling order require independent convergence checks near interfaces.

## Optical mechanics

- Loads use Minkowski electromagnetic stress in a passive homogeneous,
  isotropic, nonmagnetic host. Pressure and hydrodynamic forces require a
  separate mechanical model.
- In absorbing hosts, selected targets must have actual native spherical outer
  boundaries. An imported T matrix or a spheroid's circumscribing sphere does
  not supply the required material trace.
- Separating material from an enclosed ideal emitter requires lossless immediate
  emitter material. Other layers and the exterior may absorb. Combined
  body/emitter loads remain available with absorbing local material.
- Outgoing, receiving and local reaction orders need independent convergence
  checks. See [optical force and torque](optical-mechanics.md).

## Periodic workflows

Periodic boundary conditions remain experimental.

Current tested scope:

- homogeneous rectangular 2D lattices,
- angle-defined `PlaneWave` incidence in real hosts; in passive complex hosts,
  `PlaneWave` supports normal incidence and `BlochPlaneWave` accepts an explicit
  real transverse wavevector,
- CPU passive complex-host `directsum`, Ewald, and Rayleigh coupling,
  including finite-field reconstruction,
- NumPy and CuPy `complex64`/`complex128` periodic Ewald and Rayleigh paths for
  real hosts, and passive complex-host Ewald/Rayleigh paths with finite-field
  reconstruction; R/T normalization requires a lossless host,
- opt-in NumPy/CuPy hybrid exact-near/Rayleigh-far repeated applies for
  vertically extended cells,
- local-SVWF near-field workflows for spheres and layered spheres,
- direct dense validation paths for controlled cases.

LSQR is limited to single-RHS prepared operators with exact Hermitian adjoints.
Finite pairwise and periodic Rayleigh, Ewald, and direct-sum coupling expose
those adjoints for diagonal and explicit dense particle-T groups. The NumPy
backend uses SciPy's reference LSQR and CuPy uses the native implementation.
Finite MLFMM coupling now exposes the same exact adjoint on NumPy and CuPy.
Periodic direct-sum remains NumPy/reference-only. Native CuPy MLFMM streams
the sampled-far adjoint through bounded reverse frontiers at every sampled
depth. The exact-near adjoint reuses the prepared device translation tables.

Other periodic limitations include:

- periodized MLFMM coupling is not implemented (finite MLFMM remains available
  for nonperiodic clusters),
- non-rectangular lattices,
- isolated, non-Bloch-periodic local excitation of an infinite array. A single
  localized emitter requires an inverse Bloch transform over multiple transverse
  wavevectors; prescribed Bloch-periodic dipole arrays are supported.

Automatic Ewald discretization uses full-degree representative-pair screening,
independent observed shell tails and adjacent-split agreement. It is not a
proof of accuracy for every pair or azimuthal channel: cancellation within
shells, special-function errors and near-grazing reciprocal sensitivity may
remain. Automatic screening rejects exact reciprocal zeros it encounters;
changing eta cannot remove a physical Wood anomaly. Fully explicit eta and
shell windows bypass screening and remain the caller's responsibility. Check
representative independent references for sensitive scientific workflows.

The hybrid Rayleigh method is not a general cure for dense planar cells. Its
exact-near cache scales with the number of directed non-self pairs inside the
vertical band, which remains quadratic when most particles share nearly the
same height. The cache must fit the guarded device-memory budget; preparation
fails rather than silently streaming it through host memory on every Krylov
action. Its automatic reciprocal truncation is conservative but heuristic;
scientific runs should sweep `rayleigh_z_cut` or `rayleigh_reciprocal_shells`
and compare representative cases with exact Ewald.

Periodic in-slab near-field evaluation supports `method="ewald"`,
`method="rayleigh"`, and CPU `method="directsum"`. Direct-image fields use the
configured finite image window, whose convergence is the caller's responsibility.
The hybrid path retains exact Ewald local-SVWF evaluation
for source-point pairs inside the vertical band and uses reciprocal Rayleigh
scans only for vertically distant sources. It therefore inherits the same
limitation as the hybrid solve: a dense same-height point/source population can
leave the exact-near work effectively quadratic.

Dense/direct periodic validation can remain memory-sensitive on small GPUs. Even when matrices are prepared in Fortran order for CuPy LU factorization, dense matrices, LU workspace, pivots, and cached W blocks can all be live at the same time.

## MLFMM backend

- The current MLFMM backend is high-frequency oriented; see
  [performance.md](performance.md) for the numerical rationale and benchmarks.
- The hierarchy is uniform-depth rather than adaptive.
- Low-frequency/static stabilization and switching are out of scope for the current implementation.
- CuPy MLFMM uploads the CPU-prepared hierarchy and executes repeated actions
  on device. Retaining the full compact host cache is optional; the default
  retains only its summary. The full cache is not streamed during Krylov actions.
- `compute_dtype="complex64"` affects exact-near work and the coupling result,
  while sampled-far MLFMM interactions remain `complex128` on both NumPy and CuPy.
- MLFMM's direct near translations still use radial interpolation. Setup checks
  the physical and native-precision query domain. Extreme inputs may still
  produce poorly scaled translation products or solver iterates, so choose the
  radial spacing and compute precision for the intended configuration.

## GPU backend

- Finite CuPy coupling uses linear radial lookup. Explicit low-level
  nearest-neighbour `RadialLUT` objects are rejected during preparation;
  ordinary simulations already select linear lookup on both backends.
- CuPy is a separately installed dependency and requires a working
  CuPy/CUDA environment. The NumPy/SciPy reference path remains available
  without it, but the main large finite and periodic workflows target CuPy.
- Not every postprocessing stage has a CuPy implementation; unsupported stages may fall back to NumPy reference paths.
- The direct CuPy backend is fast for moderate direct pairwise problems, but direct O(N^2) coupling is not the long-term large-N scaling path.
- CuPy simulations enforce a guarded device-memory ceiling below physical VRAM;
  hot repeated-apply state is not allowed to rely on Windows/WDDM shared-memory
  spill. Rayleigh exact-near caches that do not fit this budget fail during
  preparation rather than being staged from host memory on every Krylov action.
- CuPy/driver/library combinations can affect runtime behavior, memory use, and diagnostic-tool noise.

## Public API stability

pyceles is pre-1.0. The intended public surface is:

- `Simulation`, `SimulationConfig`, and result objects,
- particle descriptors such as `Sphere`, `PECSphere`, `LayeredSphere`,
  `Spheroid`, and `TMatrixParticle`,
- source descriptors such as `PlaneWave`, Gaussian/Laguerre-Gaussian/Bessel sources, SLM wrappers, and dipole sources,
- HDF5 save/load helpers,
- near-field and far-field user-facing helpers.

Lower-level modules under `pyceles.core`, `pyceles.linear`, and implementation-specific operator modules may change without a long deprecation period until the API is declared stable.
