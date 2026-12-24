# Performance and scaling

pyceles keeps a NumPy/SciPy path as a reference implementation and adds
accelerated backends where they preserve the same prepared operator

```text
A = I - T W.
```

Performance depends on particle count, `lmax`, geometry, solver, precision,
and requested postprocessing. The phase profilers described below are the
public way to measure and compare those costs across different systems.
Their output is deliberately phase-resolved so that a regression in preparation,
solve, or field evaluation is visible instead of being hidden in one wall-time
number.

## Choosing a backend and solver

- **NumPy/SciPy** is the portable reference path and is convenient only for
  small systems, debugging, and independent checks.
- **CuPy** keeps the hot operator and Krylov state on the GPU. It is the normal
  choice for large direct, MLFMM, and periodic runs when a compatible CUDA
  device is available.
- **Pairwise coupling** is the direct `O(N^2)` finite-cluster reference and is
  useful while the system is moderate enough to fit in memory.
- **MLFMM** is the matrix-free high-frequency path for larger finite sphere
  clusters. It keeps close interactions exact and accelerates well-separated
  interactions through directional translations.
- **Ewald** is the general periodic coupling method. The hybrid
  `method="rayleigh"` path keeps exact self and near-vertical interactions and
  uses reciprocal Rayleigh scans for vertically separated particles; it is
  most useful for sufficiently extended cells.

The high-level default solver is restarted GMRES. BiCGSTAB can be a good
memory-light choice for finite systems, while periodic systems are generally
best solved with GMRES. CuPy also provides FGMRES, LGMRES, GCRO-DR, and LSQR;
NumPy uses the corresponding SciPy/reference implementations where available.
Solver selection is explicit: pyceles does not automatically infer a method
from system size. LSQR is single-RHS and requires an exact Hermitian adjoint
of the prepared operator; imported dense T matrices are compatible with this
algebraic path, but that does not create shape or material derivatives.

## Precision and memory

`compute_dtype` controls compact operator and contraction arithmetic, while
`accum_dtype` controls wider reductions on paths that support it. A common GPU
policy is `complex64` computation with `complex128` accumulation. Higher
precision can be important for demanding residual tolerances, cancellation-
sensitive lattice sums, and final validation.

CuPy establishes a guarded device-memory ceiling below physical VRAM. Persistent
data used by every matvec remain device-resident; pyceles does not silently
stage a hot cache through host or shared memory. If an exact-near cache or
other persistent repeated-apply state cannot fit, preparation fails explicitly
instead of changing the runtime regime. Bounded chunking and recomputation of
cheap intermediates remain available within an explicitly selected algorithm.
The device guard reserves 1/16 of physical VRAM, with a minimum reserve of
256 MiB and a maximum of 1 GiB. Within the guarded headroom available at
preparation, MLFMM targets 86% for modeled streamed-far buffers and holds the
remaining 14% for other temporaries and allocator fragmentation.

Direct dense solves assemble and factorize the full operator. They are useful
for small reference cases and repeated right-hand sides, but the caller owns
the memory budget; there is no hidden size-based fallback.

CuPy GMRES supports native block solves for compatible multi-RHS operators.
Block convergence requires every right-hand-side column to satisfy the target;
the inexpensive aggregate residual is only a monitor, followed by true
per-column residual checks. Restarted Krylov methods perform true residual
checks at restart boundaries by default. Disabling final checks is suitable
only for low-level profiling and must not be interpreted as a converged solve.

## Finite-cluster MLFMM

MLFMM is intended for high-frequency finite particle clusters. Its exact-near
partition handles close pairs, while the sampled far field uses directional
translation operators. The current hierarchy is uniform-depth rather than
adaptive. NumPy and CuPy share the validated hierarchy construction; repeated
CuPy applies run on device.

Passive complex hosts use physical regular reception at the leaves. If `G(k)`
maps particle coefficients to leaf angular samples, physical reception is
`R(k) = G(conj(k)).H`. Only for real `k` does reception equal `G(k).H`.
The algebraic adjoint of the prepared far action `R L G` is `G.H L.H R.H`;
it uses the conjugates of the actual transfer phases, rather than substituting
physical reverse propagation. Both actions use the same direct particle
patterns. Radial lookup tables belong to exact-near translations, not the
sampled-far boundary. Exact-near and sampled-far precision policies are unchanged
in absorbing hosts.

Occupancy, maximum depth, and the particle-radius leaf-size factor determine
the partition. All levels that own far interactions participate in sampled
transport; shallower hierarchies must be selected through the depth or
occupancy settings. Exact-direct stages do not require box expansions.

Preparation rejects sampled translators whose dynamic range buries the lowest
outgoing harmonic below floating-point resolution. This check runs before leaf
maps are built. It is a representability limit, not an accuracy estimate tied
to the requested solver tolerance. For difficult subwavelength clusters, try
larger leaves, a shallower depth, or pairwise coupling. Depth changes and retries
remain explicit choices; low-frequency stabilization is not implemented.

The sampled-far boundary uses a unitary two-channel polarization basis on both
backends. This is internal: particle coefficients retain their canonical SVWF
layout. Each leaf grid has a shared particle radiation-pattern basis; occupied
leaves are grouped by particle count. NumPy tiles phase evaluation and CuPy
uses direct emission and reception kernels, without storing a particle-by-angle
phase table or intermediate box-centred modal coefficients. CuPy emission
shares phase work across polarization channels, and reception shares phases
across mode tiles. The exact-near CuPy kernel evaluates translations on the fly
without forming dense pair blocks. Selected CuPy reception keeps the complete
outgoing source hierarchy but restricts incoming states to requested leaves and
their ancestors. Its rectangular exact-near action contracts translations
without materializing pair blocks and accumulates each query independently,
including when its pairs span multiple batches.
Sampled-far transport and its adjoint use complex128 on both backends, regardless
of the exact-near compute precision. The adjoint is the Hermitian adjoint of the
prepared sampled operator, not of an independently evaluated pairwise operator.

## Public phase profilers

`benchmarks/profiling/finite_phases.py` profiles one finite-cluster run and writes
a `profile_summary.json` containing preparation, solver, far-field, and
near-field phases. Its default reference case is the 500-sphere
`examples/sphere_parameters.txt` geometry with `lmax=3`, wavelength 550, a
Gaussian beam of width 2000, TE polarization, and `rtol=1e-4`.

The most relevant finite options are:

- `--operator-backend {numpy,cupy}` and `--postprocessing-backend {inherit,numpy,cupy}`;
- `--compute-dtype` and `--accum-dtype`;
- `--solver`, `--solver-rtol`, `--solver-restart`, and `--solver-maxiter`;
- `--cache-mode {off,on,both}`;
- `--skip-farfield`, `--skip-nearfield`, and `--cuda-profiler-api`.

For the complete finite, MLFMM, and periodic suite, use the public orchestrator:

```powershell
python benchmarks/profiling/benchmark_suite.py --suite all
```

Use `--suite finite`, `--suite mlfmm`, or `--suite periodic` to select one
family. `--backends cupy` omits the NumPy cases, while `--skip-mlfmm-probes`
omits the large one-iteration MLFMM cases. Use `--skip-postprocessing` for
solve-only profiles and `--reuse-existing` to resume completed cases. The suite
creates one output directory per case and a manifest containing each exact
command line.

### Finite reference phases

The following reference measurements use the default 500-sphere geometry and
the standard finite profiler settings. They are a baseline for regression
checks, not a promise of machine-independent runtime. The phase split is:

- **solver**: preparation plus the iterative/direct solve as reported by the
  profile;
- **far field**: conversion to scattered/initial/total plane-wave patterns;
- **near field**: evaluation of the configured Cartesian slice and components.

The reference environment was a 13th-generation Intel Core i7-13850HX with an
NVIDIA RTX 2000 Ada Laptop GPU, Python 3.12, NumPy/SciPy 2.5/1.18, and CuPy
14.0.1.

| backend and dtype | solver | far field | near field |
| --- | ---: | ---: | ---: |
| NumPy, `complex128/complex128` | 383.3 s | 20.57 s | 154.62 s |
| NumPy, `complex64/complex128` | 321.3 s | 19.35 s | 132.67 s |
| CuPy, `complex128/complex128` | 0.88 s | 0.64 s | 0.37 s |
| CuPy, `complex64/complex128` | 0.22 s | 0.21 s | 0.23 s |

The reference field slice uses `y=0`, `x=[-4000,4000]`, `z=[-3000,5000]`,
and `dx=40`. The benchmark is most useful when refreshed with the same
geometry, angular grids, precision, and solver; otherwise compare phase trends
rather than absolute seconds.

The finite scaling harness measures the separate pairwise and MLFMM solve
path:

```bash
python benchmarks/scaling/finite_pairwise_mlfmm.py \
  --couplings pairwise,mlfmm \
  --powers-of-two-range 10,20
```

Use a shorter range or `--n-values` for a smoke test. Its default MLFMM leaf
occupancy target is 32 particles; hierarchy and accuracy controls remain
available when the default is not appropriate. Direct pairwise evaluation has
quadratic work even without a dense pair-block cache.

The scaling harness verifies a true terminal residual by default. For a
fixed-iteration timing probe, `--solver-maxiter` can cap the run and
`--skip-final-residual-check` omits the additional terminal operator evaluation.
The residual fields are then written as `null`, and the result is not a
convergence measurement.

`MLFMMOptions.accuracy_level` sets a small-box minimum translation order using
the linear heuristic `max(3, ceil(5.5 * accuracy_level - 3.9))`. Larger boxes
use a size-dependent excess-bandwidth estimate. `order_additive` shifts the
same cutoff, so the two settings can overlap and different pairs can resolve to
the same per-level orders. `angular_grid_factor` separately refines directional
sampling. These controls affect the prepared operator and its cost, while the
solver tolerance controls iteration stopping. Compare actions or observables
with a reference on the configurations of interest when choosing them.

The following finite MLFMM measurements use randomly generated non-overlapping
sphere clusters at 10% volume fraction, with radii from 90 to 110 nm,
`lmax=3`, and wavelength 550 nm. All runs use BiCGSTAB at `rtol=1e-4`, a leaf
occupancy target of 32, accuracy level 3, additive order 2, and the default
leaf-size factor of 4.
The 2,000- and 10,000-particle cases are complete solves. The larger cases are
single-iteration probes with the terminal true-residual evaluation disabled.

| backend and dtype | particles | depth | preparation | linear solve | complete run | iterations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NumPy, `complex128/complex128` | 2,000 | 3 | 0.12 s | 568.46 s | 568.58 s | 26 |
| NumPy, `complex64/complex128` | 2,000 | 3 | 0.13 s | 541.66 s | 541.79 s | 26 |
| CuPy, `complex128/complex128` | 2,000 | 3 | 1.97 s | 8.00 s | 10.01 s | 27 |
| CuPy, `complex128/complex128` | 10,000 | 3 | 0.38 s | 139.26 s | 139.64 s | 50 |
| CuPy, `complex128/complex128` | 250,000 | 5 | 7.01 s | 42.77 s | 50.00 s | 1* |
| CuPy, `complex128/complex128` | 500,000 | 5 | 9.55 s | 137.33 s | 147.48 s | 1* |
| CuPy, `complex128/complex128` | 1,000,000 | 6 | 26.17 s | 186.45 s | 213.73 s | 1* |
| CuPy, `complex64/complex128` | 2,000 | 3 | 1.95 s | 5.77 s | 7.76 s | 27 |
| CuPy, `complex64/complex128` | 10,000 | 3 | 0.38 s | 31.85 s | 32.24 s | 50 |
| CuPy, `complex64/complex128` | 250,000 | 5 | 7.07 s | 17.85 s | 25.15 s | 1* |
| CuPy, `complex64/complex128` | 500,000 | 5 | 9.49 s | 35.11 s | 45.17 s | 1* |
| CuPy, `complex64/complex128` | 1,000,000 | 6 | 26.21 s | 120.64 s | 147.69 s | 1* |

At `complex64`, the measured one-iteration linear-solve time rises 1.97x from
250,000 to 500,000 particles, close to the 2.11x increase expected for `N log N`.
It then rises 3.44x from 500,000 to 1,000,000. The memory-aware traversal
explains part of this change: at 500,000 particles the planner retains the
complete leaf-level outgoing state, while at 1,000,000 it reuses a shallower
level and reduces the source-chunk budget. The hierarchy also gains a level at
this size. Thus the probe crosses into a more constrained memory-residency
regime, rather than following only a smooth size-dependent increase in work.

For `complex128`, the source-chunk budget tightens already between 250,000 and
500,000 particles, falling from about 3.2 GiB to 1.8 GiB even though the
planner retains the complete leaf-level outgoing state at both sizes. At
1,000,000 particles it reuses level 4 and the budget falls to about 0.8 GiB.

MLFMM emits particle radiation patterns directly on each leaf's angular grid
and receives the incoming spectrum at the particles. Within sampled-far
transport, only these leaf boundaries visit particle coefficients. Higher levels
carry angular spectra centred on their boxes; phases shift their reference
centres during upward and downward passes. There is no intervening box-centred
SVWF coefficient expansion. The physical particle degree is independent of
the translation cutoff and of any higher degree requested by postprocessing.

The translation cutoff is estimated from the box face diagonal. This is an
accuracy/work heuristic, not a bound on every displacement within a cube.
Physical box sizes and exact-near distance bounds retain the full cube geometry.
Coupling radial lookup tables cover the resolved near interactions. Selected
reception prepares its own near-field lookup and certifies the active pairs
it visits. Translation between source order `lmax_in` and receiving order
`lmax_out` uses radial degrees through `lmax_in + lmax_out`.

Transfers between levels resample angular grids using global Fourier/polar
interpolation with the proper vector-field pole parity.
The downward map is the transpose of its upward partner; both share the same
real factors. Opposite octants share the centre-shift phase table; the
adjoint conjugates the actual physical phase. Opposite M2L offsets share device
translator storage when their diagonals match the antipodal permutation
exactly. Adjoint weight conjugation takes place in the native gather kernel.
The upward interpolation uses the full source grid but cannot
recover unresolved angular content; centre-shift phases can add such content.
Depth two needs no interlevel transfer. `angular_grid_factor` refines angular
sampling independently of the Hankel cutoff (default 1), increasing directional
storage and work throughout the hierarchy. NumPy retains the outgoing hierarchy
and consumes it during a rolling incoming descent. CuPy processes bounded
frontiers, reserving part of the incoming budget for deeper levels rather than
allowing intermediate levels to starve the leaves. Its reverse traversal has a
separate source-frontier policy. Compare full actions and observables against
a reference when selecting accuracy settings.

### Radial lookup accuracy

Angular resampling and radial lookup are separate approximations. Finite
particle coupling uses outgoing spherical Hankel samples for its radial
translations. `SimulationConfig.radial_lut_dr` controls their uniform physical
spacing; zero selects `1e-2 / abs(k)`. The ordinary NumPy and CuPy workflows
both use linear radial lookup. Low-level NumPy `RadialLUT` also supports
nearest-neighbour lookup, but CuPy preparation rejects that policy because its
near kernels implement linear lookup. The low-level `RadialLUT` constructor
and `with_storage` take `max_degree` explicitly. Storage conversion and
degree extension preserve the supplied radial grid and interpolation policy.

MLFMM's default table covers the near interactions, while pairwise coupling
needs the full particle-set extent. Reducing the support reduces the sample
count at fixed spacing. That saving can fund a smaller spacing, but it does not
automatically change the selected resolution. Refine `radial_lut_dr` separately
from the sampled-far cutoff and angular grid when diagnosing coupling error.
Short separations and high radial degrees may need a finer table even when
the wavelength is well sampled.

Outgoing radial samples are evaluated in complex128 at setup. Sampled MLFMM
keeps a wide reference table and derives guarded native-precision storage for
exact-near CuPy execution. The per-degree guards are preserved when changing
storage precision or extending a table on its existing grid. MLFMM validates
the exact-near query domain during preparation on both backends, and finite
CuPy pairwise preparation checks native radius and index representability. If a
query is outside this supported range, refine the radial spacing or use higher
compute precision as appropriate.

Regular spherical Bessel samples are generated only when a regular translation
requests them. This avoids storing a second radial family for ordinary outgoing
coupling. These regular samples include the analytic origin; the outgoing
table's finite singular prefix is padding, not a physical field at the origin.

### Periodic reference phases

`benchmarks/profiling/periodic_phases.py` profiles periodic preparation,
the complete solve, and optional exterior/interior `xy` and `xz` near-field
maps. It uses the 500-sphere prototype geometry in a 3000-unit square cell,
`lmax=3`, wavelength 550, normal-incidence TE illumination, GMRES with
`rtol=1e-4`, and automatic conditioned Ewald windows by default. The most relevant options
are:

- `--coupling-backend {pairwise,mlfmm}` and `--periodic-method {ewald,rayleigh}`;
- `--operator-backend {numpy,cupy}`, precision, and `--cache-mode`;
- `--solver`, `--solver-rtol`, `--solver-restart`, and `--solver-maxiter`;
- `--field-bmax`, `--output-bmax`, `--rayleigh-z-cut`, and
  `--rayleigh-reciprocal-shells`;
- `--skip-nearfield` and `--cuda-profiler-api`.

Preparation includes method-specific work such as Ewald W-cache or Rayleigh
plan construction. The solve phase includes the complete Krylov run. Near-field
maps are reported separately because their cost depends strongly on the number
and placement of points.

Dense Ewald caches store one contiguous modal interaction matrix for BLAS
actions. Uncached Ewald and block assembly use compact angular projections.
Standalone Ewald still evaluates all particle pairs.

The periodic reference profiles use `complex128` accumulation at both compute
precisions. Preparation includes the source and operator setup recorded before
the linear solve. For this reference geometry, automatic Ewald conditioning
resolves to `eta=0.0023633` with 3 real and 13 reciprocal shells.

| backend and dtype | periodic method and cache | preparation | linear solve | complete run | iterations |
| --- | --- | ---: | ---: | ---: | ---: |
| NumPy, `complex128/complex128` | Ewald, cache on | 375.75 s | 12.70 s | 388.59 s | 160 |
| NumPy, `complex128/complex128` | Ewald, cache off* | 0.02 s | 735.37 s | 1099.3 s | 1* |
| NumPy, `complex128/complex128` | Rayleigh, cache off* | 132.89 s | 1.26 s | 134.81 s | 1* |
| NumPy, `complex64/complex128` | Ewald, cache on | 363.43 s | 6.05 s | 369.59 s | 160 |
| NumPy, `complex64/complex128` | Ewald, cache off* | 0.02 s | 726.23 s | 1084.1 s | 1* |
| NumPy, `complex64/complex128` | Rayleigh, cache off* | 130.05 s | 0.92 s | 131.53 s | 1* |
| CuPy, `complex128/complex128` | Ewald, cache on | 14.42 s | 3.12 s | 17.64 s | 160 |
| CuPy, `complex128/complex128` | Ewald, cache off | 0.05 s | 1207.2 s | 1214.7 s | 160 |
| CuPy, `complex128/complex128` | Rayleigh, cache off | 8.37 s | 9.25 s | 17.74 s | 160 |
| CuPy, `complex64/complex128` | Ewald, cache on | 13.94 s | 2.02 s | 16.05 s | 160 |
| CuPy, `complex64/complex128` | Ewald, cache off | 0.05 s | 1205.1 s | 1212.6 s | 160 |
| CuPy, `complex64/complex128` | Rayleigh, cache off | 8.36 s | 2.44 s | 10.87 s | 160 |

The asterisked NumPy cache-off rows are capped at one GMRES iteration, so their
complete-run times do not represent converged solves. Ewald's scalar lattice
sums use `complex128` to mitigate cancellation at both compact compute
precisions.

The same periodic profile can be refreshed directly:

```powershell
python benchmarks/profiling/benchmark_suite.py --suite periodic
```

For a small smoke run, pass `--periodic-maxiter` explicitly and use
`--skip-postprocessing`. Keep rows from one precision and geometry policy
together when making a new comparison.

## Finite implementation choices

The finite path emphasizes scalar-Legendre translation evaluation, reusable
translation tables and radial LUTs, explicit compute/accumulation precision,
the source-parallel CuPy pairwise kernel, the rotated-frame tilted-beam
initial-field fast path, and mode-index contraction for CuPy scattered fields.
The direct CuPy kernel has exact forward and Hermitian-adjoint actions,
supports block right-hand sides, and uses one scalar output mode per CUDA
block. That fixed mode decomposition is intentional: exploratory multi-mode
tiles repeated pair geometry and were slower on the measured workloads.

Several alternatives remain deliberately out of the default API because they
do not improve the general workload enough to justify their memory or
maintenance cost: full `z*kz` precomputation for near fields, giant all-alpha
batches, multiprocessing inside near-field evaluation, hardware-specific
chunk heuristics, and a regular-grid block preconditioner. A
rotation-translation-rotation traversal was likewise tested and eventually
not retained as a second translation backend.

The low-level `solver_preconditioner` hook is still available for applications
with a problem-specific approximate inverse. pyceles does not select one
automatically.

## Periodic scaling and Rayleigh safety

The standalone periodic scaling harness performs a complete preflight before
any solve and writes resumable JSON records:

```bash
python benchmarks/scaling/periodic_ewald_rayleigh.py
```

Rayleigh/Wood anomalies occur when a reciprocal order becomes grazing,

```text
|k_parallel + m b1 + n b2| = k_host.
```

They are singular channels of the artificial periodic lattice, not Ewald
solver failures. Use `pyceles.core.periodic.rayleigh_report` or
`suggest_safe_period_scales` before selecting a period. The geometry-only
report identifies grazing orders but does not predict the minimum of a full
coupling-norm scan. Accuracy comparisons should vary shell and Rayleigh
truncation controls and compare representative cases with a converged Ewald
calculation.

For `method="rayleigh"`, the exact-near cache scales with the number of directed
non-self pairs inside the vertical band. A dense same-height layer can still be
quadratic. Reciprocal work is chunked from a bounded temporary-memory budget;
the persistent phase table and compact near cache remain part of the chosen
algorithm. The default near-band and reciprocal truncation are conservative
heuristics, not formal error bounds.

Periodic output-order selection is separate from Ewald shell selection. Ewald
`real_shells` and `reciprocal_shells` control lattice-sum convergence, whereas
`output_bmax` and `field_bmax` select propagating or evanescent diffraction
orders for output and near-field evaluation. For exterior near fields, choose
`field_bmax` explicitly and check map stability as it is increased.

## Periodic implementation notes

- Periodic many-body solves remain particle-local and operator/Krylov oriented;
  the particle-T actions do not require a dense cluster T matrix.
- Automatic Ewald selection jointly screens eta and fixed real/reciprocal
  windows with full-order representative physical pairs. It includes a
  propagating-order reciprocal guard and independent tail checks. The more
  conservative setup can be substantially slower on a cold configuration;
  resolved plans are cached by compact probe geometry and numerical policy.
  Larger resolved windows also cost more to evaluate, especially in uncached
  actions and reception. `max_shells` is a safety cap, not an accuracy target;
  unresolved automatic plans fail rather than accepting the cap.
- The CuPy Ewald path batches structural sums and same-plane classification
  under a temporary-memory budget; it does not retain a hidden quadratic index
  cache in the matrix-free path.
- Complex hosts retain the same operator and workspace owners, with separate
  device special-function evaluation where needed. Real-host fused radial
  kernels and real-valued reciprocal powers remain specialized for repeated
  applications.
- Rayleigh preparation builds a reciprocal projection plan, one exact periodic
  self block, and a sparse exact-near cache. Its repeated apply scales with
  retained reciprocal orders and directed near pairs rather than all dense
  pairwise blocks, but a dense same-height layer remains effectively
  quadratic.
- The compact repeated-apply cache must fit the guarded device-memory budget;
  preparation counts directed non-self pairs before expanding host pair arrays
  and fails instead of silently switching hot matvecs to host staging.
- The exact band and far scan use the same height-difference predicate. When
  all particle heights fit within the exact band, particle forward and adjoint
  actions skip the zero reciprocal contribution. Off-layer point reception may
  still need reciprocal propagation.
- Near-field evaluation uses the same vertical split as the Rayleigh solve for
  in-slab points. For repeated horizontal destination planes, CuPy reuses
  source-side reciprocal work; pass the complete point cloud in one call when
  practical.

Periodic observable output uses an explicit diffraction-order basis. Ewald
shell controls (`real_shells`, `reciprocal_shells`) are not output-order
controls: `output_bmax` and `field_bmax` select propagating and evanescent
orders. `output_bmax=None` is sufficient for lossless-host `R/T/A`; exterior
Ewald/Rayleigh fields require an explicit `field_bmax` and a stability check.
Absorbing hosts require an explicit reciprocal cutoff because all orders
attenuate, so attenuation alone cannot define a propagating-order output basis.

## Cache management

Process-global precomputation caches are useful when repeating compatible
simulations. They can be cleared explicitly between independent workloads:

```python
import pyceles as pcl

pcl.core.clear_caches()
pcl.postprocessing.nearfield.clear_caches()
```

The library does not clear them automatically because retaining warm tables is
often the fastest choice in an interactive workflow.
