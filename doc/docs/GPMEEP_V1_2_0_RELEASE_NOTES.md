# gpmeep v1.2.0 release notes

2026-12-27

Source-only release. No new binary package is published. The latest binary
remains v1.1.0.

Upstream Meep merged an official CUDA/HIP GPU backend into its master branch in December 2026 (NanoComp/meep PRs #3400–#3416). gpmeep is an independent fork based on upstream commit `3be5b944`.

## Changes since v1.1.1

- Less CPU work per CUDA step and a new rule for batching curl updates.
- A warning by default when the selected backend differs from the recommendation.
  The guard now estimates device memory from the workload, including polarization,
  susceptibility terms and DFT regions. Workloads that cannot be described exactly
  receive a less precise recommendation.
- Improved FP32 stability for dispersive and gyrotropic media. The increment-state
  updates form coefficients in double precision and round each entry once.
- The eigenmode solver keeps the last Newton correction to the matched wavevector.
- The `gpu-step-db` test supports arbitrary MPI rank counts and reports rank-local
  failures. The MPI backend-policy test now handles two or more ranks.
- The release build's installed CUDA qualification sets
  `MEEP_GPU_BACKEND_MISMATCH=error`, the mode it was written for; it predates the
  warn-by-default guard. The guard and the solver are unchanged.

### Validation and DFT decay

The validation runner honours explicit per-case execution contracts: `test_material_omp.py` runs once on CPU with two OpenMP threads and dynamic adjustment off, even in CUDA or paired suites, and its material byte-width check follows build precision; cases without an execution entry, including host-only cases, retain the suite's backend and one thread in every collected suite.

The `stop_when_dft_decayed` documentation now describes its aggregate scalar-norm
test and its limitations in single precision. Its stopping behaviour is unchanged
in both precisions. An experimental rounding-plateau detector was rejected:
finite windows of scalar norms cannot certify that a slowly decaying or oscillating
contribution has reached its accumulation floor. No automatic tolerance floor,
plateau termination, new option, or plateau warning is included in this release.

### Backend selection

The backend recommendation guard now warns and proceeds on the selected backend
when `MEEP_GPU_BACKEND_MISMATCH` is unset. It emits one
`BackendRecommendationWarning` per policy class per process, naming the selected
and recommended backends. The guard never switches the backend.

To restore the v1.1.x stopping behaviour, set
`MEEP_GPU_BACKEND_MISMATCH=error`. The existing challenge, acknowledgement,
unchanged exact retry, and simulation/process reuse scopes remain available in
that mode. Explicit `warn` retains warning-and-proceed behaviour. Other values,
including an empty string, are rejected.

Policy version v32 retains the distinction between default acceptance and explicit
`warn` through
`acknowledgement_reason`: `"MEEP_GPU_BACKEND_MISMATCH unset (default warn)"` versus
`"MEEP_GPU_BACKEND_MISMATCH=warn"`. Both record `acknowledgement=true`,
`acknowledgement_scope="environment"`, and `acknowledgement_reused=false`.

All ranks must agree on the setting, including whether it is unset. Selected-CUDA
environment defects, such as insufficient device memory or invalid device
mapping, still raise `BackendEnvironmentError` in every mode and cannot be
acknowledged.

The trusted-method wrapper diagnostic now explains the unchanged MPI workload-comparison restriction and advises removing the wrapper for MPI runs or using one process.

The v32 size recommendation uses a dimension/dispersion table and stored cells
per rank after symmetry reduction. The 3D thresholds are 131,072 cells without
and 49,152 with dispersive media; 2D (including cylindrical) uses 786,432 and
131,072 respectively, and 1D uses 1,048,576 and 98,304. CUDA is not recommended
for zero extended directions. These values belong to the calibration machine
and build `2b631771`: the final 2026-11-29 box calibration compared one RTX
3090 Ti against the fastest of one, two, four and eight CPU ranks on an 8-core
i9-11900K,
using medians of three repetitions at a 330 W GPU cap. Run-length and monitor
conditions still apply, and workloads can favor the other backend. By default
the guard only warns and proceeds on the selected backend.
Telemetry and both acknowledgement reuse scopes now bind the threshold row.

See the [crossover guide](GPMEEP_GPU_CROSSOVER.md) for examples and telemetry.

### Adjoint example and CUDA performance

The adjoint example `python/examples/adjoint_optimization/multilayer_opt.py` now passes
`decay_by=1e-8` in single precision (1e-11 as before in double precision). With the default
tolerance its adjoint solve took between about 110,000 and 690,000 steps in single precision
depending on build details, because the watched ratio stays near 1e-9; with 1e-8 the CPU path
and CUDA stop at the same steps and the checks of the example pass. Other adjoint examples keep
the default: a tolerance must be validated per problem (for `waveguide_crossing.py` 1e-8 is
too loose).

The CUDA path does less host work per chunk and time step. With PML the cell is divided into
3, 9 or 27 chunks, and part of the time per step did not depend on the grid size. Now (a) the
"D minus P" step of standard Lorentzian/Drude media is one launch per component and chunk
instead of one copy and one subtraction launch per pole, with the same sequence of
single-precision subtractions per element; (b) a chunk's boundary preparation is reused until
one of its arrays is allocated, freed or invalidated; (c) environment switches read on per-step
paths are read once, on first use, so they must be set before stepping. No computed value
changes: the builds before and after give identical field, work, polarization and flux arrays
on the CPU path and on CUDA in 38 test configurations. Measured on an RTX 3090 Ti (microseconds
per step, before and after): 32^3 vacuum with PML 441 and 310; 32^3 with a six-pole metal sphere
2,313 and 973; 128^2 with the same metal 363 and 208; 64^3 vacuum 762 and 666. Grids of 256^3
and larger change little. The counter `prepare_host_nanoseconds` now covers only preparations
actually carried out; `prepare_reuses` counts the reuses.

Automatic CUDA curl batching now allows 1,100 logical blocks per saved launch
(`operation_count - 1`), with at least three operations; each operation contributes
`ceil(point_count / 256)` blocks. The 2026-11-29 RTX 3090 Ti PML-box measurements
favor batching through 192^3 and 1024^2, and at 100,000 cells in 1D, but show
regressions at 256^3 and 2048^2 and above. The new rule selects all those measured
wins and rejects all those regressions. It replaces the whole-phase and
largest-operation SM limits, which rejected profitable grids, and does not
extrapolate SM scaling from one device. Kernels and per-element arithmetic are
unchanged; the existing force/disable switches remain available. E/H and
multi-monitor DFT selection are unchanged.

The 1D `multilayer_opt` validation workload, which v1.1.0 ran 5 to 6 % slower on CUDA than
v1.0.3 at equal steps (follow-up item 1 of the v1.1.0 notes), is now 3.4 % faster than v1.0.3
at equal steps; the increase had been in the boundary preparation that is now reused.

Cost of the backend guard under MPI, measured and left as it is in this release. With more than
one MPI rank the guard compares the workload across the ranks at every call of `Simulation.run`.
On an 8-core i9-11900K with eight ranks this takes 0.1 to 0.25 s per call (about 0.33 s when the
call has step functions), whatever the grid size; with two ranks on two GPUs about 0.09 s. With
one process the guard returns after about 0.2 ms. A script that calls `run` once and steps for a
long time does not notice it; one that calls `run` hundreds of times with several ranks (an
optimisation loop on several GPUs, for example) pays it every time. Apart from this cost per
call, the CPU path of gpmeep and upstream single precision take the same time per step with eight
ranks within the measurement noise (0.2 % at 256^3); with one rank the CPU path costs 1 to 5
microseconds more per step than upstream, which is visible only on grids of a few thousand cells.
This is what the v1.1.0 notes listed as "residual CPU slowdown beyond the guard cost"
(follow-up item 4).

## Known issues

The MPICH claim-table defect, the aarch64 Near2Far issue and a use-after-free
in a test remain open. Guard simplification and correction of the device-memory
overestimate are also pending. The guard can refuse a run that would fit, even
in warning mode.

The bundled validation runner (`scripts/run-python-validation.sh`) predates the
warn-by-default guard. On a CUDA case for which the guard recommends the CPU, its
guard-evidence check stops with `final acknowledgement state differs` after the
simulation has finished; the solver result is not affected. In the smoke tier this
affects one of 15 cases (`straight-waveguide.py` on CUDA). The runner removes
`MEEP_GPU_BACKEND_MISMATCH` from the case environment, so setting it does not help.

The [follow-up list](GPMEEP_V1_1_X_FOLLOWUPS.md) gives details for every open item.

- **2–4** — Equal-work validation for `multilayer_opt`, divergent adjoint stopping
  times and the per-call MPI guard cost described above.
- **5–6, 8–9** — Installed-package runner support, unittest registration,
  fixed-length build prefixes and Open MPI shared-memory cleanup.
- **10–16** — Package ownership checks, rejection of obsolete build strings,
  binding of regression and route evidence, fallback counting, replay and
  installation provenance, and coverage of embedded media.
- **17–23** — Tag signing, clearer source provenance, tracking new findings,
  separate Ubuntu 22.04 and 24.04 host tests, build receipt portability,
  release-tool updates and retries after GitHub writes.
- **24** — Persistent centred-grid DFT monitors can read outside a chunk.
- **25–28** — Device-memory overestimation, misleading mismatch reasons,
  memory checks after initialization and sensitivity of 2D thresholds to polarization.
- **29–30** — Development locks can produce libraries requiring GLIBC_2.38,
  preventing import on Ubuntu 22.04. The Conda `--development-build` path
  fails its v1.1.0 contract digest check.

### Workarounds

`add_dft_fields(..., persist=True)` on the centred grid can require averaging
neighbours outside a chunk's field array, depending on how the cell is divided
into chunks. More MPI ranks or PML can make this more likely. On CUDA the run
stops with a range message such as
`Meep CUDA DFT first average offset is outside the field array`.
On CPU, as in upstream Meep, values next to chunk boundaries of such a monitor
are not defined. This inherited defect is not repaired in gpmeep; the CUDA range
check stays. Use `yee_grid=True` for persistent monitors, as `meep.adjoint` does.

Known behaviour, unchanged: a run without `mpirun` leaves one Open MPI shared-memory file
in `/dev/shm`. The cause is in Open MPI and the same happens with upstream Meep; the
[installation guide](GPMEEP_INSTALLATION.md) describes it and the setting that avoids it.

## Authorship

gpmeep was conceived, created, and is led by Dong-Joon Yi.

Codex and Claude assisted with writing the code.
