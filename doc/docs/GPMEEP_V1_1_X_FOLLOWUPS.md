# gpmeep v1.1.x follow-up work

Open items carried forward after the v1.1.0 release (2026-11-20). Most of them
are already listed in the v1.1.0 release notes; this file tracks them in one
place.

## Performance and correctness

1. RESOLVED in v1.2.0: GPU `multilayer_opt` was 5-6% slower than v1.0.3 on the
   equal-step runs. The increase was in the host preparation of boundary copies,
   repeated for every chunk and boundary phase of every step; the preparation is
   now reused. At equal steps the workload is 3.4% faster than v1.0.3 on an
   RTX 3090 Ti (three repetitions each).
2. Equal-work or fixed-step `multilayer_opt` validation. v1.1.0 applied a
   single-case release-gate exception that evaluates only the equal-step runs;
   the goal is to remove that exception.
3. CPU/GPU adjoint run2 stopping divergence. After the FilteredSource
   correction, v1.1.0 GPU run2 takes 605359 steps versus 206857 in v1.0.3.
4. CHARACTERISED in v1.2.0, not changed: the CPU-path slowdown against upstream
   single precision is the guard's cost per call of `Simulation.run` under MPI
   (0.1 to 0.25 s with eight ranks, about 0.33 s with step functions) plus 1 to 5
   microseconds per step with one rank. Per step with eight ranks the two builds
   agree within the noise. Reducing the per-call cost (reusing the cross-rank
   comparison when the workload has not changed) is left for a later release.
5. Installed-package runner mode.
6. Unittest manifest registration.
7. RESOLVED: `material_omp` has a validated CPU/two-thread manifest execution
   contract with dynamic adjustment off; this explicit contract runs the case
   once on CPU even in CUDA or paired suites, with terminal checks expecting
   CPU, and the material byte-width assertion follows build precision. Cases
   without an execution entry, including host-only cases, retain one thread
   and the selected backend in every collected suite.
8. Fixed-length build prefixes, so ELF bytes do not depend on the build output
   path length.
9. Open MPI shared-memory files (`/dev/shm/sm_segment.*`) are left behind by
   validation workers that import meep without `mpirun`, even after a normal
   exit. Reproduce, find the cause, and make runs clean up after themselves.

## Validation tooling

10. Reconcile installed files, links and ownership against the package archive,
    and reject unowned extra files.
11. Negative test for the obsolete `_0_release` build string.
12. Bind numerical-regression evidence to the actual campaign and M4 report IDs
    and raw data.
13. Derive feature and route counts from producer evidence, and strengthen the
    binding of host and specialized results.
14. Replace the fallback-counter aggregation, which can sum missing keys, with
    actual CUDA fallback evidence.
15. Strengthen the trust boundary of non-live replays and caller-declared image
    identity; bind actual install and namespace creation evidence.
16. Extend the media census beyond `<img>` elements.
17. Design signing and verification for annotated release tags.
18. Document that `validated_engine_commit` is an ancestor anchor; the shipped
    engine is the binary source commit recorded in `PUBLIC_RELEASE.json`.
19. Let audit records carry new finding IDs with an open or closed state.
20. Validate Ubuntu 22.04 and 24.04 compatibility on separate hosts, in addition
    to the namespace-isolated checks.
21. Reduce the build receipt's dependence on host system tool hashes, which
    change with routine operating-system security updates.

## Release tooling

22. Merge the release-tooling corrections made after the v1.1.0 source freeze
    into the source tree. The tagged v1.1.0 source contains the release tooling
    as it was at the freeze.
23. Retry briefly after GitHub write operations (repository settings, release
    publication) before verifying them, instead of failing on a delayed read.

## Known limitations

24. Known upstream limitation, not scheduled for repair in gpmeep:
    `add_dft_fields(..., persist=True)` on the centred grid can require averaging
    neighbours outside a chunk's field array, depending on how the cell is
    divided into chunks. More MPI ranks or PML can make this more likely. CUDA
    stops the run with a range message such as
    `Meep CUDA DFT first average offset is outside the field array`.
    On CPU, as in upstream Meep, values next to chunk boundaries of such a
    monitor are not defined. Keep the CUDA range check; use `yee_grid=True`
    for persistent monitors, as `meep.adjoint` does.

## Found after the v1.2.0 development freeze (2026-12)

Observed on the frozen development commit `69583b25`; not changed there.

25. The backend guard's device-memory estimate is larger than the memory the run
    actually uses: about 20% for 3D grids with a dispersive medium (about 380 B
    per stored cell estimated against 300 to 320 B used for library gold) and
    more for 2D. Because a memory refusal is an environment error that cannot be
    acknowledged, runs that would fit are refused, for example a 512^3 gold
    sphere on two 24 GB GPUs (about 21.7 GB per GPU used by the trend of smaller
    sizes, 25.4 GB estimated) and an 8192^2 gold disc on one 24 GB GPU (about
    19 GB). Calibrate the per-term bytes against measured device memory. Note
    that the polarization arrays of every susceptibility are allocated on every
    chunk once any chunk needs them (upstream `structure::add_susceptibility`),
    so a per-chunk estimate would be wrong; only the sigma arrays are per chunk.
26. The guard's mismatch warning names the size row ("threshold 131,072 cells
    per rank; this run has 7,077,888") even when the CPU recommendation comes
    from the run-length condition (fewer than 256 expected time steps). State
    the condition that decided the recommendation.
27. The memory decision is made at the first `Simulation.run`, after the
    structure and fields have been initialized, so a refused large run first
    spends the whole initialization (tens of minutes for 10^8 cells with many
    dispersive terms). Make the memory decision before initialization.
28. The 2D thresholds were calibrated with one polarization. With both
    polarizations (Ez and Hz sources) the measured 2D vacuum crossing on the
    calibration machine is about 160,000 cells, well below the 786,432 threshold,
    so the guard recommends the CPU where one GPU is already faster. Calibrate
    or document the dependence on the number of field components.
29. The development environment locks (`environment/locks/*-linux-64.lock`)
    resolve `sysroot_linux-64` 2.39, so a library built in them requires
    GLIBC_2.38 (`__isoc23_strtol`, `__isoc23_strtoull`) and does not import on
    glibc 2.35 systems such as Ubuntu 22.04. The release package uses
    `c_stdlib_version` 2.17. Pin `sysroot_linux-64` 2.17 in the development
    environments and regenerate the locks with the validation suites.
30. `scripts/build-conda-package.sh --development-build` fails on dev/v1.2.0 at
    the v1.1.0 development contract check ("contract canonical digest differs").
    Update the contract, validator and audit together for v1.2.0.
