# gpmeep v1 installation and runtime guide

v1.2.0 is a source-only release. The package instructions below install the
latest binary, v1.1.0. For v1.2.0, see the [source build guide](../../GPU_DEVELOPMENT.md)
and [known issues](GPMEEP_V1_2_0_RELEASE_NOTES.md#known-issues).

gpmeep v1.1.0 is distributed as a Linux x86-64 Conda package backed by an exact
Micromamba runtime lock. It keeps the standard Python interface:

```python
import meep as mp
```

Install gpmeep in its own environment. Installing official `pymeep` into the
same prefix is unsupported because both distributions provide the `meep`
module and native `libmeep` ABI.

## Requirements

- Linux x86-64
- glibc 2.17 or newer. The v1.1.0 release is built against the 2.17 sysroot
  and its gpmeep-owned ELF symbol requirements are audited during packaging;
  Ubuntu 22.04/glibc 2.35 is an explicit clean-install qualification target.
- NVIDIA driver reporting CUDA 12.4 or newer through Conda's `__cuda` virtual
  package
- one NVIDIA GPU for CUDA execution; two GPUs for the optional GPU2 check
- network access to the exact conda-forge package URLs in the runtime lock
- adequate local storage for the dedicated environment and Micromamba cache

The v1 build policy compiles every CUDA architecture exposed by CUDA 12.4 from
sm60 upward and adds PTX for the newest supported architecture. Packaging runs
CUDA 12.4 `cuobjdump` on the final `libmeep`, requires its native cubin and PTX
sets to equal the requested build policy, and binds that inventory to the
binary and release manifest by SHA-256. Actual runtime release qualification
was performed on RTX 3090 Ti (sm86). Other generations are portable-build
targets, not yet validated runtime claims.

An explicit `--cuda-architectures LIST` must include at least one native
`-real` target; PTX-only (`-virtual`) packages are rejected before release
provenance is generated.

Maintainers build the binary from a clean commit with
`scripts/build-conda-package.sh --jobs 4`; the job cap is explicit so the
native CUDA/C++ build does not unexpectedly consume every logical CPU.

## One-command installation from a clone

After downloading the release package and its `.sha256` sidecar into a
`downloads/` directory, separate from the builder's default `dist/` output:

```sh
/bin/bash -p scripts/install-gpmeep.sh \
  --prefix /absolute/path/to/gpmeep-v1 \
  --package downloads/gpmeep-1.1.0-cuda124_mpi_openmpi_py311_0.conda \
  --mode gpu1 \
  --gpu-devices 0
```

For two GPUs, use `--mode gpu2 --gpu-devices 0,1`. For installation on a
machine without a visible GPU, use `--mode cpu`; CUDA must still have been
compiled into the package. The installer refuses an existing prefix, verifies
the package SHA-256, materializes the runtime from the explicit lock, compares
the installed archives with the lock, installs the package without dependency
resolution, verifies provenance, and runs the installed self-check.
Micromamba's local-package repodata check runs in warning mode only for that
one `--no-deps` transaction because a direct file has no channel repodata;
the installer first requires and verifies the package's external SHA-256.
When run from a Git clone, the installer automatically requires the embedded
package source commit to equal that clone's exact HEAD. When using an exported
source tree, pass the release's full commit with `--expected-source-commit`.

It creates only these caller-selected paths:

- the requested environment prefix;
- `<prefix>.micromamba-root`, its dedicated package cache;
- `<prefix>.micromamba-root/home`, a private HOME used only by clean-environment
  Open MPI verification;
- `<prefix>.self-check.json`, unless `--report` selects another absent path.

On failure, these paths are retained for diagnosis. The installer does not
silently remove or overwrite an existing environment.

## Installed verification

```sh
/absolute/path/to/gpmeep-v1/bin/gpmeep-verify-provenance \
  --prefix /absolute/path/to/gpmeep-v1

/absolute/path/to/gpmeep-v1/bin/gpmeep-self-check \
  --mode gpu1 --gpu-devices 0 \
  --report /absolute/new/path/gpmeep-self-check.json
```

These relocatable launchers always execute the `python3.11` and MPI helpers
from their own installed prefix. They are safe to invoke by absolute path
without activating the environment and do not resolve Python or MPI through
the caller's `PATH`.

`gpu1` runs fresh CPU and CUDA processes and compares field/flux observables.
`gpu2` additionally launches two MPI ranks, requires distinct device UUIDs,
pinned MPI traffic, waitsome completion, CUDA work on each rank, and zero CPU
fallback. These are small correctness checks and are not performance results.
Release maintainers additionally run the two-sample installed-package AuNP
replay documented in [the performance summary](GPMEEP_PERFORMANCE.md#installed-package-replay-gate).
That replay is a packaging-regression gate, not a new benchmark claim.

## Backend selection

Strict selection fails instead of silently falling back:

```python
mp.gpu.set_backend("cpu")
mp.gpu.set_backend("cuda")
```

Since v1.1.0, `auto` is rejected. `Simulation.run` evaluates the explicit choice
when the run starts. Starting in v1.2.0, a mismatch warns once per policy class
per process and proceeds on the selected backend by default. Set
`MEEP_GPU_BACKEND_MISMATCH=error` to restore the old stopping behaviour: catch
`meep.backend_policy.BackendRecommendationMismatch`, inspect its telemetry,
acknowledge its exact challenge with
`mp.gpu.acknowledge_backend_mismatch(challenge, reason)`, and repeat that run
once. The default `scope="simulation"` reuses only that object's unchanged
policy inputs; a different `until` needs a new acknowledgement. Pass
`scope="process"` to cover later runs and Simulation objects with the same
selected/recommended backend pair, reason class, policy version and MPI topology
digest, regardless of cell count, run length, monitor/source counts, memory
estimate or recommendation confidence. The first exact retry must still be
unchanged. See [the crossover guide](GPMEEP_GPU_CROSSOVER.md) for the complete
example and telemetry. The same flow works after
`Simulation` initialization: an ordered per-rank native state digest binds
monotonic fields and material-structure mutation epochs plus core solver state.
Any intervening native step, reload/reset, material/source/component change,
DFT add/update/load/scale/removal, boundary change, synchronization, or owner
replacement invalidates the acknowledgement before the repeated run.

Unset `MEEP_GPU_BACKEND_MISMATCH` or explicit `warn` proceeds on the selected backend
and emits `meep.backend_policy.BackendRecommendationWarning` (`UserWarning`)
once per policy class per process. Only `error` requires the challenge/retry
exchange; other values, including an empty string, raise `BackendRecommendationError`.
MPI ranks must use the same value, including whether it is unset.
Telemetry records environment acknowledgement with
`acknowledgement_reason="MEEP_GPU_BACKEND_MISMATCH unset (default warn)"` when unset,
or `acknowledgement_reason="MEEP_GPU_BACKEND_MISMATCH=warn"` for explicit `warn`,
plus `acknowledgement_reused=false` and the setting in
`policy_environment`. `MEEP_GPU_DISABLE_BACKEND_ACK_SCOPE_CACHE=1` disables both
simulation and process reuse; unset and explicit `warn` do not use either cache.

This recommendation guard applies to `Simulation.run`, `run_k_point`,
`solve_cw`, and `solve_eigfreq`. CUDA availability, memory, device mapping, or
MPI-topology defects raise `BackendEnvironmentError` and cannot be bypassed by
an acknowledgement or either warning mode. Direct low-level `mp.fields` calls remain explicit and
fail closed in the C++ engine, but do not have enough `Simulation` metadata for
the high-level suitability recommendation.

gpmeep binds canonicalizable custom Python callback state, including
transitive function/descriptor/global/module and iterator/generator
dependencies, function attributes and annotations, bound-owner state,
class/MRO slots, container subclasses, and alias/cycle topology. Simulation
semantic state is included, and material/checkpoint/chunk-layout input files
are SHA-256 content-bound. Direct static module attributes are supported; a
module nested behind a container/object and opaque native callable state use
the v27 fallback: hashed process-local object identities. Ordinary lambdas and
numeric closures remain exact; `lambda t: np.random.randn()` is accepted with
non-exact native dependencies. The same objects support an unchanged retry in
either acknowledgement scope; replacing them changes the challenge. Hidden
mutations inside opaque objects cannot be detected. Matching selections proceed.
Telemetry adds `workload_fingerprint_exact` and
`workload_fingerprint_non_exact_types` (up to eight type names, no object reprs).
Skipped fingerprints report false and an empty list; check
`workload_fingerprint_evaluated`. MPI still requires agreement on exact portions
and non-exact positions/types, and warns once per process that rank consistency
of those callables cannot be verified. Environment failures remain fatal.
The fallback catches only the internal unsupported-representation exception;
modified trusted dependencies, spoofed code/class metadata, malformed state,
and broken invariants still fail preflight even alongside opaque callables.
Opaque callables, modules nested in containers, and suspended generators may
use identity fallback because their state is unavailable to exact traversal.
The internal
adjoint `sourcedata` exception combines its native SHA-256 manifest with
canonicalized Python proxy attributes.

The environment alternative must be set before Python starts:

```sh
MEEP_GPU_BACKEND=cuda CUDA_VISIBLE_DEVICES=0 python simulation.py
```

For production two-GPU pinned transport:

```sh
CUDA_VISIBLE_DEVICES=0,1 \
MEEP_GPU_BACKEND=cuda \
MEEP_GPU_ALLOW_OVERSUBSCRIBE=0 \
MEEP_GPU_MPI_TRANSPORT=pinned \
MEEP_GPU_MPI_COMPLETION=waitsome \
mpiexec -n 2 python simulation.py
```

The installed examples are under `<prefix>/share/gpmeep/examples`.

## Shared-memory files left by runs without `mpirun`

A process that imports `meep` without an MPI launcher (`python script.py`, the usual way
to run on one GPU) leaves one file `/dev/shm/sm_segment.<host>.<uid>.*` behind when it
exits, whatever the way it exits. This comes from Open MPI (observed with 5.0.10), not from
gpmeep: its shared-memory transport creates the file for a singleton process, and at
finalisation the shared-memory framework is closed before the transport removes the file.
Upstream Meep and a bare `mpi4py` program built on the same Open MPI behave the same way.
Runs started through `mpirun` do not leave the file.

Setting `OMPI_MCA_btl=^sm` for a run without `mpirun` prevents the file from being
created; a single process has no use for that transport. Do not set it for multi-rank runs
on one node, where it disables the shared-memory transport between the ranks. gpmeep does
not set it for you. Files that are already there can be removed when no MPI job of yours
is running.

## Removal and reinstall

Package-level removal is performed with the same Micromamba root used during
installation:

```sh
<clone>/.tools/micromamba --no-rc remove --yes \
  --root-prefix <prefix>.micromamba-root --prefix <prefix> gpmeep
```

Reinstall the same checksum-pinned package with `micromamba install --no-deps`
and rerun both installed verifiers. The v1 release qualification also tests a
fully relocated prefix and a clean uninstall/reinstall cycle.
