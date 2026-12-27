# Choosing CPU, automatic, or CUDA execution

gpmeep does not promise that a forced GPU run is faster than CPU for every
simulation. CUDA can win when each rank has enough parallel work per launch to
repay device dispatch, synchronization, and MPI costs. A small spatial domain
can remain launch dominated even when it executes millions of timesteps.

## Explicit-choice contract (v1.2.0)

v1.1.0 accepts only `cpu` and `cuda`. The user chooses; gpmeep never switches
that choice, silently falls back, or selects a backend automatically. An omitted
choice retains Meep-compatible CPU default behavior but is still evaluated by
the recommendation guard.

Starting in v1.2.0, a recommendation mismatch warns once per policy class per
process and proceeds on the selected backend by default. To restore the
v1.1.x challenge/retry behaviour, set `MEEP_GPU_BACKEND_MISMATCH=error` before
running. The following example uses that explicit stopping mode:

```python
import os
import meep as mp
from meep import backend_policy

os.environ["MEEP_GPU_BACKEND_MISMATCH"] = "error"
mp.gpu.set_backend("cuda")
sim = mp.Simulation(...)

try:
    sim.run(until=100)
except backend_policy.BackendRecommendationMismatch as mismatch:
    print(mismatch.telemetry)
    mp.gpu.acknowledge_backend_mismatch(
        mismatch.challenge,
        "measured production comparison intentionally selects CUDA",
    )
    sim.run(until=100)
```

With `MEEP_GPU_BACKEND_MISMATCH=error`, the first mismatch stops before
initialization or field mutation. The
acknowledgement is reason-bearing, MPI-collective, exact-workload-bound, and
one-shot. With the default `scope="simulation"`, an unchanged retry succeeds
and later runs of only that `Simulation` object may reuse its unchanged policy
scope; changing `until` still requires a new acknowledgement, as does a different
simulation. For repeated runs or a parameter sweep, a user may instead pass
`scope="process"`:

```python
mp.gpu.acknowledge_backend_mismatch(
    mismatch.challenge,
    "measured batch intentionally selects CUDA",
    scope="process",
)
```

After the unchanged exact retry succeeds, that explicit opt-in covers later runs
in the same process with the same selected backend, recommended backend, reason
class, threshold row (extended directions, dispersion and threshold), policy
version and MPI topology digest. Cell count, run length (including
a different `until`), monitor/source counts, memory estimate, recommendation
confidence and the `Simulation` object may all change without a new challenge.
Both caches are limited to 32 entries, are reset after a fork, and always
recheck environment and device-mapping failures. Neither mode is a persistent
backend preference or automatic selection. MPI reuse still compares canonicalizable
workload state and non-exact positions/types on every run; disagreements cannot
inherit either scope. A one-rank reuse path may
skip that rank-consistency work. For an initialized simulation, a
pending exact challenge additionally binds ordered per-rank native fields
and material-structure manifests. Their monotonic mutation epochs and core
solver state make an unchanged immediate retry possible while invalidating that
pending challenge after stepping, reload/reset, material/source/component changes, DFT
add/update/load/scale/removal, boundary changes, synchronization, or
native-owner replacement. Inspect
`mp.gpu.pending_recommendation` before acknowledgement and
`mp.gpu.recommendation` after an accepted decision. Telemetry includes the
selected/recommended backend, reason class and confidence, stored rank-local cells, extended directions, dispersion, applicable threshold,
run-length estimate, source/monitor structure, launch and transfer estimates,
actual MPI/GPU topology, policy/evidence identifier, and acknowledgement audit.
Process reuse preserves the original reason and origin cohort digest and sets
`acknowledgement_reused_by_class=true` alongside `acknowledgement_reused=true`
and `acknowledgement_scope="process"`.

Unset `MEEP_GPU_BACKEND_MISMATCH` or set it to `warn` to accept acknowledgeable
mismatches without the challenge/retry exchange and proceed on the selected backend. A Python
`meep.backend_policy.BackendRecommendationWarning` (a `UserWarning`) reports the
backend pair, reason class and acceptance reason once per policy class per process.
The warning explains that `MEEP_GPU_BACKEND_MISMATCH=error` makes the guard stop.
Only `error` requires acknowledgement; any other value (including an empty string) raises
`BackendRecommendationError`. All MPI ranks must use the same value, and MPI
workload consistency checks still apply; unset and explicit `warn` must not be
mixed across ranks. Telemetry records
`acknowledgement=true`, `acknowledgement_scope="environment"`,
`acknowledgement_reused=false`, and the setting in `policy_environment`.
The `acknowledgement_reason` is `"MEEP_GPU_BACKEND_MISMATCH unset (default warn)"`
when unset, or `"MEEP_GPU_BACKEND_MISMATCH=warn"` when explicitly set to `warn`.
Environment-class failures still raise `BackendEnvironmentError`.

`MEEP_GPU_DISABLE_BACKEND_ACK_SCOPE_CACHE=1` disables both simulation and process
reuse. With the mismatch variable set to `error`, each mismatched run then
requires an exact acknowledgement. Unset or explicit `warn` continues to
accept mismatches without using either cache.

The guard covers the high-level `Simulation.run`, `run_k_point`, `solve_cw`,
and `solve_eigfreq` entry points before they mutate solver state. Environment
and device-mapping failures raise `BackendEnvironmentError` and are never
acknowledgeable. Direct low-level `mp.fields` use still receives the engine's
explicit, all-or-nothing CPU/CUDA enforcement, but it has no high-level
`Simulation` workload metadata from which to issue a suitability recommendation.

Callback fingerprints cover transitive Python-function and descriptor
dependencies, function attributes and annotations, mutable globals, statically
accessed module attributes, iterator/generator state, bound built-in owners,
instance dictionaries and MRO slots, mutable class/base-class state, and
built-in subclass state. Stable traversal reference numbers preserve aliases,
shared subgraphs, and cycles without embedding process-local addresses.
Simulation semantic instance state is included, and checkpoint/material input
files are content-hashed. Adjoint-generated SWIG `sourcedata` combines its
native content SHA-256 manifest with Python proxy attributes. Policy v27 uses
hashed process-local object identities for non-exact portions, including opaque
native callable dependencies such as `np.random.randn`. The same objects permit
an unchanged acknowledgement retry in either scope; replacements change the
challenge. Hidden mutations within opaque objects cannot be detected. Matching
backend selections also proceed. Telemetry exposes `workload_fingerprint_exact`
and `workload_fingerprint_non_exact_types` (up to eight type names, no object
reprs); skipped fingerprints report false and an empty list. MPI requires the
exact portions and non-exact positions/types to agree, binds all ranks' local
fingerprints into the retry challenge, and emits one
`BackendRecommendationWarning` per process that rank consistency of those
callables cannot be verified. Native derived
runtime caches are excluded only for the exact Meep `Simulation` type and
never remove a same-named user field. Package-owned class exclusions require
both the imported class identity and its original member descriptor identity;
spoofed module names and monkey-patched Meep methods receive full transitive
user-code canonicalization.
Detected modifications to trusted package dependencies remain fatal. Identity
fallback cannot absorb authentication failures, spoofed function code/class
metadata, malformed internal state, or broken guard invariants, even when the
same workload also contains opaque callables.
Wrapping a trusted Meep class method (for example, with a profiler) is detected
as a package dependency modification: under MPI the guard cannot compare this
workload across ranks, even in warn mode. Remove the wrapper for MPI runs, or
run with one process.

The size criterion uses stored cells per rank:
`ceil(global cells / symmetry reduction / ranks)`. Symmetry reduction is the
same factor used by the device-memory estimate. Policy v32 uses this table:

| Extended directions | No dispersive medium | Dispersive medium |
|---|---:|---:|
| 3 | 131,072 | 49,152 |
| 2 (including cylindrical coordinates) | 786,432 | 131,072 |
| 1 | 1,048,576 | 98,304 |
| 0 | CUDA is not recommended | CUDA is not recommended |

Values are minimum stored cells per rank for a CUDA recommendation. The guard
uses the cell directions counted by its global-cell estimate: a 3D cell with
one zero extent counts as two, and cylindrical coordinates count as two.
A named medium is dispersive when its electric or magnetic susceptibility list
is nonempty. The guard inspects geometry materials, the default material,
extra materials, and both media of a `MaterialGrid`. Material functions,
epsilon functions and epsilon input files do not establish dispersion;
conductivity alone does not count.

These thresholds belong to the calibration machine and build `2b631771`:
one RTX 3090 Ti compared with the fastest CPU setting of an 8-core Intel Core
i9-11900K: upstream single precision with one, two, four or eight ranks and double
precision with one, four or eight ranks (two and four ranks were added on
2026-12-02; near the crossings eight ranks are the fastest except for 3D with
dispersive media, where four are; on large grids four ranks are the fastest).
The final calibration measured box problems
using medians of three repetitions at a 330 W GPU power cap. It is identified
in telemetry as `v120-dimension-dispersion-crossover-20261129-2b631771`.

Log-log interpolation of the box measurements gave these approximate crossing
sizes, in stored cells:

| Extended directions | No dispersive medium | Dispersive medium |
|---|---:|---:|
| 3 | 71,000 | 46,000 |
| 2 | 576,000 | 115,000 |
| 1 | 1,016,000 | 65,000 |

The threshold is the next value of the form `2^k` or `3 x 2^(k-1)` above the
crossing. The one exception is 3D without dispersion: the registered
`edge_emitter_3D` example with near-to-far-field monitors was still slower on
the GPU than with the fastest CPU setting at 129,000 cells, so its row's threshold is
placed above that size, at 131,072. Workloads differ: sphere scattering with
twelve DFT flux monitors of sixteen frequencies was already faster on the GPU
at 64,000 cells, for both dielectric and gold spheres. All thirteen registered
inversion scripts were below their rows' thresholds. These calibration results
are not a hardware-independent performance guarantee.

The run-length condition remains at least 256 expected timesteps when the
length is known. A workload with at least 64 monitors is recommended for CPU
when stored cells per rank are below four times its row's threshold. A short
run or a workload with many monitors can still be faster on the other backend;
measure the workload on the target machine. Unknown duration lowers confidence.
CUDA is recommended only when every rank also has a compatible, uniquely
mapped device with adequate memory. Missing or duplicate devices and
inconsistent distributed state are environment failures, not crossover evidence.
By default the guard only warns on a recommendation mismatch and proceeds;
it never changes the selected backend.

| Workload shape | v1.2.0 starting choice | Expected guard advice |
|---|---|---|
| Large stored grid per rank with sustained FDTD work | `cuda` when the row's threshold is met | CUDA when run length, monitor count, device mapping and memory also pass |
| Grid below its row's threshold or short run | `cpu` | CPU below the threshold or below 256 known expected timesteps |
| Many monitors on a small grid | `cpu`, then measure | CPU with at least 64 monitors below four times the row's threshold; monitor workloads can differ from the boxes |
| Multi-GPU with small rank-local partitions | fewer ranks/GPUs, then select explicitly | CPU when stored cells per rank fall below the row's threshold |
| Invalid, duplicate, or memory-inadequate GPU mapping | fix configuration before retrying | terminal `BackendEnvironmentError` for selected CUDA; acknowledgement is forbidden |
| Adjoint optimisation | select from end-to-end measurement | the guard uses the FDTD threshold row and run conditions; all thirteen registered inversion scripts were below their rows' thresholds |

### Canonicalization failure classification

The v27 fallback catches only `_CannotCanonicalizeExactly`, an internal subclass
of `BackendRecommendationError`. Direct exact traversal still raises that
exception; only a workload traversal with `allow_inexact=True` and an active
identity-reference context may replace the unsupported subtree. All other
exceptions remain fatal. Classification is structural, never based on message
text. The following audit groups all explicit raise sites on the workload and
native-state fingerprint paths by helper and failure condition.

| Raise site / condition | Classification and reason |
|---|---|
| `_numpy_array_token`: non-ndarray buffer exporter | Inexact: exporter state has no supported representation. |
| `_numpy_rng_token`: non-PCG64 generator; unsupported Generator/BitGenerator/SeedSequence type | Inexact: unsupported RNG implementation. |
| `_trusted_stdlib_mutable_dependency_state`: ambient module/path state | Inexact: ambient interpreter state cannot be represented as callback semantics. |
| `_reject_implicit_namespace_operations`: implicit import/class-building/format operations; identity-sensitive special-method access | Inexact: bytecode uses unsupported dynamic or identity-dependent semantics. |
| `_referenced_namespace_dependencies`: direct builtins namespace; dynamic, identity-sensitive, or nondeterministic builtin | Inexact: dependency semantics cannot be statically bound. |
| `_module_attribute_dependencies`: dynamically used module without a static attribute path | Inexact: module contents cannot be projected. |
| `_builtin_callable_token`, `_static_binding_attribute_names`, `_static_nested_attribute_names`: identity-sensitive methods | Inexact: process-local identity affects behavior. |
| `_instance_state`: hidden extension-base state | Inexact: native state is unavailable. |
| `_shallow_function_token`: staticmethod/classmethod/property subclasses | Inexact: unsupported descriptor implementation. |
| `_callable_token`: partial subclass; recognized NumPy native callable; callable without inspectable state; hidden extension implementation | Inexact: callable implementation/state has no exact representation. The native introspection-code case is distinct from spoofed Python code. |
| `_canonical_exact`: identity-sensitive callable; mutable buffer; Path subclass; nested module; locale-dependent regex | Inexact: unsupported object or ambient-state semantics. |
| `_canonical_exact`: NumPy scalar/ndarray subclasses; dict, sequence, set, deque, primitive subclasses; non-dict mapping; unavailable sequence-subclass state | Inexact: unsupported container/value representation. |
| `_canonical_exact`: suspended/running generator; unsupported iterator type; object without inspectable state | Inexact: execution stack or object state is unavailable. |
| `_CanonicalTraversal`: malformed inexact or trusted-dependency memoization mode | Fatal: invalid internal traversal configuration. |
| `_trusted_annotation_integrity_snapshot`, `_trusted_function_annotation_token`: inspection, shape, slot, verification, or import-time annotation mismatch | Fatal: trusted annotation authentication failed. |
| `_expected_class_slotnames`: unauthenticated slots or non-text slot name; `_trusted_dependency_graph_snapshot`: graph budget exceeded | Fatal: authentication or traversal bounds violated. |
| `_trusted_stdlib_mutable_dependency_state`: changed builtins mapping/module, binding, or mutable dependency | Fatal: trusted dependency changed. |
| `_finalize_trusted_meep_dependency_integrity`: malformed traversal or package change during canonicalization | Fatal: failed final integrity check. |
| `_referenced_namespace_dependencies`: non-exact global/builtins dictionaries; `_module_attribute_dependencies`: static attribute resolution failed | Fatal: malformed namespace or broken declared dependency. |
| `_slot_names`: all slot/MRO/namespace/name inspection and shape failures | Fatal: class metadata cannot satisfy the slot contract. |
| `_instance_state`: dictionary/slot inspection and shape failures | Fatal: malformed or unreadable declared object state. Its contextual rethrow preserves integrity errors; unsupported-representation errors propagate with their dedicated type. |
| `_definition_annotation_token`, `_annotation_token`: annotation dictionary or key shape; `_shallow_function_token`: malformed descriptor-wrapper dictionary | Fatal: malformed function/descriptor metadata. |
| `_trusted_meep_snapshot_function_token`, `_trusted_meep_snapshot_member_token`: missing snapshot, malformed wrapper, or missing exact Python implementation | Fatal: trusted snapshot invariant violated. |
| `_namedtuple_generated_member_token`: wrapper/function shape, generated-function identity/metadata, or closure authentication | Fatal: forged or malformed generated class member. |
| `_abc_registry_token`: implementation authentication, inspection, malformed/stale/duplicate registry entries, or concurrent change | Fatal: ABC registry integrity failed. |
| `_class_token`: class metadata inspection/shape; modified stdlib/Meep class or dependency; change during traversal; required trusted stdlib projection; malformed abstract methods, ABC runtime state, or descriptor owner | Fatal: class authentication or a protected projection contract failed. |
| `_validate_guarded_simulation_projection`, `_binding_token`: all guarded-root dictionary, lookup, runtime-state, descriptor, recursion, projection, and escape failures | Fatal: guarded native-root state must remain on authenticated, sealed paths. |
| `_callable_token`: modified trusted Meep dependency; stdlib/Meep change during traversal; spoofed function code; malformed defaults/keyword defaults | Fatal: trusted implementation or function metadata invariant failed. |
| `_canonical_exact`: escaped guarded root; recycled object identity; callable dependency budget exceeded | Fatal: traversal/projection invariant or bound violated. |
| `_numpy_dtype_token`: malformed or recursive dtype; `_numpy_array_token`: unreadable view offset | Fatal: malformed known NumPy representation. |
| `_numpy_pcg64_state`, `_numpy_seed_sequence_state`, `_numpy_seed_sequence_pool`, `_numpy_pcg64_seed_sequence`: all accessor, shape, stability, or repeat-read failures | Fatal: known RNG state violates its supported contract. |
| `_numpy_rng_token`: changed imported RNG surface or failed exact Generator accessor | Fatal: trusted RNG implementation/state failure. |
| `_canonical_exact`: changed NumPy ufunc context, unreadable error context, primitive exports, unregistered/modified dispatcher or ufunc, changed scalar serializer, or exact scalar/dtype mismatch | Fatal: NumPy authentication or known-state invariant failed. |
| `_canonical_exact`: malformed/unreadable Meep dft_ldos proxy/frequencies or sourcedata manifest/proxy | Fatal: authenticated native proxy contract failed. |
| `_file_input_manifest`, `_sealed_file_input_manifest`, `_chunk_layout_input_manifest`: all path/type/hash/stability/seal/owner failures | Fatal: content-bound file input contract failed. |
| `_validated_native_chunk_layout_manifest`, `_validated_chunk_layout_manifest`: all initialization/proxy/accessor/manifest failures | Fatal: native chunk-layout integrity failed. |
| `_native_proxy_python_state`, `_native_state_manifest`, `_native_fields_state`, `_native_structure_state`: all proxy/accessor/collector/manifest/source-inventory failures | Fatal: native-state integrity failed, including an unavailable trusted collector. |
| `_simulation_workload_state`: invalid instance dictionary | Fatal: malformed root workload state. |

Registration/sealing entry-point checks and collective/preflight validation also
retain their base errors; they do not become identity fallback sites. Unexpected
Python exceptions likewise remain preflight failures.

The three v27 behavior changes remain on the inexact side: an opaque callable
has no inspectable implementation/state, a module nested in a container has no
static attribute projection, and a suspended generator has an unavailable
execution stack. Their strict calls raise `_CannotCanonicalizeExactly`; guard
tests verify identity-bound acknowledgement retries. Ordinary numeric lambdas
and the upstream `stochastic_emitter.py` `GaussianNoiseSource` remain exact;
`lambda t: np.random.randn()` degrades only its unsupported native dependencies.

## Released v1.0.x historical automatic mode

The remainder of this page documents the released v1.0.x `auto` behavior for
existing users. It is not available in v1.1.0.

The default backend remains CPU. To ask gpmeep to make its existing bounded
owner-level choice, start with the opt-in automatic backend and verify the
result for the workload:

```python
import meep as mp

mp.gpu.set_backend("auto")
sim = mp.Simulation(...)
sim.run(...)

print(mp.gpu.requested_backend)
print(mp.gpu.active_backend)
print(mp.gpu.backend_diagnostic)
```

The process-level equivalent must be set before Python starts:

```sh
MEEP_GPU_BACKEND=auto python simulation.py
```

Inspect the backend after a simulation has initialized or run. Automatic
selection is made for the fields owner using rank-local work, so the value
before simulation initialization is not a workload decision. The diagnostic
records the policy and the local-cell comparison that selected CPU or CUDA.
The exact crossover threshold is an implementation detail and may evolve; do
not copy it into application logic.

The current policy uses rank-local cell count and conservative host/device
facts. It does not know a future stop condition or timestep count, model DFT
monitor/frequency launch count, measure Python/JAX/NLopt host-side share, or
change the MPI rank/GPU layout chosen by the launcher. Those factors still
require an end-to-end CPU/CUDA comparison for important production workloads.

Use `cuda` instead of `auto` when the purpose is to qualify the CUDA path,
measure a known GPU-suitable fixed workload, or require fail-closed GPU
execution. Forced CUDA prevents silent CPU backend selection, but it is not a
performance guarantee.

## Workload classification

| Workload shape | Recommended starting backend | Reason |
|---|---|---|
| Large rank-local grid with substantial repeated FDTD work | `auto`, then verify CUDA | Enough work can amortize launch and synchronization overhead |
| Small 1D/2D grid or short run | `auto`; also time CPU if the run is short | The cell floor can catch a small grid, but automatic does not predict run length |
| Small grid with a very long run | `auto` | Timestep count alone does not make tiny per-launch work GPU-suitable |
| Many tiny DFT monitors or frequencies | `auto`, then compare CPU | Monitor-update launches can dominate, and monitor count is not an automatic-policy input |
| Multi-GPU with small rank-local subdomains | choose fewer ranks/GPUs before launch; then use `auto` or an explicit backend | The library cannot resize a running MPI/GPU layout |
| Adjoint/optimization with large FDTD phases | `auto`, profile end to end | FDTD may accelerate, while packaged MPB, JAX/NLopt, and Python control remain CPU-side and are not policy inputs |

For multi-GPU runs, use one MPI rank per selected physical or MIG GPU and
confirm distinct device identifiers in `mp.gpu.statistics()`. Adding GPUs is
useful only while the rank-local domain stays above the crossover region.

## v1.0.2 bounded crossover evidence

The v1.0.2 investigation deliberately examined only two large inversion cases
and stopped before structural kernel work. The exact v1.0.1 package was used
for the `3rd-harm-1d.py` CPU/CUDA/ablation/automatic probes and the
`parallel-wvgs-force.py` automatic probe. The latter case's CPU/forced-CUDA
context comes from the earlier implementation-equivalent M4 window. All cited
probe measurements are cold, whole-process, single samples on one host with an
RTX 3090 Ti. The new CPU lane is one process/one FDTD worker. They are
diagnostic observations, not release speed gates or universal hardware ratios.

### `3rd-harm-1d.py`

| Lane | Time | Relative to CPU | Result |
|---|---:|---:|---|
| CPU | 29.473 s | 1.000x | reference |
| forced CUDA baseline | 139.674 s | 4.739x slower | 4,591 numerical metrics pass |
| forced CUDA + DFT monitor batching | 135.161 s | 4.586x slower | 4,591 metrics pass |
| forced CUDA + field-phase batching | 122.020 s | 4.140x slower | 4,591 metrics pass |
| `auto` | 29.172 s | 0.990x of CPU sample | selected CPU; 4,591 metrics pass |

Forced DFT batching reduced DFT update-kernel launches from 4,621,848 to
1,225,490; its single sample was 4.513 seconds (3.23%) shorter. Forced
field-phase batching reduced CUDA curl calls from 7,353,045 to 2,451,085; its
sample was 17.654 seconds (12.64%) shorter, yet remained more than four times
slower than CPU. This single cold evidence is insufficient to activate either
path globally and neither sample closed the crossover. Automatic mode selected
CPU for 2,503 rank-local cells. Its runtime availability-probe,
device-enumeration, and device-selection counters were all zero, and its
whole-process sample was 110.502 seconds shorter than the independent forced-
CUDA sample; this is an observed difference, not a repeatable speedup claim.

### `parallel-wvgs-force.py`

The prior correctness run observed CPU 107.543 seconds and forced CUDA 247.051
seconds. Those figures are a single cold implementation-equivalent comparison,
not a speed gate. The exact v1.0.1 package was then probed with `auto`: it
selected CPU for 14,729 rank-local cells and completed in 108.021 seconds,
with all three gpmeep runtime availability/device-discovery counters equal to
zero. The observations were made in separate validation windows, so neither
the small CPU/auto difference nor the prior forced-CUDA gap is a paired exact-
package performance claim.

## v1.0.2 decision

The safe remedy for these two cases is the existing automatic host-floor
policy plus explicit user-facing diagnostics, not mandatory GPU execution.
v1.0.2 therefore documents this behavior and adds bounded evidence for these
two cases without changing the FDTD numerical algorithm, Python API, ABI, or
default CPU backend. Global activation of the experimental batching paths is
rejected for v1.0.2 because one bounded sample did not close the CPU/GPU gap.
CUDA Graphs, persistent kernels, deeper phase fusion, or a new dynamic
crossover model are structural v1.1.0 candidates and require a separately
approved performance matrix.

The official repeated v1 speed anchor remains the large AuNP workload, where
GPU1 and GPU2 accelerate FDTD by 9.821x and 14.959x versus CPU8 on the qualified
host. See [the performance summary](GPMEEP_PERFORMANCE.md) for its exact scope.
