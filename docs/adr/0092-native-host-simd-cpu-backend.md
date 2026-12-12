# ADR-0092: Native host SIMD CPU backend (M24–M26)

Status: Accepted
Date: 2026-12-12
Decision issue: #317
Raised by: Maintainer request (2026-12-12, during M15 gate; revised after Codex Astra architectural review)

## Context

The current design commits every CPU execution path to CubeCL's CPU runtime (`cubecl-cpu`, LLVM JIT) and forbids host-side SIMD (`docs/design.md` §2 Requirements `Backends` & `CPU performance`, Fixed decision 11; §3 deal.II table; §7 `Listing S1` tying `DeviceBuffer` and `Client` directly to `cubecl::server::Handle` and `cubecl::prelude::Client`; §8 "tetraloma writes no host-side SIMD code"; §22 "SIMD only through CubeCL `Vector<F, N>` in kernels; never intrinsics or `std::simd`").

At commit `a454690` (end of M15, with M20 in progress), anchored `#[cube]` attributes across tracked Rust sources total **168 `#[cube(launch...)]` entry points** (**284 total `#[cube]` functions**):

- **Six library source trees (162 launch entries, 274 `#[cube]` attributes):**
  - `tetraloma-device/src`: 18 launch entries (implementing 16 exported primitive operations: `fill`, `copy`, `reduce`, `segmented_reduce`, `inclusive_scan`, `exclusive_scan`, `gather`, `scatter`, `histogram`, `pack`, `unpack`, `radix_sort`, `run_length`, `unique_by_key`, plus internal helpers);
  - `tetraloma-topology/src`: 19 launch entries (keys, permutation, facet cells, renumber, entity, transpose, ownership, matching, connectivity);
  - `tetraloma/src`: 35 launch entries (`submesh/*` and `tags`; note `submesh/flags.rs` also invokes `tetraloma-geometry`'s `FacetQuadRule::gauss` and `detj_block`);
  - `tetraloma-graph/src`: 18 launch entries (`coarsen/{matching,two_hop,contract}` and `quality`, including test helper in `matching.rs`, recounted once M20 finishes);
  - `tetraloma-geometry/src`: 43 launch entries (basis evaluation, geometric factors, pull-back, sum-factorisation on quads/hexes/prisms, orientation/parity/propagation, measure, facets, equispaced, E-vector, `cell_points_factors`, plus 5 test/bench kernels);
  - `tetraloma-function/src`: 29 launch entries (`eval`, `integrate`, `eval_at`, `dof_transform`, `kernels`, `transpose`, `dofmap`, `space`, `util`, plus test helpers).
- **Examples, integration tests and standalone tools (6 launch entries, 10 `#[cube]` attributes):**
  - `tetraloma-examples/src/custom_kernel.rs` (1);
  - workspace integration tests (`tetraloma-device/tests/launch_plan.rs`, `tetraloma-testing/tests/elementwise_add.rs`, `tetraloma/tests/common/reference.rs`: 3);
  - `tools/env-check/src/kernels.rs` (2).

Experience through M0–M15 and M18–M20 exposes five concrete structural costs of relying on `cubecl-cpu` as the default CPU backend:

1. **LLVM JIT compile latency and `tracel-llvm` dependency.** Compiling `#[cube]` kernels through LLVM at test and first-use time dominates local CPU runs (~35–45 min per `scripts/test-cpu.sh` pass on the M6 Mac mini) and pulls `cubecl-cpu → cubecl-llvm → llvm-sys / pliron-llvm / tracel-llvm-bundler` (`LLVM 23.1.0`, glibc ≥ 2.34; Spack workaround on Myriad per ADR-0004) into every default build.
2. **CubeCL CPU runtime contention and threading limits.** CubeCL's single CPU server thread spins under concurrent clients (`docs/cubecl-upstream.md` C14), forcing `scripts/test-cpu.sh` to run CubeCL crates at `--test-threads=1` (ADR-0073). On macOS, each MPI rank's CubeCL CPU runtime spawns worker threads for every core with no affinity mask to cap them, restricting local Mac CPU MPI runs to 1 rank (`docs/dev-environment.md`).
3. **CPU-specific CubeCL workarounds and timing noise.** Kernels must work around CubeCL CPU literal-float folding differences across vector sizes (C16), spin-barrier hazards forcing `units_per_group = 1` in cooperative trees on CPU (C21), and bimodal interleaved timing jumps observed on Grace CPU in M15.T8 (37 of 254 records in `docs/perf/high-order.md`).
4. **GPU strategy multiplication does not serve CPUs.** Many geometry and function launch kernels exist solely for GPU strategies (`direct`, `loops`, `shared`, `cooperative`) and 6-buffer / C18 / C27 constraints that a native host SIMD path does not need.
5. **GPU kernel code is unaffected.** Adding a native host SIMD CPU backend touches zero GPU `#[cube]` kernel bodies (`cuda`, `metal`, `vulkan`, `hip`, `wgpu` keep their exact kernels, `LaunchPlan`s, layouts and GPU policies), though the host-side `Client` wrapper migrates across the workspace so callers and launchers dispatch cleanly by backend.

## Options

1. **Keep the design as written.** Retain `cubecl-cpu` as the sole CPU backend and keep writing every kernel once in `#[cube]`. Avoids a workspace-wide `Client` wrapper migration and a second CPU implementation for existing and future kernels (M16, M17, M21, M22), at the cost of continuing slow CPU test turnaround, `tracel-llvm` in default builds, C14/C16/C21 workarounds, macOS multi-rank CPU MPI oversubscription, and limited control over host SIMD and thread pools.
2. **Full native host SIMD CPU backend with in-house `core::arch` intrinsics in three milestones (M24–M26), scheduled after the M15 gate and M20, leaving GPU kernel bodies untouched (Option A).**
   - Implement a native host SIMD CPU backend using **in-house `core::arch` intrinsics quarantined in one internal module `tetraloma-device/src/simd/`** (zero external SIMD dependency — avoiding fast-moving external crates such as `pulp`, using stable Rust 1.99 `aarch64` NEON and `x86_64` AVX2+FMA / AVX-512 intrinsics with runtime feature detection) plus **`rayon`** with centralized, bounded pool ownership in `tetraloma-device`.
   - Leave all GPU `#[cube]` kernel bodies (`cuda`, `metal`, `vulkan`, `hip`, `wgpu`) completely untouched. Keep `cubecl/cpu` as an opt-in Cargo feature (`cubecl-cpu`, off by default after M26) for `custom_kernel` and CubeCL-vs-native parity/strategy testing, removing `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm` and `tracel-llvm-bundler` from the default workspace test dependency graph.
   - Deliver in **three milestones** (`M24`, `M25`, `M26`), sequenced after the M15 gate and M20 and before M16, M17, M21 and M22, with explicit authorization for larger tasks (~1.5k–3k lines along module boundaries) and explicit architectural contracts specified below.
   - **Trade-off:** higher upfront migration scope (public `Client` wrapper migration across the workspace + 3 large milestones), plus a permanent maintenance commitment: future kernel milestones (M16, M17, M21, M22) implement and verify both the GPU `#[cube]` kernel and a single native SIMD CPU path.
3. **Hot-path-only hybrid native SIMD CPU (1–2 milestones, Option B).** Keep `cubecl-cpu` as the default CPU runtime and `DeviceBuffer` storage, adding native SIMD CPU paths only for hot numerical kernels in `tetraloma-geometry` and `tetraloma-function`. Smaller initial effort, but does **not** eliminate `cubecl-cpu` LLVM JIT compile times in tests, `tracel-llvm`, C14 single-server-thread contention on cold paths, or macOS multi-rank CPU MPI oversubscription, and requires a host-slice bridge or copy into/out of CubeCL CPU buffers.

## Recommendation

**Option 2 (three milestones: M24, M25, M26, with in-house `core::arch` intrinsics in `tetraloma-device/src/simd/`, run after the M15 gate and M20).**

Writing a small, self-contained `core::arch` SIMD abstraction inside `tetraloma-device/src/simd/` (~400–600 lines covering ~20 operations across Scalar, AArch64 NEON, x86-64 AVX2+FMA and x86-64 AVX-512) avoids external SIMD crate churn while giving exact control over FMA rounding parity, `QuadField` tile widths (`1, 2, 4, 8, 16`) and zero-overhead runtime dispatch on stable Rust 1.99.

## Architecture and contracts for Option 2

The thirteen contracts below are fixed by this ADR rather than left open to milestone planning:

1. **Tetraloma-owned `Device` and `Client` API (no `Runtime` type parameter).**
   - `tetraloma-device` owns `pub struct Client` (cheaply `Clone`, backed by an `Arc`-owned enum `NativeCpu(Arc<NativeCpuContext>) | CubeCl(cubecl::prelude::Client)`) and `pub enum Device` (or constructors on `Client`/`Device`: `Client::cpu() -> Result<Self>`, `Client::cpu_with_threads(usize) -> Result<Self>`, `Client::from_cubecl(cubecl::prelude::Client) -> Self`, `client.as_cubecl() -> Option<&cubecl::prelude::Client>`, `client.is_native_cpu() -> bool`). `tetraloma` re-exports `Client` (and `Device` if introduced) at its root and in `prelude`.
   - `cubecl::Device::cpu()` remains CubeCL's own constructor (available only when `cubecl/cpu` is enabled); tetraloma's default CPU entry point is `tetraloma::Client::cpu()` (via `tetraloma-testing-base::cpu_client()` / `test_client()` in tests).
   - **Workspace migration first:** the first task of M24 migrates `DeviceGrid::client()`, all constructors, helpers, tests, examples and benchmarks to the new `tetraloma_device::Client` while delegating 100% to CubeCL, passing the existing standing matrix before native storage or execution turns on.
2. **Checked CubeCL interoperability.**
   - Raw CubeCL buffer accessors (`handle()`, `arg()`, `vector_arg(n)`) are replaced by a checked fallible CubeCL view (`DeviceBuffer::as_cubecl(&self) -> Result<CubeclBufferView<'_, T>>` exposing `handle(&self) -> &Handle`, `unsafe fn arg(&self) -> BufferArg`, `unsafe fn vector_arg(&self, n: usize) -> BufferArg`, plus raw-word/offset helpers for `pack` and `unique`), returning `DeviceError::UnsupportedBackend` on native CPU buffers.
   - A mesh/buffer created on native CPU cannot run a downstream CubeCL `#[cube]` kernel without being constructed on a CubeCL client (enabling `cubecl-cpu` does not silently convert native buffers).
   - `DeviceBuffer` provides backend-neutral `allocation_id(&self) -> AllocationId` (replacing raw CubeCL binding-key comparisons in tests) and `#[cfg(feature = "testing")]` padding-inspection helpers.
3. **Alias-safe, initialized native `DeviceBuffer` storage.**
   - Native CPU `DeviceBuffer<T>` stores an `Arc<NativeAllocation>` holding a 64-byte-aligned buffer of `padded_len` elements (`VECTOR_PAD = 16`, minimum one block for empty buffers, checked allocation size against `max_page_size`, `len` logical elements, stable `AllocationId`).
   - Because `DeviceBuffer::share()` creates multiple handles to the same writable allocation, native storage uses scoped interior synchronization (`RwLock` per allocation with deterministic lock ordering by `AllocationId` when borrowing multiple buffers; aliasing read+write of the same `AllocationId` is handled deterministically — either rejecting aliased read+write where unsupported or staging a copy for overlapping `copy`/in-place ops).
   - Native `uninit` zero-initializes the full padded allocation (including padding lanes) so constructing `&[T]`/`&mut [T]` over padded tiles is always sound; any future uninitialized optimization requires a separate measurement and encapsulated `MaybeUninit` protocol.
   - `share`, `deep_clone`, `write_host`, `to_host`, `to_host_async` and memory footprint accounting work identically on native CPU and respect `tetraloma-testing/src/io_parallel.rs`'s `2 × mesh_footprint + 256 MiB` RSS bound.
4. **Backend identity, compatibility and synchronization.**
   - Every `Client` carries an immutable backend identity independent of `DeviceClass` and injected `with_properties`. Separately constructed native clients share the host memory domain (operations execute on the caller/destination client's Rayon pool); mixing a native CPU buffer with a CubeCL buffer is rejected **before dispatch** (and before any MPI collective) with a new `DeviceError::BackendMismatch` variant, wired exhaustively into `ParallelError`, `GraphError` and `GridError` in the same task (§22).
   - `DeviceError` also gains `UnsupportedBackend(&'static str)` (wired exhaustively into the same conversion chain) for CubeCL-only operations invoked on a native client and unported native paths during M24–M25.
   - `client.sync()` is an immediate no-op on synchronous native CPU; memory-usage reporting reflects tracked native allocations.
5. **Scalar and element trait contracts.**
   - Public bounds (`CubeElement`, `Real`, `DeviceScalar`, `FieldScalar`, `ScatterNumeric`) remain unchanged; no internal SIMD trait appears in any public signature.
   - Internal native arithmetic dispatches on `f32` and `f64` directly in their respective precisions (never invoking CubeCL-only host methods and never silently widening f32 native kernels to f64; §22's host-math `widen`/`narrow` rule is amended to apply to host setup/reference math, not native numerical backend kernels). Complex fields preserve `FieldScalar::PARTS = 2`, interleaved `[re, im]` layout and fixed real-op ordering.
6. **In-house `core::arch` SIMD module (`tetraloma-device/src/simd/`).**
   - Zero external SIMD dependencies (no `pulp`, no `wide`, no nightly `std::simd`).
   - One quarantined internal module `tetraloma-device/src/simd/` (~400–600 lines) implements a safe internal `SimdArch` / `SimdVec` trait over ~20 operations (`splat`, `load`, `store`, `add`, `sub`, `mul`, `div`, `fma`, `sqrt`, `min`, `max`, `abs`, `cmp_lt`/`le`/`eq`, `select`, fixed-order horizontal reduce, bit/mask ops) with runtime ISA detection (`is_x86_feature_detected!` / `#[target_feature]`, every `unsafe` block carrying a `SAFETY` comment) for four concrete targets on stable Rust 1.99:
     - **Scalar** (1 lane f32/f64; always compiled, used for scalar invariance tests and non-NEON/x86 targets);
     - **AArch64 NEON** (4×f32 / 2×f64; covers local M6 Mac mini and Locust Grace — Neoverse-V2's SVE is 128-bit, the same width as NEON, so SVE is explicitly deferred);
     - **x86-64 AVX2 + FMA** (8×f32 / 4×f64; covers hosted CI runners);
     - **x86-64 AVX-512** (`avx512f`, `avx512bw`, `avx512dq`, `avx512vl`; 16×f32 / 8×f64; covers Kathleen and Myriad Xeon Gold).
   - **Logical tile width vs. physical ISA width:** kernels iterate over `QuadField` tiles (`1, 2, 4, 8, 16`) in steps of `min(tile, physical_lanes)` (handling smaller tiles, partial trailing tiles and register unrolling cleanly without requiring `tile >= physical_lanes`).
7. **FMA semantics and determinism contract.**
   - `fma(a, b, c)` uses hardware FMA on NEON (`vfmaq_f32`/`vfmaq_f64`), AVX2 (`_mm256_fmadd_ps`/`_mm256_fmadd_pd`), AVX-512 (`_mm512_fmadd_ps`/`_mm512_fmadd_pd`), and `f32::mul_add` / `f64::mul_add` on Scalar; `mul` and `add` are strictly separate everywhere. Identical operation order is used in scalar, vector and tail paths; no approximate reciprocals. Unit tests include adversarial cancellation (`a = 1 + 2^-23`, `b = 1 - 2^-23`, `c = -1`), signed-zero, subnormal and masked-lane cases in f32 and f64.
   - **Determinism table (preserving §8 & §16):**
     - *Lane-independent floating-point kernels* (factors, eval, integrate contraction, `eval_at`, `DofTransform`, `PullBack`): bitwise identical across Scalar vs. native SIMD, across 1 vs. 7 chunks, across runs, and across thread counts (`1, 2, 4, N`).
     - *Floating-point reductions* (`reduce`, `measure`): fixed logical leaf width and fixed pairwise merge tree independent of Rayon worker count — bitwise identical across runs and thread counts; within §16 tolerances across scalar vs. SIMD width (or bitwise if leaf width is fixed).
     - *Integer primitives, topology, scans, sorts, graph coarsening:* exact and bitwise identical across backends, widths and thread counts (preserving wrapping `lowbias32` hash arithmetic in `tetraloma-graph`).
     - *Accumulations (`FunctionAccumulate`, `Scatterer::reverse`):* parallelized over disjoint output DOFs/segments, summing contributions in exact ascending `(block, cell, slot)` / `(owner, receive)` order — bitwise identical across 1 vs. 7 chunks and thread counts.
8. **Capabilities, planning and testing hooks.**
   - Native clients synthesize valid `DeviceProperties` (honouring `with_properties`, `max_page_size`, f32+f64 support, `DeviceClass::Cpu`, physical SIMD register width, effective thread count).
   - `LaunchPlan` stays for CubeCL launches; native execution resolves an immutable `NativePlan` (logical width, ISA tier, tile, block bytes, thread count, work chunks) on the **calling thread** before Rayon dispatch (never reading caller thread-locals inside Rayon workers!), preserving all `tetraloma_device::testing` hooks (`with_properties`, `with_vector_size` including `Scalar`/`Policy`/`Widest`/`Fixed(n)`, `with_kind_vector_size`, `with_quad_tile`, `with_cpu_block_bytes`, `with_cpu_units`, `with_performance_cores`, `record_plans`, plus a backend execution counter proving native execution and zero CubeCL launches).
   - **Three test suites (preserving strategy verification without faking strategies):**
     1. Backend-independent numerical, layout and MPI acceptance tests (run on native CPU, Metal, Vulkan, CUDA);
     2. Native SIMD, FMA-parity, thread-count invariance and zero-CubeCL-launch tests;
     3. CubeCL strategy (`direct`/`shared`/`cooperative`), cooperative-tree and launch-geometry tests — retained on GPU backends (Metal, Vulkan, CUDA) and on an explicit opt-in `cubecl-cpu` CI job. On native CPU, `with_strategy` selects only native-supported strategies (`loops`, `sumfact`) and never silently fakes `Shared`/`Cooperative` while recording them.
9. **Centralized Rayon pool, `ThreadComm` and MPI `Threading::Funneled`.**
   - `tetraloma-device` exclusively owns the Rayon thread pool (`Arc`-shared bounded default process pool; explicit pools only via `Client::cpu_with_threads(n)`; higher crates never create their own Rayon pools).
   - Thread-count precedence: explicit constructor count > `TETRALOMA_CPU_THREADS` > affinity-aware default (respecting `CpuUnits::Performance` where applicable, rejecting `0` or malformed values with an error).
   - **MPI threading contract:** upgrade MPI initialization in `tetraloma-mpi-tests`, `tetraloma-examples`, `tetraloma-bench` and `docs/design.md` §7 from `Threading::Single` to **`Threading::Funneled`** (checking that the MPI library provides at least `Funneled`; falling back to 1 Rayon thread if only `Single` is provided). All MPI calls, `Rc<SimpleCommunicator>` access, `RefCell` caches and `Mesh` drops stay on the initializing rank thread. Panic hooks catch/propagate Rayon worker panics back to the rank thread and **never** call `MPI_Abort` directly from a Rayon worker thread.
   - `ThreadComm` rank threads stay outside the numerical Rayon pool (capping numerical threads per rank thread to prevent oversubscription and deadlock). `scripts/mpi-test.sh` and `scripts/run-examples.sh` forward `TETRALOMA_CPU_THREADS` and set a per-rank cap on macOS so 1–4 CPU MPI ranks run cleanly on the local Mac.
10. **Dual-mode execution closure during M24–M25.**
    - Explicit `TETRALOMA_TEST_DEVICE` selector matrix:
      - M24–M25: unset / `cpu` → CubeCL CPU (workspace default stays 100% green); `native-cpu` → native CPU closure; `cubecl-cpu` → explicit CubeCL CPU; GPU names unchanged.
      - After M26 switchover: unset / `cpu` / `native-cpu` → native CPU; `cubecl-cpu` → opt-in `cubecl-cpu` feature; GPU names unchanged.
    - Unported native paths during M24–M25 return `DeviceError::UnsupportedBackend` / `GridError::UnsupportedBackend`; implicit host-copy bridges to CubeCL are prohibited.
11. **Protected policies and native CPU benchmark protocol (M26).**
    - Explicitly authorizes M26 to update the three protected policies (`tetraloma-device/vector-policy.toml`, `tetraloma-geometry/degree-policy.toml`, `tetraloma-function/degree-policy.toml`) and their `tetraloma-bench` record tests (`perf_record`, `high_order_record`, `function_policy_record`):
      - `[Gpu]` sections stay byte-identical and continue to be verified against the committed GPU records.
      - Historical M10c/M15 CubeCL CPU records and checks are preserved as frozen records (and continue to configure the optional `cubecl-cpu` backend so native CPU and CubeCL CPU do not share conflicting policies).
      - Native CPU defines its own candidate set (`vector_size` / ISA width / `quad_tile` / block bytes / thread settings; `loops` vs. `sumfact` for geometry) measured across the 3 CPU platforms (local Mac NEON, Kathleen 1-socket AVX-512, Locust Grace NEON) with a matched contemporary CubeCL CPU comparison and cold-start / test-suite wall-time comparison in `docs/perf/vectorization.md` and `docs/perf/high-order.md`. `Interpolate` stays at `[[1, "loops"]]` until M16.
12. **Switchover gate and CI/docs closure (M26).**
    - Default switchover requires: (a) full native standing matrix + 1–4 rank local Mac CPU MPI + 2-node Kathleen MPI + Locust CUDA green; (b) `scripts/check-workspace-deps.sh` (with negative control) verifying the default workspace test dependency graph contains none of `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm` or `tracel-llvm-bundler` (while `cubecl-core`/`ir`/`macros` remain for GPU definitions); (c) a required opt-in `cubecl-cpu` CI job covering `custom_kernel` and CubeCL CPU strategy/interop tests (guaranteed execution target, never "optional"); (d) updated `scripts/test-cpu.sh`, `scripts/mpi-test.sh`, `scripts/run-examples.sh`, `scripts/check-ci-shards.sh`, book chapters (`devices.md`, `features.md`, `tutorials/kernels.md`) and `tetraloma-examples`; and (e) maintainer sign-off on the M26 CPU benchmark report before flipping the default.
13. **Process & roadmap sequencing (three milestones M24–M26).**
    - Explicitly authorizes larger tasks (~1.5k–3k lines along module boundaries) for M24–M26 as a scoped exception to `AGENTS.md`'s ~600-line guide, while keeping every task independently reviewable and cleanly gated.
    - Updates `docs/roadmap.md` dependencies so M16 (`Depends on: M15, M26`), M17 (`Depends on: M15, M26`) and M21 (`Depends on: M20, M26`) explicitly encode running after M24–M26.

## Changes if accepted

- **Design sections (`docs/design.md`):**
  - **§2 (`Requirements and decisions`):** amend `Backends`, `CPU performance` and Fixed decision 11 for the native host SIMD CPU backend (`core::arch` intrinsics quarantined in `tetraloma-device/src/simd/` + centralized `rayon` pool; `cubecl-cpu` opt-in).
  - **§3 (`Design rationale`):** update the deal.II row in "Lessons from existing libraries" to reflect one quarantined in-house SIMD module in `tetraloma-device/src/simd/` alongside CubeCL GPU codegen.
  - **§4 (`Architecture`) & §7 (`Device model and backends`):** update `Listing S1` (`Client`, `Device`, `DeviceBuffer`, `CubeclBufferView`, `AllocationId`, `DeviceError::{BackendMismatch, UnsupportedBackend}`), `Supported backends` table, `Device primitives`, and `Streams and threading` (`Threading::Funneled` + worker-safe panic handling).
  - **§8 (`Vectorization and CPU execution`):** separate CubeCL GPU vectorisation (`Vector<F, N>`, `LaunchPlan`) from native host SIMD CPU execution (`tetraloma-device/src/simd/`, FMA contract, tile-stepping, determinism table, `NativePlan`, testing hooks, and native CPU benchmark protocol).
  - **§14 (`User documentation`), §16 (`Testing and validation`) & §17 (`Development environment and test targets`):** document native CPU vs. opt-in `cubecl-cpu` and GPU backends; update test-suite split and local Mac 1–4 rank CPU MPI runs.
  - **§18 (`Workspace layout`, `Dependency rules`, `Cargo features`, `CI matrix`):** add `rayon` to `[workspace.dependencies]` (centralized in `tetraloma-device`; zero external SIMD crate); keep rule 9 intact (`tetraloma-comm`, `tetraloma-partition`, `tetraloma-element` unchanged); define `cubecl-cpu` opt-in feature and default LLVM-free workspace dependency check; add required opt-in `cubecl-cpu` CI job for `custom_kernel` and CubeCL CPU strategy/interop coverage.
  - **§19 (`Risks and mitigations`):** record two-backend maintenance risk and mitigate via shared acceptance/parity test suites.
  - **§22 (`Conventions`):** amend SIMD rule (`core::arch` intrinsics permitted exclusively inside `tetraloma-device/src/simd/` behind a safe internal trait with runtime feature detection and `SAFETY` comments; CubeCL `Vector<F, N>` for GPU kernels), amend host-math `widen`/`narrow` rule to distinguish host setup/reference math from native numerical backend kernels, and add `BackendMismatch`/`UnsupportedBackend` to the exhaustive error-conversion chain.
  - **§23 (`Protected paths`):** authorize M26's `[Cpu]` policy refresh and frozen CubeCL CPU policy checks while keeping `[Gpu]` sections byte-identical.
  - **§25 (`Glossary`) & §29 (`Grid functions and their evaluation`):** define "Native CPU backend" and clarify GPU-only vs. native CPU evaluation strategies.
- **Roadmap (`docs/roadmap.md`):**
  - Update `Depends on:` of **M16** (`M15, M26`), **M17** (`M15, M26`) and **M21** (`M20, M26`).
  - Add three new milestones after M23:
    - **`## M24: Native host CPU backend, primitives, topology, graph and MPI threading`** (`Depends on: M15, M20`; Design: 7, 8, 9, 11, 15, 18, 22, 34):
      - Workspace-wide `tetraloma_device::Client` migration (initially delegating to CubeCL), checked `CubeclBufferView` interop, alias-safe zero-initialized 64-byte-aligned native `DeviceBuffer` with `AllocationId`, `DeviceError::{BackendMismatch, UnsupportedBackend}` wired exhaustively through `GridError`, centralized bounded `Arc` Rayon pool, `tetraloma-device/src/simd/` (`Scalar`, NEON, AVX2+FMA, AVX-512) with explicit FMA unit/cancellation tests, native `DeviceProperties`/`NativePlan`/testing hooks, MPI `Threading::Funneled` + worker-safe panic handling, and native CPU implementations of all 16 `tetraloma-device` primitives, `tetraloma-parallel` scatterers, `tetraloma-topology`, `tetraloma-graph` (post-M20 coarsening & quality), and independent `tetraloma` tag operations (**excluding** boundary/facet submeshes, which need M25's native `detj_block`).
      - Acceptance: each operation-specific suite passes on `TETRALOMA_TEST_DEVICE=native-cpu` with zero CubeCL launches, exact integer/graph parity (including M20 fixtures and wrapping hashes), §16 float parity against GPU/CubeCL, bitwise determinism across 1 vs. 7 chunks and thread counts `1, 2, 4, N`, 1–4 rank local Mac CPU MPI + MPICH/Open MPI with `Threading::Funneled` and capped threads, and unchanged standing matrix on default `cubecl-cpu` and GPU backends.
      - Out of scope: `tetraloma-geometry` and `tetraloma` submeshes (M25); `tetraloma-function`, benchmarks and default CPU switchover (M26).
      - Runs: none (standard gate targets).
    - **`## M25: Native SIMD CPU geometry kernels and complete submeshes`** (`Depends on: M24`; Design: 8, 10, 15, 22, 27):
      - Native SIMD CPU implementations of every `tetraloma-geometry` operation (`EVector`, geometric factors `X`/`J`/`K`/`det J`/normals at `p = 1–8` with pyramids `p = 1–3`, `sumfact` on quads/hexes up to `p = 20` and prisms, Newton `pull_back` with frozen converged lanes and divergence handling, `basis_eval`, distributed `orient` parity/propagation, `measure`, `facets`, `equispaced_nodes`, `cell_points_factors`) and all `tetraloma` submesh operations (including `Mesh::boundary` / `Mesh::facet_submesh` / `facet_flags` using native `detj_block`), plus `tetraloma-io` distributed I/O RSS check (`read_memory` ≤ `2 × footprint + 256 MiB`).
      - Acceptance: every geometry, submesh and I/O acceptance suite passes on `TETRALOMA_TEST_DEVICE=native-cpu` in f32 and f64 with zero CubeCL launches, matching host references and GPU backends to §16 tolerances, bitwise identical across Scalar vs. native SIMD, 2 runs, 1 vs. 7 chunks and thread counts `1, 2, 4, N`, and unchanged GPU backends.
      - Out of scope: `tetraloma-function`, benchmarks and default CPU switchover (M26).
      - Runs: none (standard gate targets).
    - **`## M26: Native SIMD CPU function kernels, CPU benchmarks and default switchover`** (`Depends on: M25`; Design: 7, 8, 14, 17, 18, 22, 23, 29):
      - Native SIMD CPU implementations of every `tetraloma-function` operation (spaces, dofmaps, DG numbering, writer ranks, transpose, `FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex`, `FunctionAccumulate`, `integrate_basis`, `evaluate_at`, `evaluate_facets`, halo/zero-tail), 3-platform CPU benchmarks (local Mac NEON, Kathleen 1-socket AVX-512, Locust Grace NEON) with matched contemporary CubeCL CPU and test-suite turnaround comparisons, protected-policy regeneration (preserving frozen CubeCL CPU checks and byte-identical `[Gpu]` sections), default CPU switchover (dropping `cubecl/cpu` from default features), required opt-in `cubecl-cpu` CI job (`custom_kernel` + CubeCL CPU strategy/interop tests), and user book / example / script updates.
      - Acceptance: full M14/M15 acceptance matrix passes natively on CPU (including A1–A14, 1–4 rank local Mac CPU MPI and 2-node Kathleen MPI) with zero CubeCL launches; `scripts/check-workspace-deps.sh` (with negative control) verifies the default workspace test dependency graph contains none of `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm` or `tracel-llvm-bundler`; opt-in `cubecl-cpu` CI job passes `custom_kernel` and CubeCL strategy/interop suites; committed `docs/perf/data/m26-cpu-*.json`, updated `docs/perf/{vectorization,high-order}.md` and independent policy tests pass with byte-identical `[Gpu]` sections; full standing matrix and `scripts/check-user-docs.sh` pass.
      - Out of scope: M16 interpolation, M17 sumfact evaluation, M21–M22 device refinement/distributed levels, SVE beyond 128-bit NEON, any change to GPU kernel bodies.
      - Runs: local Mac CPU, one Kathleen socket and Locust Grace CPU for 3-platform benchmarks, plus two Kathleen nodes and Locust CUDA at the gate.
- **Process documents:**
  - `docs/adr/README.md`: add row for ADR-0092.
  - `AGENTS.md`: record the scoped task-size exception for M24–M26, and update `Checks` / `Review focus` for the quarantined `tetraloma-device/src/simd/` module and post-M26 native CPU testing.
- **Interfaces and tests:** `tetraloma_device::{Client, Device, CubeclBufferView, AllocationId, DeviceError::{BackendMismatch, UnsupportedBackend}}`, `tetraloma-device/src/simd/` FMA/cancellation/ISA unit tests, backend-neutral & native invariance tests, `Threading::Funneled` MPI tests, `check-workspace-deps.sh` LLVM-free default check, opt-in `cubecl-cpu` CI job, and M26 benchmark record checks.
- **Plans and tasks affected:** none currently open (M15 is at gate and M20 finishes before M24 starts; M16, M17, M21 and M22 are not yet planned).
- **New tasks:** planned when M24, M25 and M26 are each opened with `plan-milestone`.

## Decision

> Accept ADR 92 as recommended, 2026-12-12, said to the agent in a session.

Option 2 applies as written. The design, roadmap, `AGENTS.md` and ADR index edits are applied in this pull request.
