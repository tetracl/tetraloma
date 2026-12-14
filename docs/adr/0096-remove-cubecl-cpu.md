# ADR-0096: Remove CubeCL CPU backend at the end of M26

Status: Accepted
Date: 2026-12-14
Decision issue: #343
Raised by: Maintainer request during M24 planning (PR #342)

## Context

ADR-0092 introduces tetraloma's built-in native host SIMD CPU backend over three milestones (`M24`–`M26`), switching the default CPU backend from CubeCL's CPU runtime (`cubecl-cpu`) to native host SIMD in M26 while leaving GPU `#[cube]` kernels (`cuda`, `metal`, `vulkan`, `hip`, `wgpu`) untouched.

As written, ADR-0092 contracts 10–12 (and the corresponding passages of `docs/design.md` §§2, 7, 8, 16, 18, 22, 23, 25, 29 and `docs/roadmap.md` M26) permanently retain CubeCL's CPU runtime behind an opt-in Cargo feature (`cubecl-cpu`) after M26:

1. **Permanent `cubecl-cpu` feature and CI job:** `tetraloma-testing-base`, `tetraloma-testing`, `tetraloma-examples` and `tetraloma-bench` keep an opt-in `cubecl-cpu` feature forwarding `cubecl/cpu`, and hosted CI runs a required `cubecl-cpu` job on every push for `tetraloma-examples` `custom_kernel` and CubeCL CPU strategy/interop tests.
2. **Permanent dual CPU policy & runtime workarounds:** M10c/M15 CubeCL CPU policy records stay frozen as live configuration for `cubecl-cpu` alongside the new native `[Cpu]` policy sets, and CubeCL CPU-specific runtime workarounds remain in the codebase (`scripts/test-cpu.sh` CubeCL-crate `--test-threads=1` throttling for C14, `tetraloma-parallel/src/scatterer.rs` C24 `sync()` spins, `LaunchPlan` CubeCL CPU block/unit planning, C21 `units_per_group = 1` CPU guards, `TestBackend::CubeclCpu` and `cubecl_cpu_client()`).
3. **Permanent `cubecl-llvm` / `tracel-llvm-bundler` surface in workspace manifests:** Even though default builds drop `cubecl/cpu`, keeping the `cubecl-cpu` feature on four workspace crates keeps `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm` and `tracel-llvm-bundler` in `Cargo.lock` and forces every future kernel milestone (M16, M17, M21, M22) and CI run to maintain compatibility with a third execution path (native CPU + GPU CubeCL + CubeCL CPU).

Meanwhile, every GPU-only CubeCL path — GPU `#[cube]` kernels, CubeCL strategies (`direct`, `shared`, `cooperative`), `taint_buffer`, and `tetraloma-examples`'s `custom_kernel` — is already exercised on real GPU/SPIR-V backends: hosted CI's `vulkan` job (`scripts/ci-vulkan.sh --release`, ADR-0094), Metal on the local Mac, and CUDA on Locust.

During M24, M25, and the first part of M26 (up through the 3-platform native-vs-CubeCL CPU comparison benchmarks), CubeCL CPU is still required as the fallback for unported crates (`tetraloma-geometry`, `submesh/*`, `tetraloma-function`) and for the matched contemporary M26 benchmark comparison. Once M26 completes native coverage, records the comparison benchmarks, and receives maintainer sign-off, retaining CubeCL CPU permanently adds maintenance cost without a user need.

## Options

1. **Keep the design as written (ADR-0092).** Retain `cubecl-cpu` permanently as an opt-in Cargo feature across `tetraloma-testing-base`, `tetraloma-testing`, `tetraloma-examples` and `tetraloma-bench`, keep the required `cubecl-cpu` CI job, keep frozen CubeCL CPU policy checks, and continue maintaining CubeCL CPU runtime workarounds (C14/C21/C24) indefinitely. Preserves running `custom_kernel` and CubeCL-only strategy tests on a CPU without a GPU, at the cost of permanently carrying `cubecl-cpu`/`tracel-llvm` in workspace manifests, `Cargo.lock` and CI.
2. **Completely remove CubeCL CPU code at the end of M26, after M26 native-vs-CubeCL CPU benchmarks and default switchover (Recommended).**
   - Keep `cubecl/cpu` as the default CPU backend during M24–M25 and through M26's matched contemporary native-vs-CubeCL CPU comparison benchmarks (`docs/perf/data/m26-cpu-*.json`).
   - After maintainer sign-off on the M26 benchmark report and native switchover, completely remove CubeCL CPU from the workspace in the final switchover/cleanup task(s) of M26:
     - Remove `cpu` / `cubecl-cpu` runtime features forwarding `cubecl/cpu` from `tetraloma-testing-base`, `tetraloma-testing`, `tetraloma-examples` and `tetraloma-bench` (leaving only built-in native CPU plus GPU CubeCL features `cuda`, `hip`, `vulkan`, `metal`, `metal-native`, `wgpu`).
     - Remove CubeCL CPU-only code paths and workarounds: `TestBackend::CubeclCpu`, `cubecl_cpu_client()`, `tetraloma-parallel/src/scatterer.rs`'s CubeCL-CPU C24 `sync()` spins, `LaunchPlan`'s CubeCL-CPU-only `cpu_block_bytes`/`cpu_units` execution path (keeping `VectorPolicy`'s `[Cpu]` fields for `NativePlan`), C14 `--test-threads=1` CubeCL-CPU throttling in `scripts/test-cpu.sh`, and C21 CubeCL-CPU `units_per_group = 1` guards.
     - Preserve the committed historical M10c/M15/M26 benchmark JSON records and reports under `docs/perf/` as archival evidence, without maintaining live CubeCL CPU runtime configuration or a `cubecl-cpu` CI job.
     - Tighten `scripts/check-workspace-deps.sh` (with negative control) to verify that **the entire workspace dependency graph** (including `--all-features`, not only default features) contains none of `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm` or `tracel-llvm-bundler` (while `cubecl-core`/`ir`/`macros` remain for GPU backends).
     - `tetraloma-examples`'s `custom_kernel` and CubeCL-only GPU strategy/interop tests (`direct`/`shared`/`cooperative`, `taint_buffer`) become GPU-only and continue running on Vulkan (`scripts/ci-vulkan.sh` in hosted CI on every push), Metal (local Mac), and CUDA (Locust).
     - All GPU `#[cube]` kernels (`cuda`, `metal`, `vulkan`, `hip`, `wgpu`) remain completely untouched.
3. **Remove CubeCL CPU in a separate milestone M27 immediately after M26.** Same end state as Option 2, but splits removal out of M26 into an extra milestone and gate review, prolonging dual-CPU maintenance across two gates.

## Recommendation

**Option 2.** It delivers the full benefits of the native host SIMD CPU backend — completely eliminating `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm`, `tracel-llvm-bundler`, CubeCL CPU workarounds (C14/C21/C24), and a redundant third backend CI job — while still preserving CubeCL CPU during M24–M25 and through M26's matched native-vs-CubeCL CPU benchmark comparison, and keeping `custom_kernel` and CubeCL GPU strategy coverage green on Vulkan CI, Metal, and CUDA.

## Changes if accepted

Each edit to `docs/design.md` and `docs/roadmap.md` carries `(ADR-0096)`.

- **Design sections (`docs/design.md`):**
  - **§1 (`Summary`) & §2 (`Requirements and decisions`: `Backends`, `CPU performance`, `Development and test targets`, Fixed decision 11):** replace "keeping `cubecl-cpu` opt-in behind a Cargo feature" and "frozen for optional `cubecl-cpu`" with complete removal of the CubeCL CPU runtime at the end of M26 after the M26 comparison benchmarks and native switchover; note that CubeCL serves GPU backends only from M26 onwards.
  - **§7 (`Supported backends` table):** mark CubeCL CPU runtime as transitional through M25 and M26's comparison benchmarks, removed at the end of M26 (no opt-in `cubecl-cpu` feature or CI job after M26).
  - **§8 (`Vectorization and CPU execution`):** state that M26 refreshes `[Cpu]` policy entries for the native CPU backend, keeps historical CubeCL CPU JSON/markdown records as archival evidence under `docs/perf/`, and removes the CubeCL CPU runtime and its runtime policy hooks at the end of M26.
  - **§16 (`Testing and validation`):** update the three-suite split so Suite 3 (CubeCL GPU strategy `direct`/`shared`/`cooperative`, `taint_buffer`, `custom_kernel` and GPU launch-geometry tests) runs on GPU backends (hosted CI software Vulkan `scripts/ci-vulkan.sh`, local Mac Metal, Locust CUDA) rather than an opt-in `cubecl-cpu` CI job.
  - **§18 (`Dependency rules`, `Cargo features`, `CI matrix`):** drop the opt-in `cubecl-cpu` runtime feature and the `cubecl-cpu` CI job; extend `scripts/check-workspace-deps.sh`'s M26 check to forbid `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm` and `tracel-llvm-bundler` across the workspace (including `--all-features`) once CubeCL CPU is removed; clarify that `custom_kernel` and CubeCL strategy/interop tests run on Vulkan (`ci.yml` `vulkan` job), Metal and CUDA.
  - **§22 (`Conventions`) & §23 (`Protected paths`) & §25 (`Glossary`) & §29 (`Grid functions and their evaluation`):** remove references to optional `cubecl-cpu` after M26 and record archival status of historical CubeCL CPU records.
- **Roadmap (`docs/roadmap.md`):**
  - **M26 (`Native SIMD CPU function kernels, CPU benchmarks and default switchover`):**
    - Update bullet 3: historical CubeCL CPU benchmark records remain archived under `docs/perf/` while live `[Cpu]` policy entries govern native CPU and `[Gpu]` sections stay byte-identical (dropping live frozen CubeCL CPU runtime checks).
    - Update bullet 4: after maintainer sign-off on the benchmark report, default `Client::cpu()` switches to the native SIMD backend, CubeCL CPU runtime features/code paths/workarounds (`cubecl/cpu`, `TestBackend::CubeclCpu`, `cubecl_cpu_client()`, C14/C21/C24 CubeCL-CPU workarounds) are completely removed from the workspace, and `scripts/check-workspace-deps.sh` (with negative control) verifies the workspace dependency graph (including `--all-features`) contains none of `cubecl-cpu`, `cubecl-llvm`, `llvm-sys`, `pliron-llvm` or `tracel-llvm-bundler`.
    - Update bullet 5: replace the opt-in `cubecl-cpu` CI job requirement with verifying that `tetraloma-examples` `custom_kernel` and CubeCL GPU strategy/interop suites pass on GPU backends (hosted CI `vulkan` via `scripts/ci-vulkan.sh`, local Mac Metal, Locust CUDA) alongside default CI (`cpu`, `vulkan`, `mpi-mpich`, `mpi-openmpi`, `docs`), `scripts/check-user-docs.sh`, local Mac CPU/Metal/MPI (1–4 ranks), two-node Kathleen MPI, and Locust CUDA.
- **ADR index:** add `ADR-0096` to `docs/adr/README.md`.
- **Process documents:** update `AGENTS.md` line 5 ("CUDA, Vulkan, Metal and the CPU backend", noting CubeCL CPU removal at the end of M26) if needed; no change to `Checks` until M26 removes `cubecl/cpu`.
- **Plans and tasks affected:**
  - `docs/plans/M24.md` (PR #342): update the "Left out" note to reflect that M26 removes CubeCL CPU completely after its comparison benchmarks and switchover (and note that `TestBackend::CubeclCpu` and `cubecl_cpu_client()` added in M24 T0b are transitional for M24–M26 parity/benchmarking). No M24 task changes are needed.
  - `M26` (not yet planned): includes the CubeCL CPU removal task(s) after benchmark sign-off.
- **New tasks:** planned when M26 is opened with `plan-milestone`.

## Decision

> accept adr 96 with recommended option 2, 2026-12-14, said to the agent in a session.

Option 2 applies as written. The design, roadmap and ADR index edits are applied in this pull request; `docs/plans/M24.md` (PR #342) is updated accordingly.
