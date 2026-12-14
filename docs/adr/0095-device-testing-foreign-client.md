# ADR-0095: `tetraloma-device` optional `testing` dependencies and `testing::foreign_client()`

Status: Accepted
Date: 2026-12-13
Decision issue: #339
Raised by: #334 (PR #337, M20 gate finding G3)

## Context

M20 gate finding G3 (`docs/reviews/M20.md`, tracked in `#334` / PR `#337`) requires `DeviceGraph::quality` to check that `parts` lives on the same device as `graph` before launching any kernel, returning `GraphError::Server(ServerError::ForeignHandle { .. })` (agreed across `comm`) instead of panicking inside CubeCL's `expect_local`, and requires a regression test covering mixed-device rejection without skipping on any backend.

Writing that regression without violating `docs/design.md` section 18 runs into two design gaps:

1. **Single-device hosts have only one real `Client` per runtime.** A test running on CPU, Metal, Vulkan or a single CUDA GPU cannot obtain a second distinct real `Client` without enabling a second CubeCL runtime feature (forbidden outside `tetraloma-testing-base`, `tetraloma-testing`, examples, benchmarks and binaries by §18 dependency rule 4) or naming CubeCL server types outside `tetraloma-device` (forbidden by §18 dependency rule 3, which restricts runtime structs and `cubecl-runtime` to `tetraloma-device`).
2. **Implementing an isolated dummy `ComputeServer` inside `tetraloma-device::testing` needs direct optional `cubecl` sub-crate imports.** In CubeCL 0.11, the `cubecl` facade defines `pub mod device` and `pub mod environment`, which shadow `cubecl_core::device` (`DeviceService`) and `cubecl_core::environment` (`StreamId`). Defining a feature-free dummy server (`ForeignTestServer`, exposed via `tetraloma_device::testing::foreign_client()`) inside `tetraloma-device/src/testing.rs` under `testing` therefore needs optional direct dependencies on `cubecl-runtime` (already workspace-pinned and named in §18 rule 3), `cubecl-common = "=0.11.0"`, and `cubecl-environment = "=0.11.0"` — all three already pinned transitively at `0.11.0` in `Cargo.lock`, with zero runtime features enabled and zero new crates added to the dependency graph.

However:
- Section 18's crate dependency table for `tetraloma-device` does not list optional `testing`-only direct dependencies `cubecl-runtime`, `cubecl-common`, and `cubecl-environment`.
- Section 8 Listing S2 (`#[cfg(feature = "testing")] pub mod testing`) does not list `pub fn foreign_client() -> Client`.

## Options

1. **Keep the design as written.** Do not add optional `testing` dependencies to `tetraloma-device` and do not add `testing::foreign_client()` to Listing S2. Single-device hosts (CPU, Metal, Vulkan, single-GPU CUDA) cannot run an unconditional mixed-device `ForeignHandle` regression without either adding runtime features or leaking CubeCL runtime/server types outside `tetraloma-device`, leaving G3's mixed-device regression skipped or incomplete on single-device targets.
2. **Amend section 18 and section 8 Listing S2 for `tetraloma-device`'s `testing` feature (recommended).** Record `cubecl-runtime`, `cubecl-common = "=0.11.0"`, and `cubecl-environment = "=0.11.0"` as optional `testing`-only direct dependencies of `tetraloma-device` in section 18's crate table (matching §18 rules 3–4, adding no runtime features and no new transitive crates), and add `pub fn foreign_client() -> Client` to `tetraloma_device::testing` in section 8 Listing S2. Every workspace crate can then test mixed-device `ServerError::ForeignHandle` rejection unconditionally on every backend.

## Recommendation

Option 2. It keeps all CubeCL runtime/server traits quarantined inside `tetraloma-device` (§18 rule 3), adds no runtime features (§18 rule 4) and no new packages to `Cargo.lock`, and places `foreign_client()` alongside the other non-stable `#[cfg(feature = "testing")]` hooks already documented in Listing S2.

## Changes if accepted

No edits to `docs/roadmap.md`, `AGENTS.md`, or any protected path of section 23. Each edit to `docs/design.md` carries `(ADR-0095)`.

- **Design sections:**
  - **Section 8 (`docs/design.md`, Listing S2, `#[cfg(feature = "testing")] pub mod testing`):** add `pub fn foreign_client() -> Client;` (isolated dummy compute server client for mixed-device error tests).
  - **Section 18 (`docs/design.md`, crate table row `tetraloma-device`):** add `cubecl-runtime, cubecl-common, cubecl-environment (optional, feature testing, ADR-0095)` to its `Depends on` column.
- **ADR index:** add ADR-0095's row to `docs/adr/README.md`.
- **Interfaces and tests:** `tetraloma-device` (`testing` feature) implements `foreign_client()` backed by an isolated dummy server supporting `DeviceBuffer` allocation; `tetraloma-graph`'s `quality_rejects_foreign_device_parts_and_agrees` (and any future mixed-device regressions) uses it unconditionally across CPU, Metal, Vulkan and CUDA. Code and tests land in `#334` (PR `#337`).
- **Plans and tasks affected:** `#334` (M20 gate follow-up, PR `#337`).
- **New tasks:** none.

## Decision

> 1 and 2 as recommended. 3. Keep together. 4. Fix remaining non-blocking and do a 3rd review round.

2026-12-13, said to the agent in a session (item 1 accepted Option 2 / ADR-0095 above).
