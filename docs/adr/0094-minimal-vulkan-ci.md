# ADR-0094: Replace 10-job Vulkan CI matrix with a single minimum-acceptable Vulkan job

Status: Accepted
Date: 2026-12-13
Decision issue: #328
Raised by: Repeated 40-minute `ci/vulkan-other` lavapipe timeouts on `main` (run `49042443976`) and PR #326 (run `49055442322`)

## Context

Hosted CI runs software Vulkan (Mesa lavapipe via `wgpu`/SPIR-V) on 4-vCPU `ubuntu-24.04` runners. Under the current `.github/workflows/ci.yml`, Vulkan runs as a **10-job matrix** (`vulkan-1,4`, `vulkan-2`, `vulkan-3`, `vulkan-5,7,8`, `vulkan-6`, `vulkan-9`, `vulkan-10`, `vulkan-11`, `vulkan-12`, and `vulkan-other`), consuming ~150 runner-minutes per push.

As M11–M15 and M20 added crates and tests, `vulkan-other` (`cargo test --release --workspace --exclude tetraloma --features tetraloma-testing/vulkan`) crossed its 40-minute timeout on both `main` (`49042443976`) and PRs (`49055442322`, 40m 15s; latest passing `main` run `49051739327` took 36m 02s). Breakdown of `49055442322`:

- Release build: ~8m 30s.
- Pure host-only crates and `tetraloma-bench` that never invoke Vulkan (already covered by `ci/cpu`): `tetraloma-element` (4m 17s), `tetraloma-refcell` (~3m, where the 40-minute cutoff hit), `tetraloma-bench` (1m 50s), plus `tetraloma-dims`, `tetraloma-comm`, `tetraloma-partition`, `ptscotch-sys`, `parmetis-sys`, `tetraloma-mpi-tests` (~9m+ total).
- `tetraloma-function` full degree/strategy/parallel sweeps on software Vulkan: 16m 39s (5m 24s unit + 11m 15s integration).
- `tetraloma-geometry` (3m 19s) and `tetraloma-device` property tests (2m 36s).
- `tetraloma-foundation-tests` (6.5 s), `tetraloma-examples` (6.5 s), `tetraloma-graph` (7.5 s), `tetraloma-io` (1.7 s).

Meanwhile, full numerical, vector-size invariance, property-test and multi-rank `ThreadComm` coverage already runs on CPU (`ci/cpu`, debug `cpu-tetraloma-*` shards 1–12 covering `p = 1–4`), while release high-degree (`p = 5–10`) and full GPU matrices run on Metal (local Mac), CUDA (Locust), and release CPU runs (local Mac, Kathleen). Software Vulkan in hosted CI exists specifically to catch **SPIR-V / `wgpu` shader compilation, adapter binding compatibility, atomic/precision capability, and representative numerical regressions** on every push (while the stricter six-buffer library assertion `debug_assert_bindings` in `tetraloma-device/src/plan.rs` continues to be enforced by debug CI jobs `ci/cpu` and `cpu-tetraloma-*`).

## Options

1. **Keep the design and 10-job Vulkan matrix as written.** `vulkan-other` continues to flake/time out at 40 minutes on `main` and PRs, blocking merges and burning ~150 runner-minutes per push.
2. **Keep the 10-job Vulkan matrix, dropping only host-only crates and `tetraloma-bench` from `vulkan-other`.** Recovers ~12–15 minutes in `vulkan-other` (~41m → ~25m), but still runs 10 separate Vulkan jobs (~135 runner-minutes per push) and will approach the limit again as M16/M17/M21–M22 add new kernels.
3. **Replace the 10-job Vulkan matrix with a single minimum-acceptable Vulkan CI job (`scripts/ci-vulkan.sh`) (Recommended).**
   - One hosted CI `vulkan` job (`timeout-minutes: 30`, no Python `.venv` install needed) runs `scripts/ci-vulkan.sh --release` under `TETRALOMA_TEST_DEVICE=vulkan` (Mesa lavapipe).
   - Covers every GPU kernel family in ~3–4 minutes of test execution (~9–11 minutes total including build):
     1. `tetraloma-testing` (`--test integration backend::test_client_matches_requested_backend elementwise_add::elementwise_add_f32 elementwise_add::elementwise_add_f64`): SPIR-V backend guard (catches silent `wgpu<spirv>` → `wgpu<wgsl>` fallback) and M0's elementwise-add acceptance test.
     2. `tetraloma-foundation-tests` (`--test integration primitives::primitives_match_host_references_at_1e6 scatter::scatter_matches_host_reference_on_thread_ranks`): 10^6 device primitives + the fast 1–4 rank `ThreadComm` `Scatterer::{forward,reverse}` check (~6.5 s total; broader mesh/function multi-rank `ThreadComm` sweeps remain excluded on lavapipe).
     3. `tetraloma-device` (`--test integration determinism:: buffer_limits::`, plus release-only `primitives_prop::gather_out_of_range_masks_to_zero` and `primitives_prop::scatter_duplicate_is_memory_safe` under `--release`): all 12 primitive determinism checks, `max_page_size`, `UnsupportedPrecision`, and release-only out-of-range gather / duplicate-scatter safety checks.
     4. `tetraloma-graph` (`--test integration` + `--lib quality::tests::quality_empty_isolated_disconnected_and_weighted`): device coarsening (`matching`, `two_hop`, `contract`), launch plans, and host-reference-checked `quality`.
     5. `tetraloma-topology` (`--test integration`): entity creation, connectivity, and permutation info.
     6. `tetraloma-geometry` (`--test integration factors:: equispaced::`): E-vectors, geometric factors (`X`, `J`, `K`, `det J`, facet normals, `measure`), and GLL→equispaced conversion.
     7. `tetraloma-function` (`--test integration` representative dofmap/eval/eval_at/complex/facets tests + `--lib integrate::tests::integrate_basis_validation_flipped_and_multichunk`): dofmaps, folded signs, `FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex`, `evaluate_at`, `evaluate_facets`, and serial `integrate_basis` / `FunctionAccumulate` checks (strategy boundaries `Loops`/`Shared`/`Cooperative`/`Direct`, flipped 4-`MapType` adjoint identity, multi-chunk surface RT, and embedded-curve non-trivial adjoint identity against host `reference::detj`).
     8. `tetraloma` (`--test integration`): `topology_counts::`, `unit_volume::`, `submesh::ball_boundary_normals_point_outward`, `pull_back::recovers_reference_points`, `orient::outward_recovers_flipped_sphere`.
     9. `tetraloma-examples` (`--test examples`): all serial book examples including `custom_kernel` and VTK/Gmsh output.
   - `scripts/ci-vulkan.sh` verifies via `--list` minus `--ignored --list` that every individual filter matches at least one **runnable** (non-ignored) test so renamed or ignored tests fail loudly instead of silently dropping Vulkan coverage. `--list` uses the Vulkan features by default (with an explicit `--default-features` flag for hosts without the Vulkan SDK, such as macOS) and prints the matched test names.
   - `scripts/check-ci-shards.sh` updates its matrix check from 2 shard matrices (`cpu-tetraloma`, `vulkan`) to 1 (`cpu-tetraloma`), scoped directly to the `cpu-tetraloma` job without stripping an `other` entry.
   - Full GPU numerical, high-degree (`p = 5–10`), vector-size invariance and multi-rank suites remain on Metal (local Mac) and CUDA (Locust); hosted CPU suites (`cpu`, debug `cpu-tetraloma-*` shards 1–12 covering `p = 1–4`, `mpi-*`) remain unchanged alongside release CPU high-degree runs on local Mac and Kathleen; and full Vulkan workspace runs remain available manually (`TETRALOMA_TEST_DEVICE=vulkan cargo test --workspace --features tetraloma-testing/vulkan`); this qualifies `docs/design.md` §7 (`Precision policy` and `Device primitives`) and §16 for hosted software Vulkan.

## Recommendation

**Option 3** (presented to the maintainer as Option 2 in session). It eliminates the `vulkan-other` timeout permanently, cuts hosted CI Vulkan cost by >10× (10 jobs → 1 job), and still exercises every GPU kernel family on SPIR-V / Mesa lavapipe on every push with automated non-empty runnable filter verification.

## Changes if accepted

Each design edit carries the marker `(ADR-0094)`.

- **Design sections (`docs/design.md`):**
  - **Section 7, `Precision policy` and `Device primitives`:** qualify hosted software Vulkan to the representative suite `scripts/ci-vulkan.sh` while full GPU matrices run on Metal and CUDA and full Vulkan workspace runs remain available manually `(ADR-0094)`.
  - **Section 16, `Testing and validation`:** intro sentence and `Hosted CI, Linux x86-64` row note that software Vulkan runs the representative kernel-coverage suite `scripts/ci-vulkan.sh` on every push while full GPU matrices run on Metal and CUDA `(ADR-0094)`.
  - **Section 18, `CI matrix`, row `vulkan`:** single job running `scripts/ci-vulkan.sh --release` under Mesa lavapipe covering every GPU kernel family (SPIR-V backend guard and M0 elementwise add, primitives including release-only gather/scatter safety checks, foundation 1–4 rank `ThreadComm` scatterer, topology, geometry, graph coarsening and host-checked quality, function evaluation/integration, mesh/submesh/pull-back/orient, and serial examples) without host-only crates, proptests, broader mesh/function multi-rank `ThreadComm` sweeps, or full degree sweeps; full GPU matrices run on Metal and CUDA `(ADR-0094)`.
- **ADRs:**
  - `docs/adr/README.md`: add ADR-0094 row.
- **Process documents and scripts:**
  - `scripts/ci-vulkan.sh`: single minimum-acceptable Vulkan CI runner with `--list` and per-filter non-empty checks.
  - `scripts/check-ci-shards.sh`: expect 1 shard matrix in `.github/workflows/ci.yml` (`cpu-tetraloma`).
  - `.github/workflows/ci.yml`: replace 10-job `vulkan` matrix with 1 `vulkan` job running `scripts/ci-vulkan.sh --release` (no Python `.venv` setup), and add `scripts/ci-vulkan.sh` to `shellcheck`.
  - `docs/dev-environment.md`: update `Hosted CI` table, `Test commands`, and `Change history`.
- **Interfaces and tests:** no library API, kernel, tolerance, or test-assertion changes.
- **Plans and tasks affected:** none (future kernel milestones extend `scripts/ci-vulkan.sh` when adding new GPU kernel crates/families).
- **New tasks:** none (implemented directly in this ADR pull request).

## Decision

> implement option 2, 2026-12-13, said to the agent in a session.

Option 3 above (presented as Option 2 in session) applies as written.
