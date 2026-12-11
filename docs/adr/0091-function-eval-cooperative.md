# ADR-0091: Cooperative strategy for `FunctionEval` and `FunctionEvalComplex`

Status: Accepted
Date: 2026-12-11
Decision issue: #308
Raised by: M15.T6b (#259, PR #307 Round 1 review finding R1-F1)

## Context

`docs/design.md` section 29 ("Behaviour and invariants", Strategies bullet, line 3044) currently describes the `cooperative` strategy for `FunctionEval` and `FunctionEvalComplex` as:

> - **cooperative:** a group of units per cell, planned by `LaunchPlan::per_group`, with the cell's coefficients in shared memory and one unit per point and component;

However, `docs/plans/M15.md` (T0a hidden item `tetraloma_geometry::coop` and T6b, lines 63 and 376) specified the fixed-leaf pairwise reduction scheme already used by `tetraloma-geometry` (section 10; ADR-0042):

> fixed-leaf pairwise reduction over basis functions `0..dim` (forward) or quadrature points `0..num_points` (transpose) via `tetraloma_geometry::coop::{fits, plan, position, unit_tree, unit_partial, group_sum}` (`1` unit per group on `Cpu` to avoid C21 spin barriers; up to `min(MAX_LEAVES, terms)` units per group on `Gpu`; falls back to `loops` if shared memory cannot hold one component per unit).

Neither ADR-0071 nor ADR-0087 amended section 29 line 3044, so the plan and PR #307 conflict with the design's literal wording.

Evidence that section 29's literal wording does not fit `FunctionEval` / `FunctionEvalComplex` across the verified range (`p = 1..=8`, real and complex, arbitrary `block_shape`, vectorized over `Vector<F, N>` cells):

1. **Shared-memory capacity at high degree and vector width `N > 1`:** `FunctionEval` and `FunctionEvalComplex` vectorise over `N` cells per lane (`Vector<F, N>`, `N` up to `16` on CPU and `4` on GPU). Staging one cell vector's E-vector coefficients in shared memory requires `dim · block_size · PARTS · N · sizeof(F)` bytes per group (and `g.slots` groups per cube). On `Hexahedron` `N1curl` at `p = 8` (`dim = 1944`), a single complex `f64` cell needs `1944 · 2 · 8 = 31,104` bytes; at `N = 4` (`Vector<f64, 4>`) a single group needs `124,416` bytes, exceeding typical GPU shared-memory limits (`32–48 KiB`). Even scalar `Lagrange` `p = 8` on `Hexahedron` (`dim = 729`) needs `46,656` bytes per group in complex `f64` at `N = 4`, causing `cooperative` to fall back to `loops` precisely at the high degrees where cooperative execution is meant to help (and where A13 checks `cooperative` up to `p = 8`).
2. **Vector-size invariance and CPU C21:** A one-unit-per-`(point, component)` layout either abandons cell-lane vectorisation (`N = 1` only, conflicting with section 8's vector-generic candidate kernels and A12's `Scalar` vs `Widest` check) or multiplies shared-memory footprint by `N`, making `fits` depend on `N` (so `Scalar` could run `cooperative` while `Widest` falls back to `loops`, breaking A12's requirement that `cooperative` runs at both `Scalar` and `Widest`). On `Cpu`, a multi-unit group per cell hits CubeCL's C21 `sync_cube` spin-barrier overhead; `tetraloma_geometry::coop` avoids C21 by planning `1` unit per group on `Cpu` with zero shared memory while preserving the exact same fixed-leaf tree across `units_per_group ∈ {1, 2, 4, 8, ...}` and vector sizes `1..widest`.
3. **Reuse of `tetraloma_geometry::coop`:** M15.T0a already exposed `tetraloma_geometry::coop` as a permanent `#[doc(hidden)] pub` helper specifically so `tetraloma-function` shares `tetraloma-geometry`'s exact cooperative reduction tree (`MAX_LEAVES = 32`, multi-round `group_sum` when shared memory holds fewer than `comps` components per cube unit, `fits` independent of `dim` and `num_points`). PR #307 implemented this scheme and passed all 54 unit tests, 33 integration tests (including A11, A12 and A13 up to `p = 8`) and 50 doctests on local Mac CPU, Metal and Locust H100 CUDA (`f32` and `f64`).

## Options

1. **Keep the design as written (`docs/design.md:3044`).**
   - Rework both `function_eval_cooperative_kernel` and `function_integrate_cooperative_kernel` in PR #307 (and amend `docs/plans/M15.md` T6b and A13) to stage each cell vector's coefficients (or values, for transpose) in shared memory and assign one unit per `(point, component)` (or `(dof, component)`).
   - **Consequences:**
     - Shared-memory requirement grows as `O(dim · block_size · PARTS · N · sizeof(F))` per group, failing to fit GPU shared memory at high degree (`p = 6..8` 3D cells, especially complex `f64` and `N > 1`) and forcing fallback to `loops` on the exact high-degree cases `cooperative` targets.
     - Either breaks vector-size invariance of strategy applicability (A12) or requires sizing `fits` at `max_vector_size`, shrinking the usable degree range further.
     - Leaves `tetraloma_geometry::coop` (exposed in M15.T0a) unused by `tetraloma-function` and introduces a separate cooperative design from `tetraloma-geometry` (ADR-0042).
     - Preserves linear `loops` summation order (bitwise equal to `loops` on CPU).

2. **Amend section 29's `cooperative` bullet to use the ADR-0042 / section 10 fixed-leaf pairwise reduction tree (`tetraloma_geometry::coop`) for both forward and transpose `FunctionEval`/`FunctionEvalComplex` (recommended).**
   - Forward evaluation reduces over basis functions `0..dim` (`comps ∈ {1, TD, 3}` reference components per `(q, w)`); transpose evaluation (`integrate_basis`) reduces over quadrature points `0..num_points` (`comps = 1` per `(k, w)`).
   - Uses `LaunchPlan::per_group` via `tetraloma_geometry::coop::plan` (`1` unit per group on `Cpu` to avoid C21 spin barriers; up to `min(MAX_LEAVES, terms)` units per group on `Gpu`; falls back to `loops` only when shared memory cannot hold one component per cube unit, independent of `dim`, `num_points`, `block_size` and `PARTS`).
   - **Consequences:**
     - Fits shared memory for every cell type, degree `p = 1..=8`, `block_shape`, real/complex and vector size `1..widest` on every GPU target.
     - Bitwise deterministic across vector sizes `1..widest`, chunk counts (`1` vs `7`, A12), real vs complex (A11), and `units_per_group` (`1, 2, 4, 8, ...`).
     - Summation order differs from `loops` (pairwise leaf tree vs linear `0..terms`), so `cooperative` agrees with `loops` to section 16 tolerances rather than bitwise (already what A13 requires).
     - Trade-off noted in PR #307 Round 1 review (`R1-F8`): transpose `cooperative` recomputes per-point geometric push-forwards once per `(k, w)` while sharing the `FunctionEval`/`FunctionEvalComplex` policy family with forward `evaluate` (which T7a/T8 benchmarks); if `cooperative` wins in T8 on high-degree 3D cells, a follow-up can measure transpose `integrate_basis` separately or restrict transpose `cooperative` if needed.

## Recommendation

Option 2. It unifies `tetraloma-function` with `tetraloma-geometry`'s proven ADR-0042 cooperative architecture, fits GPU shared memory across the full verified degree range `p = 1..=8` (real and complex, arbitrary `block_shape` and vector size), avoids CPU C21 spin barriers, and satisfies A11–A13 without dropping vectorisation.

## Changes if accepted

- **Design sections:** `docs/design.md` section 29 ("Behaviour and invariants", Strategies → `cooperative` bullet, line 3044): replace the cell-coefficient-staging description with the ADR-0042 / section 10 fixed-leaf pairwise reduction over basis functions `0..dim` (forward) and quadrature points `0..num_points` (transpose) via `LaunchPlan::per_group` and `tetraloma_geometry::coop` (`1` unit per group on `Cpu`; up to `min(MAX_LEAVES, terms)` on `Gpu`; falls back to `loops` if shared memory cannot hold one component per cube unit), marked `(ADR-0091)`.
- **Process documents:** `docs/adr/README.md`, add the row for ADR-0091.
- **Interfaces and tests:** no public interface changes; PR #307 (M15.T6b) remains aligned with `docs/plans/M15.md` T6b and A11–A13 (and applies Round 1 fixes R1-F2 through R1-F5).
- **Plans and tasks affected:** none (if Option 2 is accepted, `docs/plans/M15.md` T6b already matches; if Option 1 is chosen, `docs/plans/M15.md` T0a/T6b/A13 and PR #307 are updated instead).
- **New tasks:** none.

## Decision

> accept adr 91 as recommended. merge 309 when ci is green, 2026-12-11, said to the agent in a session.

Option 2 (the recommendation) applies as written. The design and ADR index edits are applied in this pull request.
