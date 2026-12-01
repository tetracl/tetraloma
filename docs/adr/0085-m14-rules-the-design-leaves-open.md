# ADR-0085: M14, rules the design leaves open: Listing F1/F2 contracts, `KernelKind` policy parsing, facade re-exports and M13 gate follow-ups

Status: Accepted
Date: 2026-12-01
Decision issue: #204
Raised by: the plan of M14 (`docs/plans/M14.md`) and M13 gate findings G7, G9, G13, G14 and G15 (`docs/reviews/M13.md`)

## Context

Planning M14 (`docs/roadmap.md`, "M14: Function spaces and dofmaps") found four areas where `docs/design.md` leaves contracts open, interacts with a protected path, or carries deferred text fixes from the M13 gate (`docs/reviews/M13.md`).

### 1. M14/M15 boundary on Listing F2 (section 29)

- `docs/roadmap.md` gives M14 `Design: 28, 29` and `Out of scope: evaluation (M15); DOF reordering; product spaces; constraints.`
- M14's acceptance criteria exercise `GridFunction` (`zeros`, `from_coefficients`, `space`, `coefficients`, `coefficients_mut`, `update_ghosts`, `accumulate_ghosts`, A13), the re-export of `FieldScalar` from `tetraloma-device`, and the `FunctionGather` and `FunctionAccumulate` kernels (A10, A11).
- The remaining items of Listing F2 — `Op`, `FunctionFields`, `GridFunctionRef`, `Source`, `GridFunction::evaluate`, `GridFunction::evaluate_at` and `FunctionSpace::integrate_basis` — are consumed and tested only from M15 (`Evaluation of grid functions`, including M15 A7 for `GridFunctionRef::geometry`). Adding them in M14 would either leave unused, partially tested public items on `main` or pull M15 design surface forward.

### 2. Adding the six ADR-0071 `KernelKind` variants without editing `tetraloma-device/vector-policy.toml` (sections 8 and 23)

- Listing S2 (ADR-0071) adds `FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex`, `FunctionAccumulate` and `Interpolate` to `tetraloma_device::KernelKind`. M14 implements the `FunctionGather` and `FunctionAccumulate` kernels (both on section 8's candidate list, requiring vector-size invariance tests).
- In the code today (`tetraloma-device/src/policy.rs`), `KernelKind` still has only the 13 M10c variants, and `VectorPolicy::parse` loops over `KernelKind::ALL` requiring a row in `tetraloma-device/vector-policy.toml` for every variant.
- `tetraloma-device/vector-policy.toml` is a **protected path** (section 23 row 1: "entries change only with benchmark records in `docs/perf/`"), and `tetraloma-bench/tests/perf_record.rs:1400` asserts byte-for-byte equality with `decide_vector(&data, GenericRule::M10c).to_toml()`. No benchmark records exist for the six function families yet (`tetraloma-function`'s degree-policy benchmarks run in M15, and vector-policy entries only change with benchmark data).
- Listing S2's own doc comment already states for `VectorPolicy::vector_size`: *"Preferred vector size for one kernel family and scalar size; 1 until benchmarked."* And `VectorPolicy::vector_size`, `cpu_block_bytes` and `cpu_units` already default missing entries to `1`, `16 KiB` (`DEFAULT_CPU_BLOCK_BYTES`) and `CpuUnits::All`.

### 3. Edge-case contracts of Listing F1, A10/A11 and §22 uploads (sections 7, 22, 28 and 29)

Six implementation details of sections 28 and 29 are underspecified in the design text:

- **`ElementFamily::dof_dimensions` and `Mesh::create_entities_for`:** `Topology::create_entities(dim)` returns `Err(EntitiesNotCreated(dim))` for `dim >= TD::N` (cells stay in `cell_blocks()`, never `entity_blocks()`), and `entities[0]` is `None` until `create_entities(0)` is called whereas vertices already exist on every `DeviceGrid` via `vertex_index_map()` and `CellBlock::vertices`. Section 28 says "`create_entities_for` creates exactly the dimensions `dof_dimensions` lists" and M14 A7 requires that no entity dimension outside `dof_dimensions` exists afterwards. Without fixing `dof_dimensions` to intermediate entity dimensions `1 <= d < tdim(cell)`, continuous P1 Lagrange would either require a redundant `create_entities(0)` allocation or fail on a fresh mesh. Moreover, `dof_dimensions` returns `Vec<usize>` (not `Result`), so its behaviour on unsupported cells and `create_entities_for`'s validation order must be stated.
- **`ElementFamily::map` and `block_shape` validation:** Listing F1 states "`map` overrides the family's map type: `None` for its own, `Some(MapType::L2Piola)` for discontinuous Lagrange only", and section 28's Limits state "block shapes of rank 0, 1 or 2 with extents 1–3", without specifying the error variant for other `Some(m)` overrides (such as `Some(CovariantPiola)` on `Lagrange` or `Some(L2Piola)` on `N1curl`) or invalid `block_shape`s.
- **`FunctionSpace::num_global_dofs` vs `block_size`:** Listing F1 notes `index_map()` has "(one entry per DOF, not per block component)" and immediately follows with `num_global_dofs(&self) -> u64`. Confirming `num_global_dofs() == index_map().size_global() as u64` (unblocked DOF count, matching M14 A2's bijection onto `[0, N)` and L-vector length `index_map().num_local() * block_size() * T::PARTS`) removes any ambiguity between blocked and unblocked counts in A1.
- **`DofMap::signs` and `DofMap::writers` bitset layout, host-decided `signs`, per-sub-entity folding on `Dense` elements, and owned-first writer tie-breaking:**
  - Both `signs: Option<DeviceStrided<u32>>` and `writers: DeviceStrided<u32>` are `pub` fields of `DofMap`, so their exact packing (`stride = element.dim().div_ceil(32)`, bit `k % 32` of word `c * stride + k / 32`, unused high bits `0`) is part of the public interface.
  - Section 22's host↔device copy list allows no device→host readback of a "any sign negative?" flag during `FunctionSpace::new`; therefore `signs` being `None` vs `Some` must be decided on the host from continuity and the element's `BaseTransformation`s (`None` for `Discontinuous`, `geometry`, or elements whose `SignedPermutation` base transformations have no `negate == true`, such as all Lagrange elements; `Some` otherwise).
  - Discontinuous spaces have no shared DOFs across cells and therefore apply no DOF transformations (`signs = None` and `dense_transforms = false`, even for discontinuous tetrahedral `N1curl` and `RaviartThomas` at `p >= 2`, which use the reference basis on each cell).
  - For continuous tetrahedral `N1curl` and `RaviartThomas` at `p >= 2` (`TransformationKind::Dense`), edges have `BaseTransformation::SignedPermutation` while triangular faces have `BaseTransformation::Dense` (section 26). Folding signed-permutation sub-entities (edges) into `dofs`/`signs` while leaving only `Dense` sub-entities (triangular faces) in canonical entity order with `dense_transforms = true` keeps edge agreement directly in `dofs`/`signs` (M14 A5) and lets M15's `DofTransform` kernel act strictly on dense face blocks.
  - For writer bits on mixed meshes with ghosts, a ghost cell in an earlier cell block can have a smaller flat cell index than an owned cell in a later block; ordering candidates by `(is_ghost, block_idx, local_cell_idx, slot)` and flagging only owned DOFs (`0..index_map.num_owned()`) guarantees every owned DOF has exactly one writer slot on an owned cell of its owning rank (M14 A9).
- **`FunctionSpace::geometry` on mixed-degree or empty meshes:** `FunctionSpace` stores one `ElementFamily` and section 28's Out of scope excludes degrees varying per cell, so `FunctionSpace::geometry` needs a clear rule when geometry blocks differ in `(degree, family)` (`GridError::SpaceMismatch`) or when a submesh has zero cell blocks.
- **Internal gather/accumulate entry points for A10/A11 and §22 upload list:** Listing F1/F2 expose no public `gather` or `accumulate` methods (users call `evaluate` and `integrate_basis` in M15). Keeping `gather_to_evector` and `accumulate_from_evector` `pub(crate)` in `tetraloma-function` with A10, A11 and vector-size invariance tests in `tetraloma-function` (`--lib`) avoids adding unrequested public API. Building a continuous `DofMap` on the device also uploads small per-block host tables (local sub-entity DOF slots, entity-to-DOF offsets and pre-composed signed-permutation tables), which should be listed in section 22 alongside element table uploads.

### 4. Facade re-exports and M13 gate follow-ups G7, G9, G13, G14 and G15 (sections 10, 18 and 27)

M13's gate triage (`docs/reviews/M13.md`) deferred five findings to M14's plan and ADR:

- **M13 G13 (facade dependencies and re-exports, section 18):** `tetraloma` re-exports `PointSet` (whose `tabulate_element` takes `tetraloma_element::Element`) and adds `Mesh::create_entities_for(&mut self, family: &ElementFamily, continuity: Continuity)`, so `tetraloma` now depends on `tetraloma-element` and `tetraloma-function` and re-exports their public types plus `FieldScalar` (and the common subset in `tetraloma::prelude`).
- **M13 G14 (section 18, row `tetraloma`):** `tetraloma::prelude` re-exports `PointSet` and `FacetPointSet` alongside `QuadRule`, `FacetQuadRule`, `QuadratureType` and `CellPoints`.
- **M13 G7 (section 10, line 1318):** `FacetQuadRule::new(Prism, _, Symmetric)` rejects quadrilateral facets with `UnsupportedQuadratureType`; prism facet tensor factors are attached under `Default` and `Gauss`, not `Symmetric`.
- **M13 G9 (section 27, "Interior facets"):** Under `FacetQuadRule::gauss`/`for_grid` at degree ≥ 2 and `Default` at degrees 31–60, triangular facets use collapsed Duffy Gauss rules, which are invariant only under A.6 bits `0` and `0b101` (`rule_permutation` returns `UnsymmetricRule` for the other 4 orientations).
- **M13 G15 (section 27, Listing Q1):** `PointSet::tabulate_element` caches per `(ElementKey, nderivs)` rather than per `ElementKey` alone.

### The maintainer's answers so far

Said to the agent in a session on 2026-12-01, on M14 planning questions Q1–Q4:

- Q1 (Listing F2 boundary): `"(Recommended) Defer Op, FunctionFields, GridFunctionRef, Source, evaluate, evaluate_at and integrate_basis to M15; implement GridFunction (without evaluate/evaluate_at) and FieldScalar re-export in M14"`
- Q2 (`KernelKind` & protected `vector-policy.toml`): `"(Recommended) Add all 6 Listing S2 KernelKind variants now; keep vector-policy.toml byte-identical; treat unbenchmarked function kinds as optional in VectorPolicy::parse (defaulting to vector size 1, 16 KiB, All)"`
- Q3 (Listing F1 contracts): `"(Recommended) Adopt all 6 proposed contracts (intermediate 1..tdim dof_dimensions; strict map/block_shape SpaceMismatch; unblocked num_global_dofs; u32 bitset layout + host-decided signs + per-sub-entity folding on Dense elements + owned-first writer tie-break; uniform-degree geometry(); pub(crate) gather/accumulate tested in --lib)"`
- Q4 (ADR-0085 & M13 gate follow-ups G7/G9/G13/G14/G15): `"(Recommended) Draft ADR-0085 now covering Q1–Q3, the §22 per-block table upload note, facade re-exports (M13 G13), and the four M13 gate follow-ups (G7, G9, G14, G15), alongside the draft plan PR for M14"`

## Options

1. **Keep the design as written.**
   - Adding the six Listing S2 `KernelKind` variants breaks `VectorPolicy::parse` unless the protected `tetraloma-device/vector-policy.toml` is modified without benchmark data (breaking `tetraloma-bench`'s `perf_record` check and violating section 23 row 1).
   - `dof_dimensions`, `map`/`block_shape` error variants, `num_global_dofs` blocking semantics, `DofMap` bitset layouts, per-sub-entity folding on `Dense` elements, mixed-mesh writer tie-breaking and `FunctionSpace::geometry` edge cases remain unspecified for M14–M16.
   - M13 gate findings G7, G9, G14 and G15 remain open mismatches between `docs/design.md` and the merged code.
2. **Adopt all four clarifications and fold in M13 G7, G9, G13, G14 and G15 (recommended).**
   - Keep M14's Listing F2 surface to `GridFunction` (minus `evaluate`/`evaluate_at`) and `FieldScalar` re-export, deferring `Op`, `FunctionFields`, `GridFunctionRef`, `Source`, `evaluate`, `evaluate_at` and `integrate_basis` to M15.
   - Add all six ADR-0071 `KernelKind` variants to `tetraloma-device`, keep `tetraloma-device/vector-policy.toml` byte-identical, and make `VectorPolicy::parse` treat unbenchmarked function kinds as optional (defaulting to vector size `1`, CPU block `16 KiB`, CPU units `All`).
   - Fix the six Listing F1/F2 contracts and the §22 upload note in sections 7, 8, 22, 28 and 29.
   - Record facade re-exports of `tetraloma-element`, `tetraloma-function`, `FieldScalar`, `PointSet` and `FacetPointSet` in section 18, and apply M13 G7, G9 and G15 in sections 10 and 27.
3. **As Option 2, but also add `GridFunctionRef::geometry` (with `space()`/`coefficients()`) and sealed `Source` in M14, or add only `FunctionGather` and `FunctionAccumulate` to `KernelKind` in M14.**
   - Adds `GridFunctionRef`/`Source` before any evaluation consumer exists (requiring extra M14 tests/docs without an M14 acceptance row), or touches `tetraloma-device` a second time in M15/M16 for the remaining four already-approved `KernelKind` variants.

## Recommendation

Option 2.

- Keeps `tetraloma-device/vector-policy.toml` untouched (honouring section 23 row 1 and M10c's `perf_record` check) while enabling full vector-size invariance testing for `FunctionGather` and `FunctionAccumulate` in M14 and avoiding further `tetraloma-device` edits in M15/M16.
- Gives M14, M15 and M16 unambiguous contracts for `dof_dimensions`, `DofMap` bitsets, per-sub-entity signed-permutation folding, owned-first writer bits, `FunctionSpace::geometry`, and `GridFunction`.
- Closes all five deferred M13 gate items (G7, G9, G13, G14, G15) cleanly in one ADR.

## Changes if accepted

For Option 2. Every edit carries the marker `(ADR-0085)`.

- **Design sections (`docs/design.md`):**
  - **Section 7, `GridError` milestone list (paragraph after Listing S1):** add "M14 adds `UnsupportedElement { family: &'static str, cell: &'static str, degree: u32, variant: &'static str }` and `SpaceMismatch(&'static str)` (ADR-0074, ADR-0085)."
  - **Section 8, "Launch plans and the vector policy" (Listing S2 / paragraph after it):** note that `tetraloma-device/vector-policy.toml` holds the 13 benchmarked M10c `KernelKind` variants; unbenchmarked function kinds (`FunctionGather`, `DofTransform`, `FunctionEval`, `FunctionEvalComplex`, `FunctionAccumulate`, `Interpolate`) are optional in `vector-policy.toml` and default to vector size `1`, CPU block `16 KiB` and `CpuUnits::All` until benchmarked (ADR-0085).
  - **Section 10, "Tabulation and quadrature", tensor rules bullet (M13 G7):** replace "`Default`/`Symmetric` triangular facets on prisms" with "`Default`/`Gauss` facets on prisms (`Symmetric` fails on quadrilateral facets with `UnsupportedQuadratureType`; ADR-0085)".
  - **Section 18, crate table, row `tetraloma`, "Purpose" (M13 G13, G14):** record that `tetraloma` re-exports `FieldScalar`, the public items of `tetraloma-element` and `tetraloma-function`, and adds `PointSet`, `FacetPointSet`, `FieldScalar`, `Element`, `ElementKey`, `Family`, `Variant`, `MapType`, `Continuity`, `ElementFamily`, `FunctionSpace`, `DofMap` and `GridFunction` to `tetraloma::prelude` (ADR-0085).
  - **Section 22, "Conventions", host↔device copy list:** in the `tetraloma-function` clause, include "the per-block entity-to-DOF offset and pre-composed signed-permutation tables uploaded when `FunctionSpace::new` builds its dofmaps (ADR-0085)".
  - **Section 27, Listing Q1 (M13 G15):** change `PointSet::tabulate_element` comment from `cached per ElementKey` to `cached per (ElementKey, nderivs) (ADR-0085)`.
  - **Section 27, "Behaviour and invariants", "Interior facets" (M13 G9):** clarify that every symmetric facet rule maps onto itself under its facet's full symmetry group (Gauss and Gauss–Lobatto rules on intervals and quadrilaterals, `Symmetric` rules of degrees 1–30 on triangles); collapsed Duffy `Gauss` rules on triangular facets (used by `FacetQuadRule::gauss`/`for_grid` at degree ≥ 2 and `Default` at degrees 31–60) are invariant only under A.6 bits `0` and `0b101`, so `rule_permutation` returns `UnsymmetricRule` for the remaining 4 orientations (ADR-0085).
  - **Section 28, Listing F1:** update the doc comment on `ElementFamily::dof_dimensions` from `"Entity dimensions that carry DOFs for these cell types; empty for Discontinuous."` to `"Entity dimensions 1 <= d < tdim that must be created for these cell types; empty for Discontinuous (ADR-0085)."` so Interface and Behaviour agree.
  - **Section 28, "Behaviour and invariants":**
    - State that `ElementFamily::dof_dimensions(&self, cells, continuity)` returns sorted, deduplicated intermediate entity dimensions `1 <= d < tdim(cell)` carrying DOFs (empty for `Discontinuous` and for P1 continuous Lagrange, since vertices live in `vertex_index_map`/`CellBlock::vertices` and cells live in `cell_blocks()`; unsupported cells contribute no dimensions), and `Mesh::create_entities_for` validates `family` against every cell block before calling `create_entities(d)` for each `d` in `dof_dimensions` (ADR-0085).
    - State that `ElementFamily::map` accepts `None` or (for `Family::Lagrange` only) `Some(MapType::L2Piola)`, and any other `Some(_)` returns `GridError::SpaceMismatch`; invalid `block_shape` (`len() > 2` or any extent outside `1..=3`) returns `GridError::SpaceMismatch`; `FunctionSpace::num_global_dofs()` returns the unblocked global DOF count `index_map().size_global() as u64` (ADR-0085).
    - State `DofMap` bitset layout (`signs` and `writers`): `stride = element.dim().div_ceil(32)` `u32` words per cell, bit `k % 32` of word `c * stride + k / 32`, unused high bits `0`; `signs` is `None` when `continuity == Discontinuous`, for `FunctionSpace::geometry`, or when no `SignedPermutation` base transformation of the element has a negative sign (decided on the host without a device→host readback). Discontinuous spaces apply no DOF transformations (`signs = None`, `dense_transforms = false`, reference basis per cell) (ADR-0085).
    - State per-sub-entity folding for continuous `TransformationKind::Dense` elements: signed-permutation sub-entities (edges of tetrahedral `N1curl`/`RaviartThomas` at `p >= 2`) are folded into `dofs` and `signs`, while `Dense` sub-entities (triangular faces) stay in canonical entity order with `dense_transforms = true` (ADR-0085).
    - State the internal per-block transposed dofmap layout (used by `FunctionAccumulate` and M15's `integrate_basis`): one CSR structure per cell block (`offsets` of length `num_local_dofs + 1`, `cells` sorted ascending per DOF, and `slots` packing `k | (sign_bit << 31)` so `FunctionAccumulate` binds at most 5 buffers and accumulates chunks in ascending cell order) (ADR-0085).
    - State owned-first writer tie-breaking: writer bits flag only owned DOFs (`0..index_map.num_owned()`); across cell blocks, candidates are ordered by `(is_ghost, block_idx, local_cell_idx, slot)` so an owned cell on the owning rank always wins (ADR-0085).
    - State `FunctionSpace::geometry` edge cases: all geometry blocks must share the same `(degree, family)` (otherwise `GridError::SpaceMismatch`); an empty mesh with zero cell blocks uses `(Lagrange, 1, Nodal(Equispaced))` with `block_shape = [GD]` and `grid.node_index_map().clone()` (ADR-0085).
  - **Section 29, Listing F2 / "Behaviour and invariants":**
    - Note that M14 delivers `GridFunction` (without `evaluate`/`evaluate_at`), the `FieldScalar` re-export, and internal `pub(crate)` `FunctionGather`/`FunctionAccumulate` kernels (tested in `tetraloma-function` `--lib` for M14 A10/A11 and vector-size invariance), while `Op`, `FunctionFields`, `GridFunctionRef`, `Source`, `evaluate`, `evaluate_at` and `integrate_basis` land in M15 (ADR-0085).
- **Process documents:** `docs/adr/README.md`, add the row for ADR-0085.
- **Interfaces and tests:**
  - `tetraloma_device::KernelKind` gains the six ADR-0071 variants; `tetraloma-device/vector-policy.toml` stays byte-identical.
  - `tetraloma_topology::GridError` gains `UnsupportedElement` and `SpaceMismatch`.
  - `tetraloma` depends on `tetraloma-element` and `tetraloma-function`, adds `Mesh::create_entities_for`, and re-exports their public types plus `FieldScalar`, `PointSet` and `FacetPointSet`.
- **Plans and tasks affected:** `docs/plans/M14.md` (`T0a`, `T0b`, `T0c`, `T1`–`T3`, `T4a`, `T4b`, `T5`, `T6`).
- **New tasks:** none.

## Decision

> acxept adr 85 with option 2, 2026-12-01, said to the agent in a session.

Option 2 (the recommendation) applies as written. The design and ADR index edits are applied in this pull request; `docs/plans/M14.md` already reflects these rules on PR #206.
