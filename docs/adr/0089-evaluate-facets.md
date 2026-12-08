# ADR-0089: Evaluating grid functions on `FacetQuadRule` (Listing F2)

Status: Accepted
Date: 2026-12-08
Decision issue: #271
Raised by: M15.T0d (#251)

## Context

M15.T0d (#251) adds the three shared multi-rank facet-continuity acceptance checks (`check_lagrange_continuity` for A4, `check_n1curl_continuity` for A5 and `check_rt_continuity` for A6) in `tetraloma-testing/src/function_eval.rs`, together with their ignored `ThreadComm` mirrors in `tetraloma-function/tests/eval_parallel.rs`. Per `docs/plans/M15.md` (lines 130–132, 225–238 and 295–309):

- A4–A6 evaluate a `GridFunction` at matched interior facet points using a symmetric `FacetQuadRule::new(..., QuadratureType::Default)` and `tetraloma_refcell::rule_permutation`.
- T0d verifies that the ignored mirrors fail with `not yet implemented: pending M15.T2` under `--ignored`, and T3 (#255) enables A4–A6 directly after T2 (#254), in parallel with T4 and T5.

However, the current public interfaces in `docs/design.md` (Listing B4b, Listing Q1 and Listing F2) and the workspace code provide no way to call `evaluate` on a `FacetQuadRule`:

1. `GridFunction::evaluate` and `GridFunctionRef::evaluate` (`docs/design.md:2978, 2994`; `tetraloma-function/src/function.rs:396, 449`) accept only `&QuadRule<G::F, G::TD>`.
2. `QuadRule<F, TD>` (`docs/design.md:331–338, 2779–2782`; `tetraloma-geometry/src/rule.rs:58–260`) keeps `sets: Vec<PointSet<F, TD>>` private and exposes only `new`, `gauss`, `for_grid` and `get` (cell-interior rules). There is no constructor from `PointSet`s and no conversion from `FacetQuadRule`.
3. `FacetQuadRule<F, TD>` (`docs/design.md:355–366, 2783–2785`; `tetraloma-geometry/src/facet_rule.rs:125, 220–373`) exposes `FacetPointSet::points(&self) -> &PointSet<F, TD>`, which is how `tetraloma-geometry`'s per-block functions (`physical_points_block`, `jacobians_block`, `normals_block`, etc.) evaluate on facet points (as in `tetraloma-testing/src/facet_rule.rs:171–179`), but `tetraloma-function` has no `evaluate_facets` or per-block `PointSet` evaluation method.
4. `GridFunction::evaluate_at` (`docs/design.md:2979`; `tetraloma-function/src/function.rs:402`) accepts `&CellPoints<G::F, G::TD>`, which can hold arbitrary per-cell reference points, but `evaluate_at` is implemented in T5 (via the device `basis_eval` recurrence path, not `PointSet` tabulation) rather than T2, operates on one cell block at a time, and still leaves downstream DG/FEM callers unable to evaluate a `GridFunction` on a `FacetQuadRule` through `PointSet` tabulation.

## Options

1. **Keep the design as written, and build A4–A6 on `evaluate_at(&CellPoints, Op::Value)` (moving T3 behind T5).**
   - Leaves `docs/design.md` (Listing B4b, Listing Q1, Listing F2) and `tetraloma-function`'s public API unchanged.
   - Requires amending `docs/plans/M15.md` and GitHub dependencies so T0d fails with `pending M15.T5` and T3 (#255) depends on T5 (#257) instead of T2 (#254), losing T3/T4/T5 parallelism.
   - A4–A6 would test the per-cell device-basis-evaluator path (`evaluate_at`) instead of the `PointSet` tabulation path (`evaluate` and `FunctionEval` strategies) on interior facets, and users of `tetraloma-function` still have no public method to evaluate a grid function on a `FacetQuadRule`.

2. **Add `evaluate_facets(&self, rule: &FacetQuadRule<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>>` to `GridFunction` and `GridFunctionRef` in Listing F2 (recommended).**
   - Mirrors Listing B4's `Mesh::facet_normals(&self, rule: &FacetQuadRule<F, TD>)` and directly parallels `evaluate(&self, rule: &QuadRule<G::F, G::TD>, op: Op)` with the exact same return type `FunctionFields<G::F>` (block `b` holds `num_points = rule.get(cell)?.points().len() = Σ_f n_f` points per cell in facet-major order, matching `FacetPointSet::facet_offsets()` and `Mesh::facet_normals`).
   - Preserves strict type safety between cell rules (`QuadRule`) and facet rules (`FacetQuadRule`): `FunctionSpace::integrate_basis(&self, rule: &QuadRule, ...)` cannot accidentally be given facet weights multiplied by cell `|det J|` (which would compute mathematically wrong facet integrals, since facet integration requires `(TD - 1)`-dimensional facet measure `|det J| · |Kᵀ n̂|` rather than cell `|det J|`).
   - Requires zero kernel or pipeline duplication: `FacetPointSet::points()` already returns `&PointSet<F, TD>` (carrying the `element_cache` tabulation cache and `TensorFactors`), so `evaluate` and `evaluate_facets` share one internal `PointSet`-lookup helper in `tetraloma-function/src/eval.rs` and automatically support every `MapType`, `Op`, and evaluation strategy (`direct`, `loops`, `shared`, `cooperative`, and future M17 `sumfact`).
   - Keeps M15's task DAG intact: T0d (#251) adds the `#[doc(hidden)]` `evaluate_facets` stub (returning `unimplemented!("pending M15.T2")`), T2 (#254) implements, unhides and documents it alongside `evaluate`, and T3 (#255) stays directly after T2.
   - Cost: adds two public methods (`GridFunction::evaluate_facets` and `GridFunctionRef::evaluate_facets`) to Listing F2 and documents them in `docs/user/src/fem/evaluation.md` (T2). Does not by itself expose multi-block custom `PointSet::from_points` evaluation (left for a future milestone if needed).

3. **Add `QuadRule::from_point_sets(sets: Vec<PointSet<F, TD>>) -> Result<Self>` or make `evaluate` generic over a `Rule` trait implemented by `QuadRule` and `FacetQuadRule`.**
   - `QuadRule::from_point_sets` alone cannot borrow `&FacetQuadRule` without either consuming it (losing `facet_offsets` and `normals_device` needed for `rule_permutation` and `facet_normals`) or reconstructing `PointSet`s from host copies (dropping `element_cache` and `TensorFactors`), and weakens type safety by allowing facet weights to be passed into `FunctionSpace::integrate_basis` or `Mesh::measure` (where cell `|det J|` is wrong).
   - A `Rule` trait changes Listing F2's concrete `&QuadRule<G::F, G::TD>` signature and diverges from `Mesh`'s explicit `&QuadRule` vs `&FacetQuadRule` methods in Listing B4.

## Recommendation

Option 2. It mirrors `Mesh::facet_normals(&FacetQuadRule)`, shares 100% of `evaluate`'s internal `PointSet` pipeline and strategies with zero duplication, preserves type safety for `integrate_basis`, and keeps M15's T0d → T2 → T3 schedule intact.

## Changes if accepted

For Option 2 (if Option 1 is chosen instead, no `docs/design.md` edit is needed; only `docs/plans/M15.md` T0d/T3 and issue #255's blocker are updated):

- **Design sections:** `docs/design.md` section 29, Listing F2 (`GridFunction::evaluate_facets` and `GridFunctionRef::evaluate_facets`) and "Layouts" (noting that `evaluate_facets` returns `FunctionFields` with `num_points(b) = rule.get(cell)?.points().len()` in facet-major order, matching `FacetPointSet::facet_offsets()`), marked `(ADR-0089)`.
- **Process documents:** `docs/adr/README.md`, add the row for ADR-0089.
- **Interfaces and tests:**
  - `tetraloma-function/src/{function,eval}.rs`: add `#[doc(hidden)] pub fn evaluate_facets(&self, rule: &FacetQuadRule<G::F, G::TD>, op: Op) -> Result<FunctionFields<G::F>>` stubs (`pending M15.T2`) on `GridFunction` and `GridFunctionRef` in T0d; implement, unhide and document them in T2 (sharing `evaluate_source_points` with `evaluate`, plus unit test coverage).
  - `tetraloma-testing/src/function_eval.rs`: `check_lagrange_continuity`, `check_n1curl_continuity` and `check_rt_continuity` call `u.evaluate_facets(&frule, Op::Value)` (T0d, enabled in T3).
  - `docs/user/src/fem/evaluation.md`: document `evaluate_facets` under `Evaluating at quadrature points` in T2.
- **Plans and tasks affected:** `docs/plans/M15.md` (`T0d` #251 adds `tetraloma-function/src/{function,eval}.rs` to `Touches` for the hidden `evaluate_facets` stub; `T2` #254 implements, unhides and documents `evaluate_facets`; `T3` #255 unchanged).
- **New tasks:** none.

## Decision

> option 2, 2026-12-08, said to the agent in a session.

Option 2 (the recommendation) applies as written. The design, ADR index and M15 plan edits are applied in this pull request.
