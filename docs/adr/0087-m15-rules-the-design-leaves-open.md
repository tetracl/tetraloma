# ADR-0087: M15, rules the design leaves open: Listing F2 contracts, surface orientation sign, A10 tolerance, degree-policy scope and M14 gate follow-ups

Status: Proposed
Date: 2026-12-06
Decision issue: #236
Raised by: the plan of M15 (`docs/plans/M15.md`), M12 gate finding G14 (`docs/reviews/M12.md`), and M14 gate findings G3, G4, G11, G12 and G13 (`docs/reviews/M14.md`)

## Context

Planning M15 (`docs/roadmap.md`, "M15: Evaluation of grid functions") found four areas where `docs/design.md` or `docs/roadmap.md` cannot be built as written or leaves contracts open, plus five deferred text/design items from the M14 gate (`docs/reviews/M14.md`, G3, G4, G11, G12 and G13) and one carried-over surface-RT item from the M12 gate (`docs/reviews/M12.md`, G14).

### 1. A10 (`evaluate_at` vs `evaluate`): tolerance instead of bitwise equality (roadmap M15 bullet 10; sections 22 and 29)

- Roadmap M15 bullet 10 (A10) currently states: *"`evaluate_at` with `CellPoints` at a rule's points equals `evaluate` with the rule bitwise on the CPU runtime."*
- Design section 29 (`docs/design.md:3031`) states: *"`evaluate_at` evaluates the basis at the points of `CellPoints` with the device basis evaluator of section 10 and `Element::coefficients`, then pushes forward as above."*
- `evaluate` tabulates the element on the host in `f64` via `PointSet::tabulate_element` (multiplying 1D factors on tensor cells without going through `polyset`), narrows the tabulated values to `F`, and contracts `Σ_k e_k φ_k(ξ_q)` on the device against host-tabulated coordinate factors `J`, `K`, `det J`.
- `evaluate_at` receives `CellPoints` whose `points: DeviceBuffer<F>` stay on the device (downloading `CellPoints` to the host is forbidden by section 22's host↔device copy list). It evaluates the Jacobi/Dubiner/rationomial recurrences on the device in `F` against narrowed `Element::coefficients()` (and evaluates the coordinate basis on the device in `F` for `J`, `K`, `det J`).
- Even on a P1 interval at a Gauss point, the two rounding paths differ by 1–2 ULPs in `f64` and `f32` (and by several ULPs on higher-degree or curved cells), just as `tetraloma-geometry/src/basis_eval/tests.rs` checks the device basis evaluator against host tabulation within section 16's tolerances, never bitwise. A10 therefore cannot pass bitwise as written without violating section 22 and section 29.
- By contrast, `evaluate_at` itself IS bitwise deterministic across two runs and across vector sizes `1` and `widest` on the CPU runtime (using `basis_eval`'s runtime `zero`/`one` convention for C16).

### 2. Codimension-1 surface orientation sign (`TD = 2, GD = 3`) for A6 and M12 G14 (sections 26 and 29)

- Design section 26 (`docs/design.md:2723`) currently states: *"The pseudo-determinant is positive, so contravariant fields on manifolds need no orientation. Normals, where an operation needs them (section 31), carry the sign of the cell's orientation flag (section 10)."*
- Roadmap M15 bullet 6 (A6) states: *"Under the same conditions [on meshes with randomly permuted vertex order, at matched facet points], RT normal components agree to 10^−12 in f64, and on surface meshes the in-plane conormal components agree."* M12 gate finding G14 (`docs/reviews/M12.md:86`) explicitly flagged this interaction for M15/M16.
- On a 3D surface (`TD = 2, GD = 3`), let `N_geom = J_0 × J_1` be a cell's geometric normal and `|N_geom| = √det(JᵀJ) > 0` its pseudo-determinant. On a shared edge with canonical physical tangent `T = J t = V_1 − V_0`, the vector identity `((J û) / |N_geom|) · ((N_geom / |N_geom|) × T) = û · (−t_y, t_x)` holds exactly.
- On a surface mesh with randomly permuted vertex order, `Mesh::orient` aligns adjacent cells by setting bit `0` of `CellBlock::flags` (`s_c = −1` if set, `+1` otherwise) so that the consistent surface normal is `n_oriented = s_c N_geom / |N_geom|`; `orient` does not permute cell vertices.
- If `ContravariantPiola` divides by positive `|N_geom|` without `s_c`, then across any edge where one cell is flipped (`s_c = −1`), `u_pos · (n_oriented × T) = s_c (û · (−t_y, t_x))` flips sign relative to its neighbour (`u_1 · ν = −u_2 · ν`), making A6 mathematically false. The same factor `s_c` is required for `CovariantPiola` `Op::Curl` (`rot u = rot̂ û / (s_c |N_geom|)`) and `L2Piola` (`u = û / (s_c |N_geom|)`) so that surface `rot` signs agree across flipped cells and the surface de Rham inclusions `rot N1curl_p ⊂ L2Piola DG_{p−1}` and `div RT_p ⊂ L2Piola DG_{p−1}` (M16 A5/A6) commute on oriented surfaces.
- Using `det_s J = s_c · √det(JᵀJ)` on codimension-1 surfaces (`TD = 2, GD = 3`) in those three push-forwards leaves every unflipped mesh (`flags == 0`) completely unchanged (`s_c = +1`), keeps `integrate_basis`'s quadrature measure strictly positive (`|det J| = √det(JᵀJ)`), and stays within the 6-buffer kernel limit of section 22 (binding `CellBlock::flags` as the 6th buffer or folding `s_c` into the block's `det J` buffer).

### 3. Listing F2 public interface completions and contracts (sections 18 and 29)

Five concrete contracts of Listing F2 (`docs/design.md:2936–2991`) are left open by the design text and are needed by M15's tests (A7–A11) and downstream callers (including M16 and M17 BP1/BP3):

- **`GridFunctionRef<'a, G, T>`:** Listing F2 declares only `GridFunctionRef::geometry(space)` and omits `space(&self) -> &FunctionSpace<'a, G>`, `coefficients(&self) -> &DeviceBuffer<G::F>`, `evaluate(&self, rule, op) -> Result<FunctionFields<G::F>>` and `evaluate_at(&self, points, op) -> Result<FunctionFields<G::F>>` (needed by A7 to evaluate the geometry view). `FunctionSpace` also needs a private `is_geometry: bool` flag so `GridFunctionRef::geometry(space)` deterministically returns `Err(GridError::SpaceMismatch(_))` if `space` was not created by `FunctionSpace::geometry`.
- **Sealed `Source<G: DeviceGrid>`:** Listing F2 comments `/* space and coefficients; sealed */`. Fixing `Source<G>` with a sealed supertrait, `type Scalar: FieldScalar<Real = G::F>;`, `fn space(&self) -> &FunctionSpace<'_, G>;` and `fn coefficients(&self) -> &DeviceBuffer<G::F>;`, implemented by `GridFunction<'a, G, T>` and `GridFunctionRef<'a, G, T>`, lets M15 share one evaluation path and M16's `interpolate_from`/`interpolate_through` accept both uniformly.
- **`FunctionFields<F>` constructors, accessors, component order and `evaluate_at` layout:**
  - Listing F2 lists `components`, `num_points`, `block` and `to_host_cell_major`, but omits `num_blocks(&self) -> usize`, `num_cells(&self, b: usize) -> usize`, `tile(&self) -> usize`, `block_mut(&mut self, b: usize) -> &mut [QuadChunk<F>]`, and a device constructor `FunctionFields::uninit<G: DeviceGrid<F = F>>(grid: &G, rule: &QuadRule<F, G::TD>, components: usize) -> Result<Self>` (paralleling `QuadField::uninit`, required so callers, A8/A9 and M17 BP1/BP3 can allocate and populate inputs for `integrate_basis`).
  - Flat component layout per `(cell, point)` is `[block_comp][op_comp][part]` (`part ∈ 0..PARTS` innermost, matching the L-vector `[dof][block_comp][part]` and `Complex<F>` interleaving), where `op_val_size` is `1` (`Identity`/`L2Piola` `Value`, `ContravariantPiola` `Div`, 2D/surface `CovariantPiola` `Curl`), `GD` (`Identity` `Grad`, `CovariantPiola` `Value`, `ContravariantPiola` `Value`), or `3` (3D `CovariantPiola` `Curl`), so `components() = block_size * op_val_size * PARTS`.
  - `evaluate_at(points, op)` returns a `FunctionFields<G::F>` with `grid.cell_blocks().len()` blocks: block `points.block()` holds `M = points.len()` single-point items (`num_cells = M`, `num_points = 1`, tiled by `quad_tile` and chunked across `max_page_size`, so vector lanes are consecutive points and `to_host_cell_major(points.block())` returns `[i][component]` of length `M * components()`); every other block `b != points.block()` is empty (`num_cells = 0`, `num_points = 0`, empty chunks). An out-of-range `points.block()` returns `GridError::SpaceMismatch`.
- **`FunctionSpace::integrate_basis`:** Listing F2 takes `values: &FunctionFields<G::F>` without a `T: FieldScalar` type parameter. `integrate_basis` therefore infers `PARTS = 1` when `values.components() == block_size * op_val_size` and `PARTS = 2` when `values.components() == 2 * block_size * op_val_size` (returning `GridError::LengthMismatch` for any other count, or if block counts, cell counts, point counts or missing quadrature weights disagree with `grid` and `rule`). It integrates over **owned cells only** (`0..cell_block.index_map.num_owned()`) so distributed meshes never double-count ghost cells, accumulates via `FunctionAccumulate`, and performs a collective reverse scatter (`ReverseOp::Add`) followed by zeroing the ghost tail (`+0.0`), returning a `DeviceBuffer<G::F>` of length `index_map.num_local() * block_size * PARTS`.
- **Facade re-exports (`tetraloma`):** `tetraloma` re-exports `Op`, `FunctionFields`, `GridFunctionRef` and `Source` at its root and in `tetraloma::prelude` alongside M14's `tetraloma-function` re-exports.

### 4. A14, `tetraloma-function/degree-policy.toml` scope, 5-platform benchmark protocol and `vector-policy.toml` (sections 8, 23 and 29; roadmap M15 bullet 14)

- Roadmap M15 bullet 14 (A14) states: *"A test checks that `tetraloma-function/degree-policy.toml` holds the four sets for FunctionGather, DofTransform, FunctionEval, FunctionEvalComplex, FunctionAccumulate and Interpolate, each following the generic decision rule on the committed records of p = 1, 4 and 8."*
- Four constraints require clarification in M15:
  1. **`Interpolate` does not exist until M16** (explicitly in M15 `Out of scope: sum factorisation (M17); interpolation (M16)`). Holding `[Cpu.Interpolate]` and `[Gpu.Interpolate]` (all 7 cell types, 4- and 8-byte sets) at default `[[1, "loops"]]` in M15 completes the four-set schema while deferring `Interpolate` benchmark records to M16 (where M16 replaces those defaults under the generic decision rule).
  2. **`DofTransform` runs only on `Tetrahedron` at `p >= 2`** (continuous `N1curl` and `RaviartThomas`; all other cell types and `p = 1` have `dense_transforms = false`). Scoping `[Cpu.DofTransform]` and `[Gpu.DofTransform]` to `Tetrahedron` only (just as `[Cpu.Normals]` and `[Gpu.Normals]` in `tetraloma-geometry/degree-policy.toml` hold only the three codimension-1 cells) avoids synthetic entries on cells that never run `DofTransform`; it is benchmarked on `Tetrahedron` at `p = 2, 4, 8` (continuous `N1curl`) across strategies `direct` (`p <= 4`), `loops` and `shared`, with the range starting at `1` carrying `p = 2`'s chosen strategy.
  3. **Strategies and benchmark set of the other four M15 families:**
     - `FunctionGather`: `direct` (`p <= 4`, comptime unrolled over `dim`) and `loops` (runtime loop; `shared`/`cooperative`/`sumfact` fall back to `loops`), benchmarked on all 7 cell types at `p = 1, 4, 8` (pyramids `p = 1, 3`).
     - `FunctionEval` and `FunctionEvalComplex`: `direct` (`p <= 4`; skipped on 3D cells at `p = 8` per ADR-0050 / C18), `loops`, `shared` and `cooperative` (`sumfact` falls back to `loops` until M17), benchmarked on all 7 cell types at `p = 1, 4, 8` (pyramids `p = 1, 3`) using scalar continuous `Lagrange` (`Nodal(Gll)` on non-pyramids, `Nodal(Equispaced)` on pyramids; `Gauss` rule of degree `2p`; `10^6` and `10^7` quadrature points on `Gpu`, `10^6` on `Cpu` per ADR-0052), under M10c's generic decision rule (ADR-0058 + ADR-0065).
     - `FunctionAccumulate`: walks a topology-dependent CSR transposed dofmap (`offsets[d]..offsets[d+1]`), so only `loops` applies (`[[1, "loops"]]` on all 7 cell types, benchmarked at `p = 1, 4, 8`, pyramids `p = 1, 3`, to record its throughput and verify the policy).
  4. **Protected `tetraloma-device/vector-policy.toml` and test placement:** `tetraloma-device/vector-policy.toml` stays byte-identical in M15 (function `KernelKind`s keep ADR-0085's default vector size `1` under `Policy`, while vector-size invariance is tested at `1..widest`). Following the `tetraloma-geometry` + `tetraloma-bench` pattern (section 23 rows 1 and 7), `tetraloma-function/tests/policy.rs` (`cargo test -p tetraloma-function --test integration policy::`) validates the TOML schema, four sets, all 6 families and non-`direct` open-ended tail ranges standalone (compatible with published crate tarballs without `docs/perf/data/`), while `tetraloma-bench/tests/function_policy_record.rs` (A14) independently verifies `tetraloma-function/degree-policy.toml` and `docs/perf/high-order.md` against the committed `docs/perf/data/m15-*.json` records.

### 5. M14 gate deferred follow-ups G3, G4, G11, G12 and G13 (`docs/reviews/M14.md`)

At the M14 gate (`docs/reviews/M14.md:115`), the maintainer directed folding five design-sync items into M15's ADR:

- **M14 G3 (section 29, lines 3003 and 3014):** update the pipeline table's `FunctionAccumulate` buffer list from `"E-vector, slot offsets, slots, signs, L-vector"` to `"E-vector, slot offsets, cells, slots (k | sign bit), L-vector"` (5 buffers, matching ADR-0085 §28), and note under "Complex values" that `FunctionGather` and `FunctionAccumulate` take runtime `width = block_size * parts` while `FunctionEval`/`FunctionEvalComplex` may use a comptime `parts` flag.
- **M14 G4 (section 28, "Limits", lines 2915–2918):** record the two additional `TooLarge` limits enforced and tested in M14 and follow-up #228: total rank dofmap entries `Σ cells · dim < u32::MAX` (reserving `u32::MAX` as the writer-bit `ReduceOp::Min` sentinel) and coefficient-vector length `num_local · block_size · PARTS <= u32::MAX` (checked eagerly in `GridFunction::{zeros, from_coefficients}`, `Scatterer::new` and kernel launchers).
- **M14 G11 (`tetraloma-function` `reverse_add`):** confirm keeping the `Any::downcast_mut::<DeviceBuffer<f32>>`/`<f64>` dispatch (moved to a shared internal helper in `tetraloma-function/src/util.rs` used by both `GridFunction::accumulate_ghosts` and `FunctionSpace::integrate_basis`) rather than adding a `ScatterNumeric` bound to `DeviceGrid::F: Real`, keeping `tetraloma-device` independent of `tetraloma-parallel` and leaving `DeviceGrid`'s signature unchanged.
- **M14 G12 (section 18 crate table & Cargo features, lines 1914, 1920, 1923–1924, 1945–1946):** sync the crate table with the manifests of `tetraloma-function` (`dev: tetraloma, tetraloma-testing`, optional feature `bench` for `tetraloma-bench` hooks matching `tetraloma-topology`/`tetraloma-geometry`), `tetraloma-testing` (`tetraloma-function` with feature `testing`, `num-complex`), `tetraloma-examples` (`num-complex`), and `tetraloma-bench` (`tetraloma-function` with features `bench, testing`, `tetraloma-element`, `num-complex`).
- **M14 G13 (section 25, Glossary, line 2511):** remove `"Writer bit"` from section 25's list of design-only terms (added to `docs/user/src/glossary.md` in M14.T6).

### The maintainer's answers so far

Said to the agent in a session on 2026-12-06, on M15 planning questions Q1–Q5:

- Q1 (A10 `evaluate_at` vs `evaluate`): `"(Recommended) Amend A10 to agree within section 16 tolerances (1e-12 f64, 1e-5 f32, scaled above p=4) on every backend, plus bitwise determinism across runs and vector sizes 1 vs widest on CPU"`
- Q2 (Surface orientation sign for A6 & M12 G14): `"(Recommended) Amend section 26: on codim-1 surfaces (TD=2, GD=3), use signed det_s J = s_c * sqrt(det(J^T J)) (s_c = -1 if CellBlock::flags bit 0 set, else +1) in ContravariantPiola (Value/Div), CovariantPiola Curl (rot) and L2Piola Value, while keeping |det J| > 0 for integrate_basis's quadrature measure"`
- Q3 (Listing F2 contracts): `"(Recommended) Adopt all 5 proposed Listing F2 contracts (GridFunctionRef accessors + evaluate/evaluate_at + is_geometry check; sealed Source<G>; FunctionFields::uninit/num_blocks/num_cells/tile/block_mut + [block_comp][op_comp][part] layout + evaluate_at M 1-point tiled items; integrate_basis infers PARTS and sums owned cells only + reverse scatter; facade re-exports in root & prelude)"`
- Q4 (A14 & `tetraloma-function/degree-policy.toml`): `"(Recommended) All 6 families in degree-policy.toml (4 sets; DofTransform Tetrahedron-only); benchmark the 5 M15 families at p=1,4,8 (pyramids 1,3; DofTransform p=2,4,8) with M10c generic rule; Interpolate stays default [[1,\"loops\"]] until M16; vector-policy.toml untouched; tetraloma-function policy:: checks schema/4 sets and tetraloma-bench function_policy_record checks committed records (A14)"`
- Q5 (ADR-0087, M14 gate follow-ups & task count): `"(Recommended) Draft ADR-0087 covering Q1-Q4 and M14 G3/G4/G11 (keep Any::downcast_mut)/G12/G13 alongside the M15 draft plan PR, keeping M15 as one milestone (~10-11 small tasks: T0a-T0c + T1-T8)"`

## Options

1. **Keep the design and roadmap as written.**
   - A10 (`evaluate_at` bitwise equal to `evaluate` on CPU) cannot pass without downloading `CellPoints` to the host and abandoning `basis_eval` (violating sections 22 and 29).
   - A6 (surface RT conormal continuity on randomly permuted meshes) fails mathematically on any flipped cell under positive `√det(JᵀJ)` without `CellBlock::flags`.
   - `GridFunctionRef` cannot be evaluated (blocking A7), `FunctionFields` has no constructor for `integrate_basis` inputs or defined `evaluate_at`/complex component layout, and `integrate_basis`'s owned-cell and real/complex semantics remain unspecified.
   - A14 requires benchmark records for `Interpolate` (which does not exist until M16) and leaves `DofTransform`'s cell set and `tetraloma-function`'s vs `tetraloma-bench`'s check split undefined.
   - M14 gate findings G3, G4, G11, G12 and G13 remain open discrepancies between `docs/design.md` and the merged code.
2. **Adopt all five resolutions and M14 gate follow-ups G3, G4, G11, G12 and G13 (recommended).**
   - Amend roadmap M15 A10 to section 16 tolerances against `evaluate` plus bitwise determinism across runs and vector sizes `1` vs `widest` on CPU.
   - Amend section 26 so codimension-1 surfaces (`TD = 2, GD = 3`) use signed `det_s J = s_c · √det(JᵀJ)` (`s_c = −1` if bit `0` of `CellBlock::flags` is set, `+1` otherwise) in `ContravariantPiola` (`Value`/`Div`), `CovariantPiola` `Curl` (`rot`), and `L2Piola` `Value`, keeping `|det J| > 0` for `integrate_basis`'s quadrature measure.
   - Complete Listing F2 and section 29 with the five contracts (`GridFunctionRef`, sealed `Source<G>`, `FunctionFields`, `evaluate_at`, `integrate_basis`) and facade root/prelude re-exports.
   - Define `tetraloma-function/degree-policy.toml`'s four-set schema across all six families (`DofTransform` `Tetrahedron`-only; `Interpolate` default `[[1, "loops"]]` until M16), the 5-platform `p = 1, 4, 8` benchmark protocol under the M10c generic rule, byte-identical `tetraloma-device/vector-policy.toml`, and the split between `tetraloma-function` `policy::` (§23 row 7) and `tetraloma-bench` `function_policy_record` (A14).
   - Apply M14 gate follow-ups G3, G4, G11 (confirm `Any::downcast_mut`), G12 and G13.
3. **As Option 2, but omit `[Cpu.Interpolate]`/`[Gpu.Interpolate]` from `tetraloma-function/degree-policy.toml` until M16, or keep `FunctionFields` read-only without `uninit`/`block_mut`.**
   - Forces a schema change to the protected `tetraloma-function/degree-policy.toml` parser in M16 (and disagrees with A14's four-set list of six families), or prevents downstream users and M17 BP1/BP3 from allocating a `FunctionFields` directly for `integrate_basis`.

## Recommendation

Option 2.

- Resolves both mathematical/numerical impossibilities (A10 bitwise vs device `basis_eval`; A6 surface RT conormal continuity on randomly permuted oriented surfaces) before any code is written.
- Gives M15, M16 and M17 complete, consistent Listing F2 contracts and a clean four-set `tetraloma-function/degree-policy.toml` without touching the protected `tetraloma-device/vector-policy.toml`.
- Closes all five deferred M14 gate items (G3, G4, G11, G12, G13) and M12 G14 in one ADR.

## Changes if accepted

For Option 2. Every edit carries the marker `(ADR-0087)`.

- **Design sections (`docs/design.md`):**
  - **Section 8, "Benchmarks", "Degree sweep (M9h)" (final sentences):** clarify that in M15, `FunctionGather`, `FunctionEval`, `FunctionEvalComplex` and `FunctionAccumulate` are measured at `p = 1, 4, 8` (pyramids `1, 3`) on all 7 cell types and `DofTransform` at `p = 2, 4, 8` on `Tetrahedron` (`N1curl` continuous), under the M10c generic decision rule (ADR-0058, ADR-0065), while `[Cpu.Interpolate]`/`[Gpu.Interpolate]` hold default `[[1, "loops"]]` until M16 benchmarks interpolation; `tetraloma-device/vector-policy.toml` stays unchanged (ADR-0087).
  - **Section 10, "Geometric factors" (last paragraph):** note that besides `Strategy`, the policy reader and the device basis evaluator's `#[cube]` functions, `tetraloma-geometry` also exposes its `shared` staging helpers, `cooperative` tree helpers and `PointSet::weights_device` as `#[doc(hidden)] pub` items (dependency rule 7) for `tetraloma-function` (ADR-0087).
  - **Section 18, crate table and "Cargo features" (M14 G12 + M15):**
    - row `tetraloma-function`: add `dev: tetraloma, tetraloma-testing` and note optional feature `bench` (hidden benchmark hooks for `tetraloma-bench`, matching `tetraloma-topology` and `tetraloma-geometry`);
    - row `tetraloma`: add `Op`, `FunctionFields`, `GridFunctionRef` and `Source` to root and `prelude` re-exports;
    - row `tetraloma-testing`: add `tetraloma-function (feature testing)` and `num-complex`;
    - row `tetraloma-examples`: add `num-complex`;
    - row `tetraloma-bench`: add `tetraloma-function (features bench, testing)`, `tetraloma-element` and `num-complex`;
    - "Cargo features", "Benchmark-support feature": add `tetraloma-function`'s `bench` feature enabling the hidden `tetraloma_function::bench` module (turned on by `tetraloma-bench`).
  - **Section 22, "Conventions", host↔device copy list:** in the `tetraloma-function` clause, note that weighted element tabulations cached per `(ElementKey, nderivs)` on `PointSet` or `FunctionSpace` are tabulation uploads alongside element coefficients and DOF-transformation blocks (ADR-0087).
  - **Section 23, "Protected paths", row `tetraloma-function/degree-policy.toml`:** list both `cargo test -p tetraloma-function --test integration policy::` (schema and four sets) and `cargo test -p tetraloma-bench --test function_policy_record` (generic decision rule against `docs/perf/data/m15-*.json`), mirroring row 1 (`tetraloma-geometry/degree-policy.toml` + `high_order_record`) (ADR-0087).
  - **Section 25, "Glossary" (M14 G13):** remove the `"Writer bit"` bullet from the design-only list (now in `docs/user/src/glossary.md`).
  - **Section 26, "Behaviour and invariants", "Map types" (line 2723, M12 G14):** replace the sentence *"The pseudo-determinant is positive, so contravariant fields on manifolds need no orientation."* with the codimension-1 surface orientation rule: on surfaces in 3D (`TD = 2, GD = 3`), `ContravariantPiola` (`u = J û / det_s J`, `div u = div̂ û / det_s J`), `CovariantPiola` `Curl` (`rot u = rot̂ û / det_s J`) and `L2Piola` (`u = û / det_s J`) use the signed surface determinant `det_s J = s_c · √det(JᵀJ)`, where `s_c = −1` if bit `0` of `CellBlock::flags` is set and `+1` otherwise (matching section 10's normal sign so oriented surfaces with mixed vertex order preserve RT conormal continuity and surface de Rham commutation; unflipped meshes with `flags == 0` keep positive `√det(JᵀJ)`), while integration measures (`measure`, `integrate_basis`) always use positive `|det J| = √det(JᵀJ)` (ADR-0087).
  - **Section 28, "Behaviour and invariants", "Limits" (M14 G4):** add the two `TooLarge` limits: total rank dofmap entries `Σ cells · dim < u32::MAX` (reserving `u32::MAX` as the writer-bit sentinel) and coefficient-vector length `num_local · block_size · PARTS <= u32::MAX` (checked eagerly in `GridFunction::{zeros, from_coefficients}`, `Scatterer::new` and kernel launchers) (ADR-0087).
  - **Section 29, Listing F2 and "Behaviour and invariants" (Q1–Q4 + M14 G3, G11):**
    - Listing F2: add `FunctionFields::{uninit, num_blocks, num_cells, tile, block_mut}`, `GridFunctionRef::{space, coefficients, evaluate, evaluate_at}` and the sealed `Source<G>` associated type/methods (`type Scalar: FieldScalar<Real = G::F>; fn space(&self); fn coefficients(&self);`) (ADR-0087).
    - "Layouts": state flat `[block_comp][op_comp][part]` component ordering in `FunctionFields`, and the `evaluate_at` layout (`grid.cell_blocks().len()` blocks; `points.block()` holds `M = points.len()` single-point tiled items with `num_cells = M`, `num_points = 1`; other blocks empty) (ADR-0087).
    - "Complex values" and "Pipeline" (M14 G3): note that `FunctionGather` and `FunctionAccumulate` take runtime `width = block_size * parts`, update `FunctionAccumulate`'s buffers to `"E-vector, slot offsets, cells, slots (k | sign bit), L-vector"`, and note `FunctionEval`/`FunctionEvalComplex` bind at most 6 buffers (including `CellBlock::flags` on codimension-1 surfaces) (ADR-0087).
    - "Behaviour and invariants": record `GridFunctionRef::geometry`'s `is_geometry` check (`SpaceMismatch`), `integrate_basis`'s real/complex inference from `values.components()`, owned-cell-only integration (`0..num_owned`) + collective reverse scatter + ghost zeroing, confirmation of `Any::downcast_mut` for `reverse_add` (M14 G11), `DofTransform` applying `M_c` forward and `M_cᵀ` in `integrate_basis` on `Tetrahedron` dense faces (`p >= 2`), and `tetraloma-function/degree-policy.toml`'s four-set layout across the six families (`DofTransform` `Tetrahedron`-only; `Interpolate` default `[[1, "loops"]]` in M15 until M16) (ADR-0087).
- **Roadmap (`docs/roadmap.md`):**
  - M15 bullet 10 (A10): amend to *"`evaluate_at` with `CellPoints` at a rule's points agrees with `evaluate` with the rule to the tolerances of section 16 on every backend, and is bitwise identical across two runs and at vector sizes 1 and widest on the CPU runtime (ADR-0087)."*
  - M15 bullet 14 (A14): note that the generic decision rule is checked against committed `p = 1, 4, 8` records (`p = 1, 3` pyramids; `DofTransform` `Tetrahedron` `p = 2, 4, 8`) for the five M15 families while `Interpolate` holds its default `[[1, "loops"]]` four-set entry until M16 benchmarks interpolation (ADR-0087).
- **Process documents:** `docs/adr/README.md`, add the row for ADR-0087.
- **Interfaces and tests:**
  - `tetraloma-geometry`: exposes hidden `Strategy`, policy parser helpers, `shared`, `cooperative`, `basis_eval` and `PointSet::weights_device` for `tetraloma-function`.
  - `tetraloma-function`: implements completed Listing F2 surface, `tetraloma-function/degree-policy.toml`, `tetraloma-function/tests/policy.rs` (§23 row 7), and `bench`/`testing` features.
  - `tetraloma`: re-exports `Op`, `FunctionFields`, `GridFunctionRef` and `Source` at root and in `prelude`.
  - `tetraloma-bench`: adds `function_sweep`, `function_report` (or `high_order_report` extension), and `tests/function_policy_record.rs` (A14).
- **Plans and tasks affected:** `docs/plans/M15.md` (`T0a`–`T0c`, `T1`–`T8`).
- **New tasks:** none.

## Decision

> Pending maintainer acceptance of ADR-0087.
