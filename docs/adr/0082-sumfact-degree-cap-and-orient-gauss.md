# ADR-0082: Sum-factorised geometry degree cap on quadrilaterals and hexahedra (p ≤ 20) and uncapped `orient` Gauss rule

Status: Accepted
Date: 2026-11-29
Decision issue: #180
Raised by: M13.T4 (#164, PR #179 Round 2 review)

## Context

Two interactions between sections 10, 26 and 27 of `docs/design.md` surfaced during M13.T4 (#164, PR #179):

1. **Sum-factorised applicability on quadrilaterals and hexahedra (ADR-0042 item 3 vs. M11 gate G12):**
   - M13.T4 replaces the coordinate-matching `permutation` helper in `tetraloma-geometry/src/sumfact/mod.rs` with `tetraloma_element::Element::get` (`TensorFactors::lexicographic`, resolving M11 gate review finding G12).
   - `tetraloma-element` caps Lagrange elements on quadrilaterals and hexahedra at `p <= 20` (`tetraloma-element/src/layout.rs`, `lagrange_max_degree`), whereas `docs/design.md` section 10 states that geometry is a Lagrange field "of arbitrary degree" (`tetraloma-refcell::LagrangeElement` has no upper degree cap) and `tetraloma-geometry/degree-policy.toml` selects `sumfact` in its open-ended last ranges (e.g. `Cpu.Points` on `Quadrilateral` from `p = 2` and `Hexahedron` from `p = 1`).
   - ADR-0042 item 3 lists the inapplicable cases where a strategy falls back to `loops` (sum factorisation on a simplex or pyramid or on a non-tensor point set; `shared` above shared memory; `cooperative` above its limit per the M9h addendum) without a degree cap.
   - Without a fallback above `p = 20`, geometric factors and pull-back on `p >= 21` quadrilateral or hexahedron meshes fail with `GridError::UnsupportedDegree` on the default policy where they previously succeeded.
2. **`orient` internal Gauss rule vs. Listing Q1's degree-60 cap:**
   - Section 27 Listing Q1 states that `QuadRule::gauss` stays and equals `QuadRule::new(..., QuadratureType::Gauss)`, which caps Gauss rules at degree 60 (ADR-0081).
   - Section 10 ("Manifold orientation", item 4) states that `orient`'s direction sums use Gauss degree `3p` for geometry degree `p`. At `p >= 21`, `3p >= 63 > 60`: calling `QuadRule::for_grid(g, 3 * p)` fails with `GridError::UnsupportedDegree` on ranks with owned cells while ranks with zero owned cells skip the call and enter the collective rendezvous, risking an MPI deadlock.

## Options

1. **Keep the design as written.**
   - Either keep `sumfact::permutation` calling `Element::get` without a fallback (breaking `p >= 21` quadrilateral/hexahedron meshes on the default policy, contradicting section 10's arbitrary geometry degree), or retain a duplicated coordinate-matching / combinatorial permutation helper in `tetraloma-geometry` above `p = 20` (reintroducing code duplication M11 gate G12 sought to remove), or expose a new `#[doc(hidden)] pub` degree-unbounded `nodal_lexicographic` helper from `tetraloma-element` (requiring an extra hidden cross-crate item).
   - Keeping `orient` on public `QuadRule::for_grid` leaves `orient` failing (and potentially deadlocking under MPI) at `p >= 21`.
2. **Gate `Strategy::SumFactorised` on `p <= 20` on quadrilaterals and hexahedra (falling back to `loops` above `p = 20`) and exempt `orient`'s internal Gauss degree `3p` rule from `QuadratureType`'s degree-60 cap.**
   - `tetraloma-geometry/src/sumfact/mod.rs` derives its quadrilateral/hexahedron lexicographic permutation exclusively from `tetraloma_element::Element::get` (cleanly resolving M11 gate G12 with no duplicated permutation code and no new hidden cross-crate item).
   - `Strategy::SumFactorised` applies on quadrilaterals and hexahedra up to `p = 20` (and on prisms for any degree); higher degrees fall back to `Strategy::Loops` (and `Strategy::Shared` stages the `Loops` table), preserving section 10's arbitrary geometry degree.
   - `orient`'s internal direction sums construct their Gauss degree-`3p` rule via `tetraloma_refcell::gauss_rule` directly (crate-private helper), preserving section 10's exact degree `3p` and avoiding any MPI mismatch, while public `QuadRule::gauss`, `FacetQuadRule::gauss`, `QuadRule::for_grid`, `FacetQuadRule::for_grid` and `Mesh::measure` enforce Listing Q1's degree-60 cap.

## Recommendation

Option 2. It keeps M11 gate G12 completely free of duplicated permutation code or a new hidden cross-crate API; geometry above `p = 20` is rare and continues to work cleanly via `Strategy::Loops`, and `orient` keeps exact Gauss degree `3p` without weakening Listing Q1's public contract.

## Changes if accepted

- **Design sections (`docs/design.md`):**
  - **Section 10, "Geometric factors":** state that sum-factorised kernels apply to quadrilaterals and hexahedra up to `p = 20` (matching `tetraloma-element`'s Lagrange table; higher degrees fall back to `loops`, amending ADR-0042 item 3) and prisms on tensor rules `(ADR-0082)`.
  - **Section 10, "Manifold orientation", item 4:** clarify that `orient`'s degree-`3p` sums use `tetraloma_refcell::gauss_rule` directly, without `QuadratureType`'s degree-60 cap `(ADR-0082)`.
  - **Section 27, "Behaviour and invariants":** note alongside the rule table that `orient`'s internal degree-`3p` Gauss rule is exempt from `QuadratureType::Gauss`'s degree-60 cap `(ADR-0082)`.
- **Process documents:** `docs/adr/README.md` (add the row for ADR-0082).
- **Interfaces and tests:** no public Rust API changes. `tetraloma-geometry` tests pin `MAX_TENSOR_ELEMENT_DEGREE = 20` against `tetraloma-element` for both `Equispaced` and `Gll`, verify `Strategy::SumFactorised` falls back to `Strategy::Loops` at `p = 21` (factors and pull-back), and verify `orient` flips a `p = 21` surface mesh (`3p = 63 > 60`); user docs (`docs/user/src/devices.md`) and `tetraloma-geometry/src/strategy.rs` docs note the degree applicability rule.
- **Plans and tasks affected:** `docs/plans/M13.md` (`T4`, `Decisions` and `Deviations` tables).
- **New tasks:** none.

## Decision

> F1 as recommended, 2026-11-29, said to the agent in a session.

Option 2 applies as written. The design, ADR index and M13 plan edits are applied in the second commit on this pull request.
